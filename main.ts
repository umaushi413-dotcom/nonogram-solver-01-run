// Nonogram solver: exact line propagation plus placement branching.
//
// Design
// ------
// Each row and column is analysed exactly against the current board by a
// finite-automaton dynamic program. The automaton's states are (block, run)
// pairs; a forward and a backward pass count every completion of the line
// that is consistent with the cells already known, and for each cell how
// many of those completions fill it and how many leave it empty. A cell no
// completion fills (or none leaves empty) is forced, and forcing propagates
// across the board to a fixed point. The generator keeps only puzzles that
// line solving alone cannot finish, so on top of propagation the solver
// searches. The search branches on whole line placements, not single cells:
// it picks the unresolved line with the fewest completions left (counted
// exactly by the same DP), enumerates those placements by walking the
// automaton along transitions the backward pass proved live, applies each
// placement in turn, and propagates again. Placements are tried in order of
// agreement with the line's completion counts, so the planted solution's
// neighbourhood is explored first. Single-cell branching on the most
// balanced unknown cell remains as a fallback for lines whose completion
// count is too large to enumerate.
//
// A child node re-analyses only the lines its branch touched: a line's
// completion set depends only on that line's own cells, so the parent's
// stored analysis stays exact for every line whose cells did not change.
// The stored analysis is snapshotted before branching and restored before
// each child, which keeps that invariant across backtracking.
//
// All budgets are counts of work (line analyses weighted by line length and
// automaton size, placements enumerated, search nodes), never the clock,
// and every choice follows fixed index order, so two runs of the program
// write byte-identical output. One work budget is shared by the whole set:
// instances are solved smallest first and each instance's allowance is the
// remaining budget divided by the instances left, so work an easy instance
// does not use rolls forward to the larger ones. If a puzzle's search
// budget runs out, the board left by propagation is still written, with
// each unknown cell taking the value more of its row's and column's
// completions used, so every instance is answered in format.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const UNKNOWN = -1;
const EMPTY = 0;
const FILLED = 1;
/** Completion counts are capped so huge counts stay finite and comparable. */
const COUNT_CAP = 1e12;
/** Total work units for the whole set of instances (see the header). */
const TOTAL_WORK = 260_000_000;
/** Branch on a line's placements when it has at most this many. */
const ENUM_MAX = 4096;
/** Paranoia cap on search nodes per puzzle; the work budget binds first. */
const MAX_NODES = 100_000;

// ---------------------------------------------------------------------------
// Line automaton
//
// For a clue (a list of block lengths), state (b, r) means: blocks before b
// are closed, and block b currently has a run of r filled cells (r = 0 means
// the gap before block b). State ids are off[b] + r, where
// off[b] = sum_{j<b} (clue[j] + 1); id off[k] is the all-blocks-closed state.
// ---------------------------------------------------------------------------

interface Machine {
  size: number;
  done: number;
  lastFull: number; // id of (k-1, clue[k-1]), or -1 when the clue is empty
  emptyNext: Int32Array; // state after an EMPTY cell, or -1
  fillNext: Int32Array; // state after a FILLED cell, or -1
}

const machineCache = new Map<string, Machine>();

function machineFor(clue: number[]): Machine {
  const key = clue.join(',');
  const cached = machineCache.get(key);
  if (cached) return cached;
  const k = clue.length;
  const off = new Int32Array(k + 1);
  for (let b = 0; b < k; b++) off[b + 1] = off[b]! + clue[b]! + 1;
  const done = off[k]!;
  const size = done + 1;
  const emptyNext = new Int32Array(size).fill(-1);
  const fillNext = new Int32Array(size).fill(-1);
  for (let b = 0; b < k; b++) {
    const len = clue[b]!;
    for (let r = 0; r <= len; r++) {
      const id = off[b]! + r;
      if (r === 0) emptyNext[id] = id; // still in the gap before block b
      else if (r === len) emptyNext[id] = off[b + 1]!; // this cell closes block b
      if (r < len) fillNext[id] = id + 1; // extend block b
    }
  }
  emptyNext[done] = done;
  const machine: Machine = {
    size,
    done,
    lastFull: k > 0 ? done - 1 : -1,
    emptyNext,
    fillNext,
  };
  machineCache.set(key, machine);
  return machine;
}

// ---------------------------------------------------------------------------
// Shared DP scratch. Analyses run one at a time and never nest, so a single
// pair of buffers, grown on demand and re-zeroed per use, serves them all.
// ---------------------------------------------------------------------------

let scratchFwd = new Float64Array(0);
let scratchBwd = new Float64Array(0);

function ensureScratch(n: number, size: number): void {
  const need = (n + 1) * size;
  if (scratchFwd.length < need) {
    scratchFwd = new Float64Array(need);
    scratchBwd = new Float64Array(need);
  }
}

/**
 * Fill `bwd` with, for each position i and state s, how many completions of
 * the suffix from i reach an accepting state when the line is in state s
 * before cell i (capped). Only transitions the known cells allow count.
 */
function computeBwd(m: Machine, cells: Int8Array, n: number, bwd: Float64Array): void {
  const S = m.size;
  bwd.fill(0, 0, (n + 1) * S);
  bwd[n * S + m.done] = 1;
  if (m.lastFull >= 0) bwd[n * S + m.lastFull] = 1;
  for (let i = n - 1; i >= 0; i--) {
    const v = cells[i]!;
    const bi = i * S;
    const bj = (i + 1) * S;
    for (let s = 0; s < S; s++) {
      let total = 0;
      if (v !== FILLED) {
        const t = m.emptyNext[s]!;
        if (t >= 0) total += bwd[bj + t]!;
      }
      if (v !== EMPTY) {
        const t = m.fillNext[s]!;
        if (t >= 0) total += bwd[bj + t]!;
      }
      bwd[bi + s] = Math.min(COUNT_CAP, total);
    }
  }
}

interface Analysis {
  placements: number; // completions consistent with the known cells (capped)
  fill: Float64Array; // per cell: completions that fill it (capped)
  empty: Float64Array; // per cell: completions that leave it empty (capped)
}

/** Count every completion of one line consistent with its known cells. */
function analyze(m: Machine, cells: Int8Array, n: number, out: Analysis): void {
  const S = m.size;
  ensureScratch(n, S);
  const fwd = scratchFwd;
  const bwd = scratchBwd;
  fwd.fill(0, 0, (n + 1) * S);
  fwd[0] = 1;
  for (let i = 0; i < n; i++) {
    const v = cells[i]!;
    const fi = i * S;
    const fj = (i + 1) * S;
    for (let s = 0; s < S; s++) {
      const c = fwd[fi + s]!;
      if (c === 0) continue;
      if (v !== FILLED) {
        const t = m.emptyNext[s]!;
        if (t >= 0) fwd[fj + t] = Math.min(COUNT_CAP, fwd[fj + t]! + c);
      }
      if (v !== EMPTY) {
        const t = m.fillNext[s]!;
        if (t >= 0) fwd[fj + t] = Math.min(COUNT_CAP, fwd[fj + t]! + c);
      }
    }
  }
  computeBwd(m, cells, n, bwd);
  out.placements = bwd[0]!;
  for (let i = 0; i < n; i++) {
    const v = cells[i]!;
    const fi = i * S;
    const fj = (i + 1) * S;
    let f = 0;
    let e = 0;
    for (let s = 0; s < S; s++) {
      const c = fwd[fi + s]!;
      if (c === 0) continue;
      if (v !== EMPTY) {
        const t = m.fillNext[s]!;
        if (t >= 0) f += c * bwd[fj + t]!;
      }
      if (v !== FILLED) {
        const t = m.emptyNext[s]!;
        if (t >= 0) e += c * bwd[fj + t]!;
      }
    }
    out.fill[i] = Math.min(COUNT_CAP, f);
    out.empty[i] = Math.min(COUNT_CAP, e);
  }
}

/**
 * Enumerate the completions of one line consistent with its known cells, as
 * arrays of EMPTY/FILLED per cell. Returns null when there are more than
 * `cap` of them. The walk follows only transitions whose backward count is
 * positive, so every step stays on a path to an accepting state and the
 * work is bounded by the placements found times the line length.
 */
function enumeratePlacements(
  m: Machine,
  cells: Int8Array,
  n: number,
  cap: number,
): Int8Array[] | null {
  ensureScratch(n, m.size);
  const bwd = scratchBwd;
  computeBwd(m, cells, n, bwd);
  if (bwd[0] === 0) return [];
  const S = m.size;
  const out: Int8Array[] = [];
  const path = new Int8Array(n);
  let overflow = false;
  const dfs = (i: number, s: number): void => {
    if (overflow) return;
    if (i === n) {
      if (s === m.done || s === m.lastFull) {
        out.push(path.slice());
        if (out.length > cap) overflow = true;
      }
      return;
    }
    const v = cells[i]!;
    if (v !== FILLED) {
      const t = m.emptyNext[s]!;
      if (t >= 0 && bwd[(i + 1) * S + t]! > 0) {
        path[i] = EMPTY;
        dfs(i + 1, t);
        if (overflow) return;
      }
    }
    if (v !== EMPTY) {
      const t = m.fillNext[s]!;
      if (t >= 0 && bwd[(i + 1) * S + t]! > 0) {
        path[i] = FILLED;
        dfs(i + 1, t);
      }
    }
  };
  dfs(0, 0);
  return overflow ? null : out;
}

// ---------------------------------------------------------------------------
// Work budget: one deterministic counter shared by the whole set.
// ---------------------------------------------------------------------------

class Budget {
  used = 0;
  readonly total: number;
  constructor(total: number) {
    this.total = total;
  }
  get remaining(): number {
    return this.total - this.used;
  }
}

// ---------------------------------------------------------------------------
// Solver
// ---------------------------------------------------------------------------

class Solver {
  private readonly W: number;
  private readonly H: number;
  private readonly rowClues: number[][];
  private readonly colClues: number[][];
  private readonly machines: Machine[]; // H rows, then W columns
  private readonly lineCells: Int32Array[]; // grid indices per line, same order
  private readonly linePlacements: Float64Array;
  private readonly lineFill: Float64Array[];
  private readonly lineEmpty: Float64Array[];
  private readonly snapPlacements: Float64Array;
  private readonly snapFill: Float64Array[];
  private readonly snapEmpty: Float64Array[];
  private readonly sweepUnits: number; // cost of analysing every line once
  private readonly budget: Budget;
  private readonly allowance: number;
  private hardLimit = 0;
  private nodes = 0;
  private aborted = false;

  constructor(
    width: number,
    height: number,
    rowClues: number[][],
    colClues: number[][],
    budget: Budget,
    allowance: number,
  ) {
    this.W = width;
    this.H = height;
    this.rowClues = rowClues;
    this.colClues = colClues;
    this.budget = budget;
    this.allowance = allowance;
    this.machines = [];
    this.lineCells = [];
    for (let r = 0; r < height; r++) {
      this.machines.push(machineFor(rowClues[r]!));
      const cells = new Int32Array(width);
      for (let c = 0; c < width; c++) cells[c] = r * width + c;
      this.lineCells.push(cells);
    }
    for (let c = 0; c < width; c++) {
      this.machines.push(machineFor(colClues[c]!));
      const cells = new Int32Array(height);
      for (let r = 0; r < height; r++) cells[r] = r * width + c;
      this.lineCells.push(cells);
    }
    const lineCount = height + width;
    this.linePlacements = new Float64Array(lineCount);
    this.lineFill = [];
    this.lineEmpty = [];
    this.snapFill = [];
    this.snapEmpty = [];
    let sweep = 0;
    for (let id = 0; id < lineCount; id++) {
      const n = this.lineCells[id]!.length;
      this.lineFill.push(new Float64Array(n));
      this.lineEmpty.push(new Float64Array(n));
      this.snapFill.push(new Float64Array(n));
      this.snapEmpty.push(new Float64Array(n));
      sweep += n * this.machines[id]!.size;
    }
    this.snapPlacements = new Float64Array(lineCount);
    this.sweepUnits = sweep;
  }

  /** Save the stored per-line analysis before a branch overwrites it. */
  private snapshot(): void {
    this.snapPlacements.set(this.linePlacements);
    for (let id = 0; id < this.H + this.W; id++) {
      this.snapFill[id]!.set(this.lineFill[id]!);
      this.snapEmpty[id]!.set(this.lineEmpty[id]!);
    }
  }

  /** Restore the analysis saved by snapshot(). */
  private restore(): void {
    this.linePlacements.set(this.snapPlacements);
    for (let id = 0; id < this.H + this.W; id++) {
      this.lineFill[id]!.set(this.snapFill[id]!);
      this.lineEmpty[id]!.set(this.snapEmpty[id]!);
    }
  }

  /**
   * Run line propagation on `grid` to a fixed point, mutating it. When
   * `seed` is given, only those lines (plus the cross lines of any cell
   * propagation changes) are re-analysed; every other line's stored
   * analysis is already exact for this grid, because a line's completions
   * depend only on its own cells. Returns -1 on contradiction, 1 when
   * every cell is known, 0 otherwise. The per-line results of each line's
   * last analysis are kept for the search heuristic and the fallback fill.
   */
  private propagate(grid: Int8Array, seed: number[] | null): number {
    const total = this.H + this.W;
    const inQueue = new Uint8Array(total);
    const queue: number[] = [];
    if (seed === null) {
      for (let id = total - 1; id >= 0; id--) {
        inQueue[id] = 1;
        queue.push(id);
      }
    } else {
      for (const id of seed) {
        if (!inQueue[id]) {
          inQueue[id] = 1;
          queue.push(id);
        }
      }
    }
    const maxN = Math.max(this.W, this.H);
    const vals = new Int8Array(maxN);
    const res: Analysis = {
      placements: 0,
      fill: new Float64Array(maxN),
      empty: new Float64Array(maxN),
    };
    while (queue.length > 0) {
      const id = queue.pop()!;
      inQueue[id] = 0;
      const cellsIdx = this.lineCells[id]!;
      const n = cellsIdx.length;
      for (let j = 0; j < n; j++) vals[j] = grid[cellsIdx[j]!]!;
      if (this.budget.used >= this.hardLimit) {
        this.aborted = true;
        return 0;
      }
      analyze(this.machines[id]!, vals, n, res);
      this.budget.used += n * this.machines[id]!.size;
      this.linePlacements[id] = res.placements;
      this.lineFill[id]!.set(res.fill.subarray(0, n));
      this.lineEmpty[id]!.set(res.empty.subarray(0, n));
      if (res.placements === 0) return -1;
      for (let j = 0; j < n; j++) {
        const gi = cellsIdx[j]!;
        if (grid[gi] !== UNKNOWN) continue;
        let nv = UNKNOWN;
        if (res.fill[j] === 0) nv = EMPTY;
        else if (res.empty[j] === 0) nv = FILLED;
        if (nv === UNKNOWN) continue;
        grid[gi] = nv;
        const cross =
          id < this.H ? this.H + (gi % this.W) : Math.floor(gi / this.W);
        if (!inQueue[cross]) {
          inQueue[cross] = 1;
          queue.push(cross);
        }
      }
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 0;
    return 1;
  }

  /**
   * Apply placement `pl` of line `lineId` to `grid` (its known cells already
   * agree with it). Returns the lines a child must re-analyse: the line
   * itself plus the cross line of every cell the placement decided.
   */
  private applyPlacement(grid: Int8Array, lineId: number, pl: Int8Array): number[] {
    const cellsIdx = this.lineCells[lineId]!;
    const seed: number[] = [lineId];
    const seen = new Set<number>(seed);
    for (let j = 0; j < cellsIdx.length; j++) {
      const gi = cellsIdx[j]!;
      if (grid[gi] !== UNKNOWN) continue;
      grid[gi] = pl[j]!;
      const cross =
        lineId < this.H ? this.H + (gi % this.W) : Math.floor(gi / this.W);
      if (!seen.has(cross)) {
        seen.add(cross);
        seed.push(cross);
      }
    }
    return seed;
  }

  /** Depth-first search over the board left open by propagation. */
  private search(grid: Int8Array, seed: number[] | null): Int8Array | null {
    const status = this.propagate(grid, seed);
    if (status === 1) return grid;
    if (status === -1 || this.aborted) return null;
    if (this.nodes >= MAX_NODES) {
      this.aborted = true;
      return null;
    }
    this.nodes++;
    this.budget.used += 64;
    // Find the unresolved line with the fewest completions left, and among
    // the enumerable ones (at most ENUM_MAX) the very fewest.
    let placeLine = -1;
    let placeCount = Infinity;
    let cellLine = -1;
    let cellCount = Infinity;
    for (let id = 0; id < this.H + this.W; id++) {
      const cellsIdx = this.lineCells[id]!;
      let hasUnknown = false;
      for (let j = 0; j < cellsIdx.length; j++) {
        if (grid[cellsIdx[j]!] === UNKNOWN) {
          hasUnknown = true;
          break;
        }
      }
      if (!hasUnknown) continue;
      const p = this.linePlacements[id]!;
      if (p >= 2 && p < cellCount) {
        cellCount = p;
        cellLine = id;
      }
      if (p >= 2 && p <= ENUM_MAX && p < placeCount) {
        placeCount = p;
        placeLine = id;
      }
    }
    if (placeLine >= 0) {
      const cellsIdx = this.lineCells[placeLine]!;
      const n = cellsIdx.length;
      const vals = new Int8Array(n);
      for (let j = 0; j < n; j++) vals[j] = grid[cellsIdx[j]!]!;
      const placements = enumeratePlacements(
        this.machines[placeLine]!,
        vals,
        n,
        ENUM_MAX,
      );
      // Charge the enumeration's backward pass like one line analysis,
      // plus one line length per placement it walked.
      this.budget.used +=
        n * this.machines[placeLine]!.size +
        (placements === null ? ENUM_MAX : placements.length) * n;
      if (placements !== null && placements.length >= 2) {
        // Try first the placements the line's own completion counts favour.
        const fill = this.lineFill[placeLine]!;
        const empty = this.lineEmpty[placeLine]!;
        const scored = placements.map((pl) => {
          let score = 0;
          for (let j = 0; j < n; j++) {
            score += pl[j] === FILLED ? fill[j]! : empty[j]!;
          }
          return { pl, score };
        });
        scored.sort((a, b) => b.score - a.score);
        this.snapshot();
        for (const { pl } of scored) {
          const next = grid.slice();
          const childSeed = this.applyPlacement(next, placeLine, pl);
          this.restore();
          const solved = this.search(next, childSeed);
          if (solved) return solved;
          if (this.aborted) return null;
        }
        return null;
      }
      // Enumeration disagreed with the count (or found a single placement
      // propagation should already have forced): fall through to cells.
    }
    if (cellLine < 0) return null;
    // Cell fallback: branch on the most balanced unknown cell of the line
    // with the fewest completions, the value more completions use first.
    const cellsIdx = this.lineCells[cellLine]!;
    let bestJ = -1;
    let bestMin = -1;
    let bestFill = 0;
    let bestEmpty = 0;
    for (let j = 0; j < cellsIdx.length; j++) {
      if (grid[cellsIdx[j]!] !== UNKNOWN) continue;
      const f = this.lineFill[cellLine]![j]!;
      const e = this.lineEmpty[cellLine]![j]!;
      const mn = Math.min(f, e);
      if (mn > bestMin) {
        bestMin = mn;
        bestJ = j;
        bestFill = f;
        bestEmpty = e;
      }
    }
    if (bestJ < 0) return null;
    const gi = cellsIdx[bestJ]!;
    const cellSeed = [Math.floor(gi / this.W), this.H + (gi % this.W)];
    const order = bestFill >= bestEmpty ? [FILLED, EMPTY] : [EMPTY, FILLED];
    this.snapshot();
    for (const v of order) {
      const next = grid.slice();
      next[gi] = v;
      this.restore();
      const solved = this.search(next, cellSeed);
      if (solved) return solved;
      if (this.aborted) return null;
    }
    return null;
  }

  /** Check a finished grid against every clue. */
  private verify(grid: Int8Array): boolean {
    const checkLine = (cellsIdx: Int32Array, clue: number[]): boolean => {
      let b = 0;
      let run = 0;
      for (let j = 0; j < cellsIdx.length; j++) {
        if (grid[cellsIdx[j]!] === FILLED) {
          run++;
        } else if (run > 0) {
          if (b >= clue.length || clue[b] !== run) return false;
          b++;
          run = 0;
        }
      }
      if (run > 0) {
        if (b >= clue.length || clue[b] !== run) return false;
        b++;
      }
      return b === clue.length;
    };
    for (let r = 0; r < this.H; r++) {
      if (!checkLine(this.lineCells[r]!, this.rowClues[r]!)) return false;
    }
    for (let c = 0; c < this.W; c++) {
      if (!checkLine(this.lineCells[this.H + c]!, this.colClues[c]!)) return false;
    }
    return true;
  }

  /** Solve the puzzle, always returning a complete grid. */
  solve(): Int8Array {
    const fresh = () => new Int8Array(this.W * this.H).fill(UNKNOWN);
    const startUsed = this.budget.used;
    const allowanceEnd = startUsed + this.allowance;
    // Keep a reserve of the allowance for the fallback pass below, so a
    // search that burns its whole share still leaves a propagated board.
    const reserve = Math.min(this.allowance * 0.25, 3 * this.sweepUnits);
    this.hardLimit = Math.min(
      allowanceEnd,
      Math.max(startUsed + this.sweepUnits, allowanceEnd - reserve),
    );
    this.aborted = false;
    const solved = this.search(fresh(), null);
    if (solved && this.verify(solved)) return solved;
    // Fallback: propagate a fresh board (with the reserve as its allowance)
    // and fill each unknown cell with the value more of its row's and
    // column's completions used, so the instance is still answered in
    // format.
    this.aborted = false;
    this.hardLimit = allowanceEnd;
    const grid = fresh();
    this.propagate(grid, null);
    for (let r = 0; r < this.H; r++) {
      for (let c = 0; c < this.W; c++) {
        const gi = r * this.W + c;
        if (grid[gi] === UNKNOWN) {
          // Majority over the completions of both the row and the column.
          const f =
            this.lineFill[r]![c]! + this.lineFill[this.H + c]![r]!;
          const e =
            this.lineEmpty[r]![c]! + this.lineEmpty[this.H + c]![r]!;
          grid[gi] = f > e ? FILLED : EMPTY;
        }
      }
    }
    return grid;
  }
}

// ---------------------------------------------------------------------------
// Input / output
// ---------------------------------------------------------------------------

function parsePuzzle(text: string): {
  width: number;
  height: number;
  rowClues: number[][];
  colClues: number[][];
} {
  const lines = text.split('\n');
  const [width, height] = lines[0]!.trim().split(/\s+/).map(Number) as [
    number,
    number,
  ];
  const clue = (s: string | undefined): number[] => {
    const t = (s ?? '').trim();
    if (t === '' || t === '0') return [];
    return t.split(/\s+/).map(Number);
  };
  const rowClues: number[][] = [];
  for (let r = 0; r < height; r++) rowClues.push(clue(lines[1 + r]));
  const colClues: number[][] = [];
  for (let c = 0; c < width; c++) colClues.push(clue(lines[1 + height + c]));
  return { width, height, rowClues, colClues };
}

interface Instance {
  id: string;
  width: number;
  height: number;
  rowClues: number[][];
  colClues: number[][];
}

const instances: Instance[] = [];
for (const id of readdirSync(INPUT_DIR).sort()) {
  const text = readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8');
  instances.push({ id, ...parsePuzzle(text) });
}
// Smallest boards first: work an easy instance leaves unused rolls forward
// to the larger ones through the shared budget.
instances.sort((a, b) => {
  const d = a.width * a.height - b.width * b.height;
  if (d !== 0) return d;
  return a.id < b.id ? -1 : 1;
});

const budget = new Budget(TOTAL_WORK);
instances.forEach((inst, idx) => {
  const allowance = Math.ceil(budget.remaining / (instances.length - idx));
  const grid = new Solver(
    inst.width,
    inst.height,
    inst.rowClues,
    inst.colClues,
    budget,
    allowance,
  ).solve();
  const rows: string[] = [];
  for (let r = 0; r < inst.height; r++) {
    let line = '';
    for (let c = 0; c < inst.width; c++) {
      line += grid[r * inst.width + c] === FILLED ? '#' : '.';
    }
    rows.push(line);
  }
  mkdirSync(join(OUTPUT_DIR, inst.id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, inst.id, 'solution.txt'), rows.join('\n') + '\n');
});
