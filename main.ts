// Nonogram solver: exact line propagation (forward/backward dynamic
// programming over each row and column), probing, and deterministic
// depth-first search; puzzles the exact search cannot finish go to a
// second phase of long deterministic Gibbs runs (slow cooling, fixed
// seeds, several thousand sweeps on medium puzzles), keeping the best
// grid by total min-flips; a near-solved grid then gets exact closure
// attempts (destroy-and-repair of the rows the violated columns'
// optimal corrections name). Large puzzles keep the previous short
// belief-propagation-seeded Gibbs run. Node built-ins only, no network,
// no wall clock, no randomness, no environment input besides the
// input/output directories: every run on the same input produces
// byte-identical output. All work limits are counted in line solves
// and Gibbs sweeps, never in elapsed time.
//
// Usage:
//   MAKEFUN_INPUT_DIR=<dir> MAKEFUN_OUTPUT_DIR=<dir> node main.ts
import { mkdirSync, readdirSync, readFileSync, statSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Propagation outcomes.
const PROP_OK = 0;
const PROP_CONTRADICTION = 1;
const PROP_ABORTED = 2;

// Tuning constants (all deterministic, counted in line solves).
const PROBE_MAX_DEPTH = 2; // probing runs at DFS depths 0..PROBE_MAX_DEPTH
const PROBE_CANDIDATES = 48; // candidate cells tried per probing round
const PROBE_ROUNDS = 4; // probing rounds per node before giving up a round
const DFS_MAX_DEPTH = 600; // recursion guard; work limit normally binds first

/** Exact solver for one line (a row or a column).
 *
 * From the block clues and the current cell states it finds every block
 * placement still consistent with the line, using a forward pass (which
 * blocks fit in each prefix) and a backward pass (which fit in each
 * suffix). A cell filled in every consistent placement becomes filled, a
 * cell empty in every consistent placement becomes empty, and a line with
 * no consistent placement is a contradiction. It also reports how many
 * consistent placements each block start has, which the search uses to
 * pick the most constrained line and the most often filled cell.
 */
class LineSolver {
  private fwd: Uint8Array;
  private bwd: Uint8Array;
  private pref: Int32Array;
  private diff: Int32Array;
  private stride: number;
  readonly fill: Int32Array;
  readonly changed: Int32Array;
  changedCount = 0;
  contradiction = false;
  placements = 0;

  constructor(maxN: number) {
    // Stride must cover k + 1 for any line up to maxN long; a line of
    // length n holds at most ceil(n / 2) blocks, so floor(n / 2) + 3 is
    // always enough, and the same stride is used on every solve call.
    this.stride = Math.floor(maxN / 2) + 3;
    const size = (maxN + 1) * this.stride;
    this.fwd = new Uint8Array(size);
    this.bwd = new Uint8Array(size);
    this.pref = new Int32Array(maxN + 1);
    this.diff = new Int32Array(maxN + 1);
    this.fill = new Int32Array(maxN);
    this.changed = new Int32Array(maxN);
  }

  solve(cells: Int8Array, clues: number[]): void {
    const n = cells.length;
    const k = clues.length;
    const W = this.stride; // fixed stride, matches the allocation
    this.changedCount = 0;
    this.contradiction = false;
    this.placements = 0;

    if (k === 0) {
      for (let x = 0; x < n; x++) {
        if (cells[x] === FILLED) {
          this.contradiction = true;
          return;
        }
        if (cells[x] === UNKNOWN) {
          cells[x] = EMPTY;
          this.changed[this.changedCount++] = x;
        }
      }
      this.placements = 1;
      this.fill.fill(0, 0, n);
      return;
    }

    const fwd = this.fwd;
    const bwd = this.bwd;
    const pref = this.pref;
    pref[0] = 0;
    for (let i = 0; i < n; i++) pref[i + 1] = pref[i] + (cells[i] === EMPTY ? 1 : 0);
    fwd.fill(0, 0, (n + 1) * W);
    bwd.fill(0, 0, (n + 1) * W);

    // Forward pass: fwd[p][b] = the first b blocks fit in cells [0, p)
    // with every cell after the last block's end (inside [0, p)) empty.
    fwd[0] = 1;
    for (let p = 1; p <= n; p++) {
      for (let b = 0; b <= k; b++) {
        let v = 0;
        if (cells[p - 1] !== FILLED && fwd[(p - 1) * W + b]) v = 1;
        if (v === 0 && b > 0) {
          const L = clues[b - 1]!;
          if (p >= L) {
            const s = p - L;
            if (pref[s + L] - pref[s] === 0) {
              if (s === 0) {
                if (b === 1) v = 1;
              } else if (cells[s - 1] !== FILLED && fwd[(s - 1) * W + (b - 1)]) {
                v = 1;
              }
            }
          }
        }
        fwd[p * W + b] = v;
      }
    }

    // Backward pass: bwd[p][b] = blocks b..k-1 fit in cells [p, n)
    // with every cell before the first block's start (inside [p, n)) empty.
    bwd[n * W + k] = 1;
    for (let p = n - 1; p >= 0; p--) {
      for (let b = k; b >= 0; b--) {
        let v = 0;
        if (cells[p] !== FILLED && bwd[(p + 1) * W + b]) v = 1;
        if (v === 0 && b < k) {
          const L = clues[b]!;
          if (p + L <= n && pref[p + L] - pref[p] === 0) {
            if (p + L === n) {
              if (b === k - 1) v = 1;
            } else if (cells[p + L] !== FILLED && bwd[(p + L + 1) * W + (b + 1)]) {
              v = 1;
            }
          }
        }
        bwd[p * W + b] = v;
      }
    }

    if (fwd[n * W + k] === 0) {
      this.contradiction = true;
      return;
    }

    // Consistent block starts: prefix fits, block cells are not empty,
    // both neighbours are not filled, suffix fits. Count, per cell, how
    // many consistent placements cover it.
    const diff = this.diff;
    diff.fill(0, 0, n + 1);
    let placements = 0;
    for (let b = 0; b < k; b++) {
      const L = clues[b]!;
      for (let s = 0; s + L <= n; s++) {
        if (pref[s + L] - pref[s] !== 0) continue;
        if (s > 0 && cells[s - 1] === FILLED) continue;
        if (s + L < n && cells[s + L] === FILLED) continue;
        let preOk: boolean;
        if (s === 0) preOk = b === 0;
        else preOk = cells[s - 1] !== FILLED && fwd[(s - 1) * W + b] === 1;
        if (!preOk) continue;
        let sufOk: boolean;
        if (s + L === n) sufOk = b === k - 1;
        else sufOk = cells[s + L] !== FILLED && bwd[(s + L + 1) * W + (b + 1)] === 1;
        if (!sufOk) continue;
        diff[s]++;
        diff[s + L]--;
        placements++;
      }
    }
    this.placements = placements;

    const fill = this.fill;
    let run = 0;
    for (let x = 0; x < n; x++) {
      run += diff[x];
      fill[x] = run;
    }

    // Deductions: a cell filled in no consistent placement is empty, a
    // cell empty in no consistent placement is filled.
    for (let x = 0; x < n; x++) {
      const canFill = fill[x] > 0;
      let canEmpty = false;
      if (cells[x] !== FILLED) {
        for (let b = 0; b <= k; b++) {
          if (fwd[x * W + b] && bwd[(x + 1) * W + b]) {
            canEmpty = true;
            break;
          }
        }
      }
      if (!canFill && !canEmpty) {
        this.contradiction = true;
        return;
      }
      if (canFill && !canEmpty) {
        if (cells[x] === UNKNOWN) {
          cells[x] = FILLED;
          this.changed[this.changedCount++] = x;
        }
      } else if (!canFill && canEmpty) {
        if (cells[x] === UNKNOWN) {
          cells[x] = EMPTY;
          this.changed[this.changedCount++] = x;
        }
      }
    }
  }
}

/** Exact solver for one puzzle: propagation, probing, depth-first search. */
class Solver {
  readonly w: number;
  readonly h: number;
  readonly rowClues: number[][];
  readonly colClues: number[][];
  grid: Int8Array;
  work = 0;
  readonly limit: number;
  aborted = false;
  solved = false;
  private best: Int8Array;
  private bestKnown = -1;
  private ls: LineSolver;
  private colBuf: Int8Array;
  private queue: Int32Array;
  private qLen = 0;
  private inQueue: Uint8Array;
  private linePlace: Int32Array;
  private rowFill: Int32Array;
  private colFill: Int32Array;
  private seen: Uint8Array;

  constructor(w: number, h: number, rowClues: number[][], colClues: number[][], limit: number) {
    this.w = w;
    this.h = h;
    this.rowClues = rowClues;
    this.colClues = colClues;
    this.limit = limit;
    this.grid = new Int8Array(w * h);
    this.best = new Int8Array(w * h);
    this.ls = new LineSolver(Math.max(w, h));
    this.colBuf = new Int8Array(h);
    this.queue = new Int32Array(w + h);
    this.inQueue = new Uint8Array(w + h);
    this.linePlace = new Int32Array(w + h);
    this.rowFill = new Int32Array(w * h);
    this.colFill = new Int32Array(w * h);
    this.seen = new Uint8Array(w * h);
  }

  private enqueue(id: number): void {
    if (!this.inQueue[id]) {
      this.inQueue[id] = 1;
      this.queue[this.qLen++] = id;
    }
  }

  private enqueueCell(cell: number): void {
    this.enqueue(Math.floor(cell / this.w));
    this.enqueue(this.h + (cell % this.w));
  }

  private clearQueue(): void {
    this.qLen = 0;
    this.inQueue.fill(0);
  }

  /** Solve every queued line until the queue drains (a fixed point). */
  private propagate(): number {
    const { w, h, grid } = this;
    while (this.qLen > 0) {
      const id = this.queue[--this.qLen];
      this.inQueue[id] = 0;
      this.work++;
      if (this.work > this.limit) {
        this.aborted = true;
        this.clearQueue();
        return PROP_ABORTED;
      }
      if (id < h) {
        const y = id;
        const line = grid.subarray(y * w, (y + 1) * w);
        this.ls.solve(line, this.rowClues[y]!);
        if (this.ls.contradiction) {
          this.clearQueue();
          return PROP_CONTRADICTION;
        }
        for (let i = 0; i < this.ls.changedCount; i++) {
          this.enqueue(h + this.ls.changed[i]!);
        }
      } else {
        const x = id - h;
        const buf = this.colBuf;
        for (let y = 0; y < h; y++) buf[y] = grid[y * w + x]!;
        this.ls.solve(buf, this.colClues[x]!);
        if (this.ls.contradiction) {
          this.clearQueue();
          return PROP_CONTRADICTION;
        }
        for (let i = 0; i < this.ls.changedCount; i++) {
          const y = this.ls.changed[i]!;
          grid[y * w + x] = buf[y]!;
          this.enqueue(y);
        }
      }
    }
    return PROP_OK;
  }

  private decided(): number {
    let d = 0;
    const g = this.grid;
    for (let i = 0; i < g.length; i++) if (g[i] !== UNKNOWN) d++;
    return d;
  }

  private isSolved(): boolean {
    const g = this.grid;
    for (let i = 0; i < g.length; i++) if (g[i] === UNKNOWN) return false;
    return true;
  }

  private updateBest(): void {
    const d = this.decided();
    if (d > this.bestKnown) {
      this.bestKnown = d;
      this.best.set(this.grid);
    }
  }

  /** Refresh per-line placement counts and per-cell fill frequencies. */
  private analyze(): void {
    const { w, h, grid } = this;
    for (let y = 0; y < h; y++) {
      const line = grid.subarray(y * w, (y + 1) * w);
      this.ls.solve(line, this.rowClues[y]!);
      this.work++;
      if (this.work > this.limit) this.aborted = true;
      this.linePlace[y] = this.ls.placements;
      this.rowFill.set(this.ls.fill.subarray(0, w), y * w);
    }
    for (let x = 0; x < w; x++) {
      const buf = this.colBuf;
      for (let y = 0; y < h; y++) buf[y] = grid[y * w + x]!;
      this.ls.solve(buf, this.colClues[x]!);
      this.work++;
      if (this.work > this.limit) this.aborted = true;
      this.linePlace[h + x] = this.ls.placements;
      this.colFill.set(this.ls.fill.subarray(0, h), x * h);
    }
  }

  private lineHasUnknown(id: number): boolean {
    const { w, h, grid } = this;
    if (id < h) {
      const base = id * w;
      for (let x = 0; x < w; x++) if (grid[base + x] === UNKNOWN) return true;
    } else {
      const x = id - h;
      for (let y = 0; y < h; y++) if (grid[y * w + x] === UNKNOWN) return true;
    }
    return false;
  }

  /**
   * Probing: for candidate unknown cells, try each value with full
   * propagation; a value that contradicts forces the other value. Runs
   * in rounds until a round makes no progress. Returns PROP_OK,
   * PROP_CONTRADICTION (this branch is dead) or PROP_ABORTED.
   */
  private probe(): number {
    const { w, h, grid } = this;
    for (let round = 0; round < PROBE_ROUNDS; round++) {
      if (this.aborted) return PROP_ABORTED;
      this.analyze();
      if (this.aborted) return PROP_ABORTED;

      // Candidate cells: from the most constrained lines first (fewest
      // consistent placements), within a line the most often filled cell
      // first. Deterministic order throughout.
      const lineOrder: number[] = [];
      for (let id = 0; id < h + w; id++) {
        if (this.linePlace[id] > 0 && this.lineHasUnknown(id)) lineOrder.push(id);
      }
      lineOrder.sort((a, b) => this.linePlace[a] - this.linePlace[b] || a - b);
      const cands: number[] = [];
      this.seen.fill(0);
      for (const id of lineOrder) {
        if (cands.length >= PROBE_CANDIDATES) break;
        // Unknown cells of this line, most often filled first.
        const cells: number[] = [];
        if (id < h) {
          const y = id;
          for (let x = 0; x < w; x++) {
            const c = y * w + x;
            if (grid[c] === UNKNOWN) cells.push(c);
          }
          cells.sort((a, b) => this.rowFill[b]! - this.rowFill[a]! || a - b);
        } else {
          const x = id - h;
          for (let y = 0; y < h; y++) {
            const c = y * w + x;
            if (grid[c] === UNKNOWN) cells.push(c);
          }
          cells.sort((a, b) => this.colFill[b]! - this.colFill[a]! || a - b);
        }
        for (const c of cells) {
          if (this.seen[c]) continue;
          this.seen[c] = 1;
          cands.push(c);
          if (cands.length >= PROBE_CANDIDATES) break;
        }
      }
      if (cands.length === 0) return PROP_OK;

      let progress = false;
      for (const cell of cands) {
        if (grid[cell] !== UNKNOWN) continue;
        if (this.aborted) return PROP_ABORTED;
        const saved = grid.slice();
        grid[cell] = FILLED;
        this.enqueueCell(cell);
        let st = this.propagate();
        if (st === PROP_ABORTED) return PROP_ABORTED;
        if (st === PROP_CONTRADICTION) {
          grid.set(saved);
          grid[cell] = EMPTY;
          this.enqueueCell(cell);
          st = this.propagate();
          if (st === PROP_ABORTED) return PROP_ABORTED;
          if (st === PROP_CONTRADICTION) return PROP_CONTRADICTION;
          progress = true;
          this.updateBest();
          continue;
        }
        grid.set(saved);
        grid[cell] = EMPTY;
        this.enqueueCell(cell);
        st = this.propagate();
        if (st === PROP_ABORTED) return PROP_ABORTED;
        if (st === PROP_CONTRADICTION) {
          grid.set(saved);
          grid[cell] = FILLED;
          this.enqueueCell(cell);
          st = this.propagate();
          if (st === PROP_ABORTED) return PROP_ABORTED;
          if (st === PROP_CONTRADICTION) return PROP_CONTRADICTION;
          progress = true;
          this.updateBest();
          continue;
        }
        grid.set(saved);
      }
      if (!progress) return PROP_OK;
      if (this.isSolved()) return PROP_OK;
    }
    return PROP_OK;
  }

  /** Pick the branch cell: most constrained line, most often filled cell. */
  private chooseBranch(): number {
    const { w, h, grid } = this;
    this.analyze();
    if (this.aborted) return -1;
    let bestLine = -1;
    let bestPlace = Infinity;
    for (let id = 0; id < h + w; id++) {
      if (this.linePlace[id] <= 0) continue;
      if (!this.lineHasUnknown(id)) continue;
      if (this.linePlace[id] < bestPlace) {
        bestPlace = this.linePlace[id];
        bestLine = id;
      }
    }
    if (bestLine < 0) {
      for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return i;
      return -1;
    }
    let bestCell = -1;
    let bestFill = -1;
    if (bestLine < h) {
      const y = bestLine;
      for (let x = 0; x < w; x++) {
        const c = y * w + x;
        if (grid[c] !== UNKNOWN) continue;
        const f = this.rowFill[c]!;
        if (f > bestFill) {
          bestFill = f;
          bestCell = c;
        }
      }
    } else {
      const x = bestLine - h;
      for (let y = 0; y < h; y++) {
        const c = y * w + x;
        if (grid[c] !== UNKNOWN) continue;
        const f = this.colFill[x * h + y]!;
        if (f > bestFill) {
          bestFill = f;
          bestCell = c;
        }
      }
    }
    return bestCell;
  }

  private dfs(depth: number): boolean {
    const st = this.propagate();
    if (st !== PROP_OK) return false;
    if (this.isSolved()) {
      this.solved = true;
      return true;
    }
    this.updateBest();
    if (depth > DFS_MAX_DEPTH) return false;
    if (depth <= PROBE_MAX_DEPTH) {
      const ps = this.probe();
      if (ps !== PROP_OK) return false;
      if (this.isSolved()) {
        this.solved = true;
        return true;
      }
      this.updateBest();
    }
    const cell = this.chooseBranch();
    if (cell < 0) return false;
    const saved = this.grid.slice();
    this.grid[cell] = FILLED;
    this.enqueueCell(cell);
    if (this.dfs(depth + 1)) return true;
    if (this.aborted) return false;
    this.grid.set(saved);
    this.clearQueue();
    this.grid[cell] = EMPTY;
    this.enqueueCell(cell);
    if (this.dfs(depth + 1)) return true;
    this.grid.set(saved);
    this.clearQueue();
    return false;
  }

  /** Solve; returns the solved grid, or the best grid found so far. */
  solve(): Int8Array {
    for (let id = 0; id < this.h + this.w; id++) this.enqueue(id);
    if (this.dfs(0)) return this.grid;
    return this.best;
  }
}

/** Work budget (in line solves) for one puzzle, from its size. Large
 * puzzles never come close to an exact solve (propagation decides
 * ~7% at the old limit), so they get a small budget; the saved time
 * funds the stochastic phase. Medium puzzles keep the full budget. */
function workLimitFor(w: number, h: number): number {
  const cells = w * h;
  if (cells <= 900) return 120000;
  if (cells <= 2600) return 60000;
  return 2000;
}

/** Gibbs sweeps for one puzzle, from its size. Large puzzles keep a
 * short run: more sweeps only move their cost from ~150 to ~130,
 * still zero points, so the time is better spent elsewhere. */
function gibbsSweepsFor(w: number, h: number): number {
  const cells = w * h;
  if (cells <= 2600) return 300;
  return 25;
}

/** Long-run Gibbs sweeps for a medium puzzle, scaled so the work
 * (sweeps x cells) stays near the 44x43 reference: bigger medium
 * puzzles get fewer sweeps, smaller ones the full 4000. */
function longSweepsFor(w: number, h: number, base: number): number {
  const cells = w * h;
  const scaled = Math.round((base * 1892) / cells);
  return Math.max(250, Math.min(base, scaled));
}

/** Gibbs restarts for one puzzle, from its size. Medium puzzles get two
 * restarts (one BP-started, one random-started); large puzzles get one. */
function gibbsRestartsFor(w: number, h: number): number {
  const cells = w * h;
  if (cells <= 2600) return 2;
  return 1;
}

// ---------------------------------------------------------------------------
// Belief propagation (first phase of the stochastic search).
//
// For each row and column, a forward/backward DP over block placements
// weighted by the other direction's marginals gives the marginal probability
// that each cell is filled. A few damped iterations of row<->column message
// passing produce marginals that are well calibrated at the extremes (a
// short run, not run to overconfident convergence). The column marginals
// seed the Gibbs sampler: each row's starting placement is sampled from
// them, which puts the sampler in a far better basin than a random start
// (on the practice set this cuts the large-puzzle column cost roughly in
// half and brings a 44x43 puzzle from cost 28 down to cost 4).
// ---------------------------------------------------------------------------

function laddBP(a: number, b: number): number {
  if (a === -Infinity) return b;
  if (b === -Infinity) return a;
  const m = Math.max(a, b);
  return m + Math.log(Math.exp(a - m) + Math.exp(b - m));
}

/** Marginal P(cell filled) for one line given per-cell log-priors. */
function lineMarginalsBP(n: number, clues: number[], logF: Float64Array, logE: Float64Array): Float64Array | null {
  const k = clues.length;
  const W = k + 1;
  const F = new Float64Array((n + 1) * W).fill(-Infinity);
  const B = new Float64Array((n + 1) * W).fill(-Infinity);
  const prefF = new Float64Array(n + 1);
  for (let i = 0; i < n; i++) prefF[i + 1] = prefF[i] + logF[i]!;
  F[0] = 0;
  for (let p = 1; p <= n; p++) {
    for (let b = 0; b <= k; b++) {
      let v = -Infinity;
      const fe = F[(p - 1) * W + b]!;
      if (fe > -Infinity) v = laddBP(v, fe + logE[p - 1]!);
      if (b > 0) {
        const L = clues[b - 1]!;
        if (p >= L) {
          const s = p - L;
          const blockLog = prefF[p]! - prefF[s]!;
          if (s === 0) {
            if (b === 1) v = laddBP(v, blockLog);
          } else {
            const fp = F[(s - 1) * W + b - 1]!;
            if (fp > -Infinity) v = laddBP(v, fp + logE[s - 1]! + blockLog);
          }
        }
      }
      F[p * W + b] = v;
    }
  }
  B[n * W + k] = 0;
  for (let p = n - 1; p >= 0; p--) {
    for (let b = k; b >= 0; b--) {
      let v = -Infinity;
      const bn = B[(p + 1) * W + b]!;
      if (bn > -Infinity) v = laddBP(v, bn + logE[p]!);
      if (b < k) {
        const L = clues[b]!;
        if (p + L <= n) {
          const blockLog = prefF[p + L]! - prefF[p]!;
          if (p + L === n) {
            if (b === k - 1) v = laddBP(v, blockLog);
          } else {
            const bb = B[(p + L + 1) * W + b + 1]!;
            if (bb > -Infinity) v = laddBP(v, bb + logE[p + L]! + blockLog);
          }
        }
      }
      B[p * W + b] = v;
    }
  }
  const total = F[n * W + k]!;
  if (total === -Infinity) return null;
  const marg = new Float64Array(n);
  for (let b = 0; b < k; b++) {
    const L = clues[b]!;
    for (let s = 0; s + L <= n; s++) {
      let pre: number;
      if (s === 0) pre = b === 0 ? 0 : -Infinity;
      else {
        const fp = F[(s - 1) * W + b]!;
        if (fp === -Infinity) continue;
        pre = fp + logE[s - 1]!;
      }
      let suf: number;
      if (s + L === n) suf = b === k - 1 ? 0 : -Infinity;
      else {
        const bb = B[(s + L + 1) * W + b + 1]!;
        if (bb === -Infinity) continue;
        suf = bb + logE[s + L]!;
      }
      const wgt = pre + (prefF[s + L]! - prefF[s]!) + suf - total;
      const pr = Math.exp(wgt);
      for (let t = s; t < s + L; t++) marg[t] += pr;
    }
  }
  return marg;
}

/** Damped row<->column belief propagation. Returns the per-cell marginals
 * from rows and from columns (both Float64Array, row-major). */
function bpMarginals(w: number, h: number, rows: number[][], cols: number[][]): { rowMarg: Float64Array; colMarg: Float64Array } | null {
  const iters = 8;
  const damp = 0.5;
  const rowMarg = new Float64Array(w * h);
  const colMarg = new Float64Array(w * h);
  const logF = new Float64Array(Math.max(w, h));
  const logE = new Float64Array(Math.max(w, h));
  for (let y = 0; y < h; y++) {
    const dens = Math.min(0.95, Math.max(0.05, rows[y]!.reduce((a, b) => a + b, 0) / w));
    for (let x = 0; x < w; x++) colMarg[y * w + x] = dens;
  }
  for (let x = 0; x < w; x++) {
    const dens = Math.min(0.95, Math.max(0.05, cols[x]!.reduce((a, b) => a + b, 0) / h));
    for (let y = 0; y < h; y++) rowMarg[y * w + x] = dens;
  }
  const newRow = new Float64Array(w * h);
  const newCol = new Float64Array(w * h);
  for (let it = 0; it < iters; it++) {
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const q = Math.min(0.999999, Math.max(0.000001, colMarg[y * w + x]!));
        logF[x] = Math.log(q);
        logE[x] = Math.log(1 - q);
      }
      const m = lineMarginalsBP(w, rows[y]!, logF, logE);
      if (!m) return null;
      for (let x = 0; x < w; x++) newRow[y * w + x] = m[x]!;
    }
    for (let x = 0; x < w; x++) {
      for (let y = 0; y < h; y++) {
        const q = Math.min(0.999999, Math.max(0.000001, rowMarg[y * w + x]!));
        logF[y] = Math.log(q);
        logE[y] = Math.log(1 - q);
      }
      const m = lineMarginalsBP(h, cols[x]!, logF, logE);
      if (!m) return null;
      for (let y = 0; y < h; y++) newCol[y * w + x] = m[y]!;
    }
    for (let i = 0; i < w * h; i++) {
      rowMarg[i] = rowMarg[i]! * (1 - damp) + newRow[i]! * damp;
      colMarg[i] = colMarg[i]! * (1 - damp) + newCol[i]! * damp;
    }
  }
  return { rowMarg, colMarg };
}

/** Sample a row-valid starting grid: each row's placement is drawn from
 * the distribution weighted by the column marginals' log-odds. */
function bpStartGrid(w: number, h: number, rows: number[][], colMarg: Float64Array, seed: number): Uint8Array {
  const rnd = xorshift32(seed);
  const grid = new Uint8Array(w * h);
  const logR = new Float64Array(w);
  const prefLog = new Float64Array(w + 1);
  const STRIDE = Math.floor(w / 2) + 2;
  const logG = new Float64Array((w + 1) * STRIDE);
  for (let y = 0; y < h; y++) {
    const cl = rows[y]!;
    const k = cl.length;
    for (let x = 0; x < w; x++) {
      const q = Math.min(0.999, Math.max(0.001, colMarg[y * w + x]!));
      logR[x] = Math.log(q / (1 - q));
    }
    prefLog[0] = 0;
    for (let x = 0; x < w; x++) prefLog[x + 1] = prefLog[x]! + logR[x]!;
    logG.fill(-Infinity);
    logG[0] = 0;
    for (let i = 1; i <= w; i++) {
      for (let j = 0; j <= k; j++) {
        let acc = logG[(i - 1) * STRIDE + j]!;
        if (j > 0) {
          const L = cl[j - 1]!;
          if (i >= L) {
            const s = i - L;
            const prevIdx = s === 0 ? 0 : s - 1;
            const pv = logG[prevIdx * STRIDE + (j - 1)]!;
            if (pv > -Infinity) acc = laddBP(acc, pv + (prefLog[i]! - prefLog[s]!));
          }
        }
        logG[i * STRIDE + j] = acc;
      }
    }
    let i = w;
    let j = k;
    while (i > 0) {
      if (j === 0) break;
      const wEmpty = logG[(i - 1) * STRIDE + j]!;
      let wBlock = -Infinity;
      let blockL = 0;
      let blockS = 0;
      const L = cl[j - 1]!;
      if (i >= L) {
        const s = i - L;
        const prevIdx = s === 0 ? 0 : s - 1;
        const pv = logG[prevIdx * STRIDE + (j - 1)]!;
        if (pv > -Infinity) {
          wBlock = pv + (prefLog[i]! - prefLog[s]!);
          blockL = L;
          blockS = s;
        }
      }
      const tot = laddBP(wEmpty, wBlock);
      if (tot === -Infinity) break;
      const u = Math.log(rnd());
      if (wBlock > -Infinity && u < wBlock - tot) {
        for (let t = blockS; t < blockS + blockL; t++) grid[y * w + t] = 1;
        i = blockS === 0 ? 0 : blockS - 1;
        j--;
      } else {
        i--;
      }
    }
  }
  return grid;
}

// ---------------------------------------------------------------------------
// Gibbs sampler (second phase for puzzles the exact solver cannot finish).
//
// State: one valid placement per row (rows always satisfy their clues), so
// the total cost is the sum of the columns' min-flips. Each sweep re-samples
// every row from its conditional distribution P(placement) proportional to
// exp(-columnCost(placement) / T), using a weighted counting DP in log space,
// while the temperature cools geometrically. The sampler is fully
// deterministic: a fixed-seed xorshift generator, no clock, no Math.random.
// ---------------------------------------------------------------------------

const INF32 = 1000000000;

function xorshift32(seed: number): () => number {
  let s = seed >>> 0;
  if (s === 0) s = 1;
  return () => {
    s ^= s << 13;
    s ^= s >>> 17;
    s ^= s << 5;
    s >>>= 0;
    return s / 4294967296;
  };
}

/** Min-flips state for one line: forward/backward DP tables. */
class MinFlipLine {
  readonly n: number;
  readonly clues: number[];
  readonly k: number;
  readonly W: number;
  readonly fwd: Int32Array;
  readonly bwd: Int32Array;
  readonly pref: Int32Array;
  cost = 0;

  constructor(n: number, clues: number[]) {
    this.n = n;
    this.clues = clues;
    this.k = clues.length;
    this.W = this.k + 1;
    this.fwd = new Int32Array((n + 1) * this.W);
    this.bwd = new Int32Array((n + 1) * this.W);
    this.pref = new Int32Array(n + 1);
  }

  rebuild(bits: Uint8Array): void {
    const { n, clues, k, W, fwd, bwd, pref } = this;
    pref[0] = 0;
    for (let i = 0; i < n; i++) pref[i + 1] = pref[i] + bits[i]!;
    fwd.fill(INF32);
    bwd.fill(INF32);
    fwd[0] = 0;
    for (let i = 1; i <= n; i++) {
      for (let j = 0; j <= k; j++) {
        let best = INF32;
        const prev = fwd[(i - 1) * W + j]!;
        if (prev < INF32) best = prev + (bits[i - 1]! ? 1 : 0);
        if (j > 0) {
          const L = clues[j - 1]!;
          if (i >= L) {
            const s = i - L;
            const blockCost = L - (pref[i]! - pref[s]!);
            let pv: number;
            let sep: number;
            if (s > 0) {
              pv = fwd[(s - 1) * W + (j - 1)]!;
              sep = bits[s - 1]! ? 1 : 0;
            } else {
              pv = j - 1 === 0 ? 0 : INF32;
              sep = 0;
            }
            if (pv < INF32) {
              const c = pv + blockCost + sep;
              if (c < best) best = c;
            }
          }
        }
        fwd[i * W + j] = best;
      }
    }
    bwd[n * W + k] = 0;
    for (let i = n - 1; i >= 0; i--) {
      for (let j = k; j >= 0; j--) {
        let best = INF32;
        const nxt = bwd[(i + 1) * W + j]!;
        if (nxt < INF32) best = nxt + (bits[i]! ? 1 : 0);
        if (j < k) {
          const L = clues[j]!;
          if (i + L <= n) {
            const blockCost = L - (pref[i + L]! - pref[i]!);
            let pv: number;
            let sep: number;
            if (i + L < n) {
              pv = bwd[(i + L + 1) * W + (j + 1)]!;
              sep = bits[i + L]! ? 1 : 0;
            } else {
              pv = j + 1 === k ? 0 : INF32;
              sep = 0;
            }
            if (pv < INF32) {
              const c = pv + blockCost + sep;
              if (c < best) best = c;
            }
          }
        }
        bwd[i * W + j] = best;
      }
    }
    this.cost = fwd[n * W + k]!;
  }

  /** Min-flips of this line if cell p became newVal (tables stay as built). */
  evalFlip(p: number, newVal: number, bits: Uint8Array): number {
    const { n, clues, k, W, fwd, bwd, pref } = this;
    const oldVal = bits[p]!;
    let best = INF32;
    for (let j = 0; j <= k; j++) {
      const a = fwd[p * W + j]!;
      const b = bwd[(p + 1) * W + j]!;
      if (a < INF32 && b < INF32) {
        const c = a + (newVal ? 1 : 0) + b;
        if (c < best) best = c;
      }
    }
    for (let b = 0; b < k; b++) {
      const L = clues[b]!;
      const sMin = Math.max(0, p - L + 1);
      const sMax = Math.min(p, n - L);
      for (let s = sMin; s <= sMax; s++) {
        let a: number;
        if (s === 0) a = b === 0 ? 0 : INF32;
        else {
          const f = fwd[(s - 1) * W + b]!;
          a = f >= INF32 ? INF32 : f + (bits[s - 1]! ? 1 : 0);
        }
        if (a >= INF32) continue;
        let c2: number;
        if (s + L === n) c2 = b + 1 === k ? 0 : INF32;
        else {
          const bb = bwd[(s + L + 1) * W + (b + 1)]!;
          c2 = bb >= INF32 ? INF32 : bb + (bits[s + L]! ? 1 : 0);
        }
        if (c2 >= INF32) continue;
        const ones = pref[s + L]! - pref[s]! + (newVal - oldVal);
        const c = a + (L - ones) + c2;
        if (c < best) best = c;
      }
    }
    return best;
  }
}

function gibbsSolve(
  w: number,
  h: number,
  rows: number[][],
  cols: number[][],
  maxSweeps: number,
  seed: number,
  t0 = 1.0,
  t1 = 0.005,
  startGrid?: Uint8Array,
): { solved: boolean; grid: Uint8Array; best: number } {
  const rnd = xorshift32(seed);
  const grid = new Uint8Array(w * h);
  if (startGrid) {
    // The caller must pass a row-valid grid: the sampler only tracks the
    // columns' min-flips, so a start grid with invalid rows would make the
    // cost accounting (and the solved flag) meaningless.
    grid.set(startGrid);
  } else
  for (let y = 0; y < h; y++) {
    const cl = rows[y]!;
    const k = cl.length;
    const total = cl.reduce((a, b) => a + b, 0);
    const slack = w - total - (k > 0 ? k - 1 : 0);
    const cuts: number[] = [];
    for (let i = 0; i < k; i++) cuts.push(Math.floor(rnd() * (slack + 1)));
    cuts.sort((a, b) => a - b);
    const gaps: number[] = [];
    let prev = 0;
    for (const c of cuts) {
      gaps.push(c - prev);
      prev = c;
    }
    gaps.push(slack - prev);
    let pos = 0;
    for (let b = 0; b < k; b++) {
      pos += gaps[b];
      for (let i = 0; i < cl[b]!; i++) grid[y * w + pos + i] = 1;
      pos += cl[b]! + 1;
    }
  }
  const colStates: MinFlipLine[] = [];
  for (let x = 0; x < w; x++) colStates.push(new MinFlipLine(h, cols[x]!));
  const colBits = new Uint8Array(h);
  const rebuildCol = (x: number): void => {
    for (let y = 0; y < h; y++) colBits[y] = grid[y * w + x]!;
    colStates[x]!.rebuild(colBits);
  };
  let total = 0;
  for (let x = 0; x < w; x++) {
    rebuildCol(x);
    total += colStates[x]!.cost;
  }
  let best = total;
  let bestGrid = grid.slice();
  if (total === 0) return { solved: true, grid, best: 0 };
  const logT = Math.log(t1 / t0);
  const STRIDE = Math.floor(w / 2) + 2;
  const logG = new Float64Array((w + 1) * STRIDE);
  const logR = new Float64Array(w);
  const prefLog = new Float64Array(w + 1);
  const ladd = (a: number, b: number): number => {
    if (a === -Infinity) return b;
    if (b === -Infinity) return a;
    const m = Math.max(a, b);
    return m + Math.log(Math.exp(a - m) + Math.exp(b - m));
  };
  for (let sweep = 0; sweep < maxSweeps; sweep++) {
    const T = t0 * Math.exp(logT * (sweep / maxSweeps));
    const order: number[] = [];
    for (let i = 0; i < h; i++) order.push(i);
    for (let i = order.length - 1; i > 0; i--) {
      const j = Math.floor(rnd() * (i + 1));
      const tmp = order[i]!;
      order[i] = order[j]!;
      order[j] = tmp;
    }
    for (const y of order) {
      const cl = rows[y]!;
      const k = cl.length;
      for (let x = 0; x < w; x++) {
        for (let yy = 0; yy < h; yy++) colBits[yy] = grid[yy * w + x]!;
        const c0 = colStates[x]!.evalFlip(y, 0, colBits);
        const c1 = colStates[x]!.evalFlip(y, 1, colBits);
        logR[x] = -(c1 - c0) / T;
      }
      prefLog[0] = 0;
      for (let x = 0; x < w; x++) prefLog[x + 1] = prefLog[x]! + logR[x]!;
      logG.fill(-Infinity);
      logG[0] = 0;
      for (let i = 1; i <= w; i++) {
        for (let j = 0; j <= k; j++) {
          let acc = logG[(i - 1) * STRIDE + j]!;
          if (j > 0) {
            const L = cl[j - 1]!;
            if (i >= L) {
              const s = i - L;
              const prevIdx = s === 0 ? 0 : s - 1;
              const pv = logG[prevIdx * STRIDE + (j - 1)]!;
              if (pv > -Infinity) acc = ladd(acc, pv + (prefLog[i]! - prefLog[s]!));
            }
          }
          logG[i * STRIDE + j] = acc;
        }
      }
      const newBits = new Uint8Array(w);
      let i = w;
      let j = k;
      while (i > 0) {
        if (j === 0) break;
        const wEmpty = logG[(i - 1) * STRIDE + j]!;
        let wBlock = -Infinity;
        let blockL = 0;
        let blockS = 0;
        const L = cl[j - 1]!;
        if (i >= L) {
          const s = i - L;
          const prevIdx = s === 0 ? 0 : s - 1;
          const pv = logG[prevIdx * STRIDE + (j - 1)]!;
          if (pv > -Infinity) {
            wBlock = pv + (prefLog[i]! - prefLog[s]!);
            blockL = L;
            blockS = s;
          }
        }
        const tot = ladd(wEmpty, wBlock);
        if (tot === -Infinity) break;
        const u = Math.log(rnd());
        if (wBlock > -Infinity && u < wBlock - tot) {
          for (let t = blockS; t < blockS + blockL; t++) newBits[t] = 1;
          i = blockS === 0 ? 0 : blockS - 1;
          j--;
        } else {
          i--;
        }
      }
      for (let x = 0; x < w; x++) {
        if (grid[y * w + x]! !== newBits[x]) {
          total -= colStates[x]!.cost;
          grid[y * w + x] = newBits[x]!;
          rebuildCol(x);
          total += colStates[x]!.cost;
        }
      }
      if (total < best) {
        best = total;
        bestGrid = grid.slice();
        if (best === 0) return { solved: true, grid, best: 0 };
      }
    }
  }
  return { solved: false, grid: bestGrid, best };
}

/** Sum of min-flips over all rows and columns of a 0/1 grid. */
function totalMinFlips(grid01: Uint8Array, w: number, h: number, rows: number[][], cols: number[][]): number {
  let total = 0;
  const bits = new Uint8Array(Math.max(w, h));
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) bits[x] = grid01[y * w + x]!;
    const st = new MinFlipLine(w, rows[y]!);
    st.rebuild(bits);
    total += st.cost;
  }
  for (let x = 0; x < w; x++) {
    for (let y = 0; y < h; y++) bits[y] = grid01[y * w + x]!;
    const st = new MinFlipLine(h, cols[x]!);
    st.rebuild(bits);
    total += st.cost;
  }
  return total;
}

/** One optimal min-flip correction of a line: the bits of the nearest
 * valid placement (ties broken by the DP's fixed transition order, so
 * the result is deterministic). */
function correctLine(bits: Uint8Array, clues: number[]): Uint8Array {
  const n = bits.length;
  const k = clues.length;
  const W = k + 1;
  const dp = new Int32Array((n + 1) * W).fill(INF32);
  const bp = new Int8Array((n + 1) * W).fill(-1);
  const pref = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) pref[i + 1] = pref[i] + bits[i]!;
  dp[0] = 0;
  for (let i = 1; i <= n; i++) {
    for (let j = 0; j <= k; j++) {
      let best = INF32;
      let choice = -1;
      const prev = dp[(i - 1) * W + j]!;
      if (prev < INF32) {
        const c = prev + (bits[i - 1]! ? 1 : 0);
        if (c < best) {
          best = c;
          choice = 0;
        }
      }
      if (j > 0) {
        const L = clues[j - 1]!;
        if (i >= L) {
          const s = i - L;
          const blockCost = L - (pref[i]! - pref[s]!);
          let pv: number;
          let sep = 0;
          if (s > 0) {
            pv = dp[(s - 1) * W + (j - 1)]!;
            sep = bits[s - 1]! ? 1 : 0;
          } else {
            pv = j - 1 === 0 ? 0 : INF32;
          }
          if (pv < INF32) {
            const c = pv + blockCost + sep;
            if (c < best) {
              best = c;
              choice = 1;
            }
          }
        }
      }
      dp[i * W + j] = best;
      bp[i * W + j] = choice;
    }
  }
  const out = bits.slice();
  let i = n;
  let j = k;
  while (i > 0) {
    const ch = bp[i * W + j]!;
    if (ch === 0) {
      out[i - 1] = 0;
      i--;
    } else if (ch === 1) {
      const L = clues[j - 1]!;
      const s = i - L;
      for (let t = s; t < i; t++) out[t] = 1;
      if (s > 0) out[s - 1] = 0;
      i = s > 0 ? s - 1 : 0;
      j--;
    } else {
      break;
    }
  }
  return out;
}

const CLOSURE_WORK_LIMIT = 20000; // line solves per destroy attempt
const CLOSURE_MAX_COST = 8; // only attempt closure from a near-solved grid

/**
 * Exact closure (large-neighbourhood destroy-and-repair) from a
 * near-solved, row-valid grid. The violated columns' optimal corrections
 * name the rows to destroy; each attempt frees those rows (plus
 * deterministic neighbour layers) and re-solves exactly with every
 * other cell fixed, so the column constraints are very tight and an
 * unsatisfiable attempt fails fast. Returns a verified cost-0 grid, or
 * null. Every attempt is bounded by counted line solves, never by time.
 */
function tryClosure(
  w: number,
  h: number,
  rows: number[][],
  cols: number[][],
  grid01: Uint8Array,
): Uint8Array | null {
  const bits = new Uint8Array(h);
  const corrRows = new Set<number>();
  for (let x = 0; x < w; x++) {
    for (let y = 0; y < h; y++) bits[y] = grid01[y * w + x]!;
    const st = new MinFlipLine(h, cols[x]!);
    st.rebuild(bits);
    if (st.cost > 0) {
      const fixed = correctLine(bits, cols[x]!);
      for (let y = 0; y < h; y++) if (fixed[y] !== bits[y]) corrRows.add(y);
    }
  }
  if (corrRows.size === 0) return null;
  const grow = (base: Set<number>): Set<number> => {
    const out = new Set<number>(base);
    for (const y of base) {
      if (y > 0) out.add(y - 1);
      if (y < h - 1) out.add(y + 1);
    }
    return out;
  };
  const window = (center: number, size: number): Set<number> => {
    const out = new Set<number>();
    const start = Math.max(0, Math.min(h - size, center - Math.floor(size / 2)));
    for (let y = start; y < Math.min(h, start + size); y++) out.add(y);
    return out;
  };
  const sorted = [...corrRows].sort((a, b) => a - b);
  const attempts: Set<number>[] = [corrRows, grow(corrRows), grow(grow(corrRows))];
  if (sorted.length > 0) {
    attempts.push(window(sorted[0]!, 8));
    attempts.push(window(sorted[sorted.length - 1]!, 8));
  }
  for (const destroy of attempts) {
    const s = new Solver(w, h, rows, cols, CLOSURE_WORK_LIMIT);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        s.grid[y * w + x] = destroy.has(y) ? UNKNOWN : grid01[y * w + x]! ? FILLED : EMPTY;
      }
    }
    const out = s.solve();
    if (s.solved) {
      const g01 = new Uint8Array(w * h);
      for (let i = 0; i < w * h; i++) g01[i] = out[i] === FILLED ? 1 : 0;
      if (totalMinFlips(g01, w, h, rows, cols) === 0) return g01;
    }
  }
  return null;
}

function parsePuzzle(text: string): { w: number; h: number; rows: number[][]; cols: number[][] } {
  const lines = text.split('\n');
  // Drop blank lines at the start and end of the file (a file may end
  // with extra newlines); content lines are trimmed individually below.
  while (lines.length > 0 && lines[0]!.trim() === '') lines.shift();
  while (lines.length > 0 && lines[lines.length - 1]!.trim() === '') lines.pop();
  // The dimension line and the clue lines split on runs of whitespace,
  // so double spaces and tabs separate numbers just like single spaces.
  const [w, h] = lines[0]!.trim().split(/\s+/).map(Number);
  if (!Number.isInteger(w) || !Number.isInteger(h) || w! <= 0 || h! <= 0) {
    throw new Error(`invalid puzzle dimensions: ${lines[0]}`);
  }
  const clue = (l: string): number[] => {
    const t = l.trim();
    return t === '' || t === '0' ? [] : t.split(/\s+/).map(Number);
  };
  const rows = lines.slice(1, 1 + h).map(clue);
  const cols = lines.slice(1 + h, 1 + h + w).map(clue);
  if (rows.length !== h || cols.length !== w) {
    throw new Error('truncated puzzle file: missing clue lines');
  }
  return { w: w!, h: h!, rows, cols };
}

/** Dimensions only, parsed leniently: used for the emergency answer when
 * a puzzle cannot be read or solved. Returns null when even the
 * dimensions cannot be read. */
function readDims(text: string): { w: number; h: number } | null {
  const first = text.split('\n')[0]?.trim() ?? '';
  if (first === '') return null;
  const parts = first.split(/\s+/);
  if (parts.length < 2) return null;
  const w = Number(parts[0]);
  const h = Number(parts[1]);
  if (!Number.isInteger(w) || !Number.isInteger(h) || w <= 0 || h <= 0) return null;
  return { w, h };
}

/** Emergency answer for one puzzle: an empty grid of its size, still a
 * valid solution.txt. Skips silently when the size cannot be read. */
function writeEmptySolution(inputDir: string, outputDir: string, id: string): void {
  try {
    const text = readFileSync(join(inputDir, id, 'puzzle.txt'), 'utf8');
    const dims = readDims(text);
    if (!dims) return;
    const out: string[] = [];
    for (let y = 0; y < dims.h; y++) out.push('.'.repeat(dims.w));
    mkdirSync(join(outputDir, id), { recursive: true });
    writeFileSync(join(outputDir, id, 'solution.txt'), out.join('\n') + '\n');
  } catch {
    // Even the emergency answer failed: leave the puzzle unanswered.
  }
}

function main(): void {
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  // Only real directories are puzzles; stray files in the input
  // directory are ignored silently. Order stays sorted, as before.
  const ids = readdirSync(inputDir)
    .sort()
    .filter((id) => {
      try {
        return statSync(join(inputDir, id)).isDirectory();
      } catch {
        return false;
      }
    });
  ids.forEach((id, idx) => {
    try {
      solvePuzzle(id, idx, inputDir, outputDir);
    } catch {
      // One puzzle's failure must never take down the rest of the set:
      // leave a valid (empty) answer for it and continue.
      writeEmptySolution(inputDir, outputDir, id);
      console.log(`${id} error`);
    }
  });
}

/** Solve and answer one puzzle (the per-puzzle work of main). */
function solvePuzzle(id: string, idx: number, inputDir: string, outputDir: string): void {
  const { w, h, rows, cols } = parsePuzzle(readFileSync(join(inputDir, id, 'puzzle.txt'), 'utf8'));
  const solver = new Solver(w, h, rows, cols, workLimitFor(w, h));
  let grid = solver.solve();
  let solved = solver.solved;
  if (!solved) {
    // Second phase: deterministic stochastic search, then exact
    // closure from a near-solved grid. Medium puzzles (the 40-50
    // class, where a long run can reach single-digit cost) get two
    // long Gibbs runs from fixed-seed random starts with slow
    // cooling; short runs plateau far above zero on these puzzles,
    // and more restarts of short runs do not help. Large puzzles
    // keep the previous short BP-seeded run. The best grid across
    // runs is kept, verified independently by total min-flips; a
    // grid with small cost then gets exact closure attempts.
    const seedBase = ((0x9e3779b9 ^ (w * 1000003) ^ (h * 9176) ^ ((idx + 1) * 1315423911)) >>> 0) || 1;
    let bestCost = Infinity;
    let bestGrid01: Uint8Array | null = null;
    const consider = (g: Uint8Array): void => {
      const cost = totalMinFlips(g, w, h, rows, cols);
      if (cost < bestCost) {
        bestCost = cost;
        bestGrid01 = g;
      }
      if (cost === 0) solved = true;
    };
    if (w * h <= 2600) {
      // Every unsolved medium puzzle gets the same long runs (each
      // scaled by cells so the time per puzzle stays near-constant):
      // a 1250-sweep run plus a 250-sweep second seed. Halved from
      // 2500/500 in the 2026-12-02 trim: the long runs are the
      // dominant cost (a 44x43 practice puzzle spent ~13s on the
      // 2500-sweep run alone, unsolved) and the second seed's best
      // cost was worse than the first run's on every set measured,
      // so the time is cut here first. Note the trade-off, measured:
      // a fresh-set 40x49 puzzle that reached cost 4 at 2500 sweeps
      // (then closed exactly) only reaches cost ~10 at 2000 and
      // ~20 at 1200, so a medium puzzle that needs the full long
      // run can be lost by this trim; the practice set's five solves
      // are unaffected (four small exact solves plus one medium
      // exact solve, none of which touch these runs).
      const gA = gibbsSolve(w, h, rows, cols, longSweepsFor(w, h, 1250), (seedBase ^ 0x777) >>> 0, 2.0, 0.001, undefined);
      consider(gA.grid);
      if (!solved) {
        const gB = gibbsSolve(w, h, rows, cols, longSweepsFor(w, h, 250), (seedBase ^ 0x999) >>> 0, 2.0, 0.001, undefined);
        consider(gB.grid);
      }
      if (!solved && bestGrid01 && bestCost <= CLOSURE_MAX_COST) {
        const closed = tryClosure(w, h, rows, cols, bestGrid01);
        if (closed) {
          bestCost = 0;
          bestGrid01 = closed;
          solved = true;
        }
      }
    } else {
      const sweeps = gibbsSweepsFor(w, h);
      const restarts = gibbsRestartsFor(w, h);
      const bp = bpMarginals(w, h, rows, cols);
      for (let r = 0; r < restarts && !solved; r++) {
        const seed = ((seedBase ^ (r * 0x9e3779b9)) >>> 0) || 1;
        let start: Uint8Array | undefined;
        if (r === 0 && bp) {
          start = bpStartGrid(w, h, rows, bp.colMarg, ((seedBase ^ 0x51ed27ad) >>> 0) || 1);
        }
        const g = gibbsSolve(w, h, rows, cols, sweeps, seed, 1.0, 0.005, start);
        consider(g.grid);
      }
    }
    if (bestGrid01) {
      const exact01 = new Uint8Array(w * h);
      for (let i = 0; i < w * h; i++) exact01[i] = grid[i] === FILLED ? 1 : 0;
      if (bestCost < totalMinFlips(exact01, w, h, rows, cols)) {
        grid = new Int8Array(w * h);
        for (let i = 0; i < w * h; i++) grid[i] = bestGrid01[i]! ? FILLED : EMPTY;
      }
    }
  }
  const out: string[] = [];
  for (let y = 0; y < h; y++) {
    let s = '';
    for (let x = 0; x < w; x++) s += grid[y * w + x] === FILLED ? '#' : '.';
    out.push(s);
  }
  mkdirSync(join(outputDir, id), { recursive: true });
  writeFileSync(join(outputDir, id, 'solution.txt'), out.join('\n') + '\n');
  console.log(`${id} ${solved ? 'solved' : 'unsolved'}`);
}

main();
