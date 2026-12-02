// Nonogram solver — fresh implementation for make.fun nonogram-solver-01-run-20261202.
// Written in this session, from scratch, in a single main.ts (Node 22, no deps).
//
// Method:
//  1. Exact line analysis by forward/backward dynamic programming over block
//     placements: every cell all consistent placements agree on is forced, and
//     fill marginals (probability over all placements) are computed by a
//     capped counting DP.
//  2. Constraint propagation to a fixed point, with dirty-line queues.
//  3. Probing: try each unknown cell both ways with a cheap seeded
//     propagation; a value that contradicts is ruled out, and cells both
//     trials agree on are forced.
//  4. Depth-first search that branches over the placements of the most
//     constrained line (fewest consistent placements), most-likely placement
//     first; falls back to branching on the most-certain marginal cell when a
//     line has too many placements to enumerate.
// Deterministic: all work is bounded by counted line solves, never by the
// clock, so two executions write identical bytes.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;
const COUNT_CAP = 1e15;
const PLACEMENT_ENUM_LIMIT = 32;
const PLACEMENT_COUNT_CAP = 64;
const PROBE_TRIALS_PER_CALL = 30000;

type Puzzle = { width: number; height: number; rows: number[][]; cols: number[][] };

function parsePuzzle(text: string): Puzzle {
  const lines = text.split('\n');
  const [width, height] = lines[0]!.trim().split(/\s+/).map(Number);
  const clue = (l: string | undefined): number[] => {
    const t = (l ?? '').trim();
    if (t === '' || t === '0') return [];
    return t.split(/\s+/).map(Number);
  };
  const rows: number[][] = [];
  const cols: number[][] = [];
  for (let y = 0; y < height; y++) rows.push(clue(lines[1 + y]));
  for (let x = 0; x < width; x++) cols.push(clue(lines[1 + height + x]));
  return { width: width!, height: height!, rows, cols };
}

// ------------------------------------------------------- exact line analysis
// Scratch tables shared across calls (single-threaded, reused).
class LineTables {
  fwd: Uint8Array;
  bwd: Uint8Array;
  cntF: Float64Array;
  cntB: Float64Array;
  filledPref: Int32Array;
  emptyPref: Int32Array;
  cover: Float64Array;
  canEmpty: Uint8Array;

  constructor(maxLen: number, maxBlocks: number) {
    this.fwd = new Uint8Array((maxBlocks + 1) * (maxLen + 1));
    this.bwd = new Uint8Array((maxBlocks + 1) * (maxLen + 2));
    this.cntF = new Float64Array((maxBlocks + 1) * (maxLen + 1));
    this.cntB = new Float64Array((maxBlocks + 1) * (maxLen + 2));
    this.filledPref = new Int32Array(maxLen + 1);
    this.emptyPref = new Int32Array(maxLen + 1);
    this.cover = new Float64Array(maxLen + 1);
    this.canEmpty = new Uint8Array(maxLen);
  }

  noFilled(a: number, b: number): boolean {
    return this.filledPref[b]! - this.filledPref[a]! === 0;
  }
  noEmpty(a: number, b: number): boolean {
    return this.emptyPref[b]! - this.emptyPref[a]! === 0;
  }

  private prefix(line: Int8Array): void {
    for (let i = 0; i < line.length; i++) {
      this.filledPref[i + 1] = this.filledPref[i]! + (line[i] === FILLED ? 1 : 0);
      this.emptyPref[i + 1] = this.emptyPref[i]! + (line[i] === EMPTY ? 1 : 0);
    }
  }

  // Boolean forward DP: fwd[j][i] = first j blocks fit in the first i cells.
  // Returns false when no placement is consistent with the line.
  forward(line: Int8Array, clue: number[]): boolean {
    const L = line.length;
    const k = clue.length;
    const W = L + 1;
    this.prefix(line);
    this.fwd.fill(0);
    for (let i = 0; i <= L; i++) this.fwd[i] = this.noFilled(0, i) ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1]!;
      const base = j * W;
      const prev = (j - 1) * W;
      for (let i = 1; i <= L; i++) {
        let ok = this.fwd[base + i - 1] === 1 && line[i - 1] !== FILLED;
        if (!ok) {
          const s = i - len;
          if (s >= 0 && this.noEmpty(s, i)) {
            if (j === 1) ok = this.fwd[s] === 1;
            else ok = s >= 1 && line[s - 1] !== FILLED && this.fwd[prev + s - 1] === 1;
          }
        }
        this.fwd[base + i] = ok ? 1 : 0;
      }
    }
    return this.fwd[k * W + L] === 1;
  }

  // Boolean backward DP: bwd[j][i] = blocks j..k-1 fit in cells i..L-1.
  backward(line: Int8Array, clue: number[]): void {
    const L = line.length;
    const k = clue.length;
    const W2 = L + 2;
    this.bwd.fill(0);
    for (let i = 0; i <= L; i++) this.bwd[k * W2 + i] = this.noFilled(i, L) ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j]!;
      const base = j * W2;
      const next = (j + 1) * W2;
      for (let i = L - 1; i >= 0; i--) {
        let ok = line[i] !== FILLED && this.bwd[base + i + 1] === 1;
        if (!ok) {
          const e = i + len;
          if (e <= L && this.noEmpty(i, e)) {
            if (j === k - 1) ok = this.bwd[k * W2 + e] === 1;
            else ok = e < L && line[e] !== FILLED && this.bwd[next + e + 1] === 1;
          }
        }
        this.bwd[base + i] = ok ? 1 : 0;
      }
    }
  }

  // Cells all consistent placements agree on, written into `out` (only
  // UNKNOWN cells of `line` are written). Assumes forward+backward ran.
  // Returns false on contradiction. If `marg` is given, it also receives the
  // fill probability of each cell over all consistent placements.
  forced(line: Int8Array, clue: number[], out: Int8Array, marg?: Float64Array): boolean {
    const L = line.length;
    const k = clue.length;
    const W = L + 1;
    const W2 = L + 2;
    // A cell can be empty iff some split of the blocks leaves it out.
    this.canEmpty.fill(0, 0, L);
    for (let c = 0; c < L; c++) {
      if (line[c] === FILLED) continue;
      for (let j = 0; j <= k; j++) {
        if (this.fwd[j * W + c] === 1 && this.bwd[j * W2 + c + 1] === 1) {
          this.canEmpty[c] = 1;
          break;
        }
      }
    }
    // A cell can be filled iff some block placement covers it (diff array).
    this.cover.fill(0, 0, L + 1);
    for (let j = 0; j < k; j++) {
      const len = clue[j]!;
      for (let s = 0; s + len <= L; s++) {
        if (!this.noEmpty(s, s + len)) continue;
        const e = s + len;
        const leftOk =
          j === 0 ? this.fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && this.fwd[j * W + s - 1] === 1;
        if (!leftOk) continue;
        const rightOk =
          j === k - 1
            ? this.bwd[k * W2 + e] === 1
            : e < L && line[e] !== FILLED && this.bwd[(j + 1) * W2 + e + 1] === 1;
        if (!rightOk) continue;
        this.cover[s]! += 1;
        this.cover[e]! -= 1;
      }
    }
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += this.cover[c]!;
      const canFill = run > 0;
      const canBeEmpty = this.canEmpty[c] === 1;
      if (line[c] === UNKNOWN) {
        if (canFill && !canBeEmpty) out[c] = FILLED;
        else if (canBeEmpty && !canFill) out[c] = EMPTY;
        else if (!canFill && !canBeEmpty) return false;
        else out[c] = UNKNOWN;
      }
    }
    if (marg) this.marginals(line, clue, marg);
    return true;
  }

  // Counting forward DP (capped): cntF[j][i] = #placements of first j blocks
  // in the first i cells.
  private countForward(line: Int8Array, clue: number[], cap: number): number {
    const L = line.length;
    const k = clue.length;
    const W = L + 1;
    this.cntF.fill(0);
    for (let i = 0; i <= L; i++) this.cntF[i] = this.noFilled(0, i) ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1]!;
      const base = j * W;
      const prev = (j - 1) * W;
      for (let i = 1; i <= L; i++) {
        let c = 0;
        if (line[i - 1] !== FILLED) c += this.cntF[base + i - 1]!;
        const s = i - len;
        if (s >= 0 && this.noEmpty(s, i)) {
          if (j === 1) c += this.cntF[s]!;
          else if (s >= 1 && line[s - 1] !== FILLED) c += this.cntF[prev + s - 1]!;
        }
        this.cntF[base + i] = c > cap ? cap : c;
      }
    }
    return this.cntF[k * W + L]!;
  }

  // Counting backward DP (capped): cntB[j][i] = #placements of blocks j..k-1
  // in cells i..L-1.
  private countBackward(line: Int8Array, clue: number[], cap: number): void {
    const L = line.length;
    const k = clue.length;
    const W2 = L + 2;
    this.cntB.fill(0);
    for (let i = 0; i <= L; i++) this.cntB[k * W2 + i] = this.noFilled(i, L) ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j]!;
      const base = j * W2;
      const next = (j + 1) * W2;
      for (let i = L - 1; i >= 0; i--) {
        let c = 0;
        if (line[i] !== FILLED) c += this.cntB[base + i + 1]!;
        const e = i + len;
        if (e <= L && this.noEmpty(i, e)) {
          if (j === k - 1) c += this.cntB[k * W2 + e]!;
          else if (e < L && line[e] !== FILLED) c += this.cntB[next + e + 1]!;
        }
        this.cntB[base + i] = c > cap ? cap : c;
      }
    }
  }

  // Fill marginals over all consistent placements. Assumes forward+backward
  // ran (for the prefix sums).
  private marginals(line: Int8Array, clue: number[], marg: Float64Array): void {
    const L = line.length;
    const k = clue.length;
    const W = L + 1;
    const W2 = L + 2;
    const total = this.countForward(line, clue, COUNT_CAP);
    this.countBackward(line, clue, COUNT_CAP);
    this.cover.fill(0, 0, L + 1);
    for (let j = 0; j < k; j++) {
      const len = clue[j]!;
      for (let s = 0; s + len <= L; s++) {
        if (!this.noEmpty(s, s + len)) continue;
        const e = s + len;
        let left: number;
        if (j === 0) left = this.cntF[s]!;
        else {
          if (!(s >= 1 && line[s - 1] !== FILLED)) continue;
          left = this.cntF[j * W + s - 1]!;
        }
        if (left === 0) continue;
        let right: number;
        if (j === k - 1) right = this.cntB[k * W2 + e]!;
        else {
          if (!(e < L && line[e] !== FILLED)) continue;
          right = this.cntB[(j + 1) * W2 + e + 1]!;
        }
        if (right === 0) continue;
        const ways = left * right;
        this.cover[s]! += ways;
        this.cover[e]! -= ways;
      }
    }
    let acc = 0;
    for (let c = 0; c < L; c++) {
      acc += this.cover[c]!;
      marg[c] = total > 0 ? acc / total : 0.5;
    }
  }

  // Number of consistent placements, capped at cap+1 (so a return of cap+1
  // means "more than cap"). Runs only the counting forward DP.
  placementCount(line: Int8Array, clue: number[], cap: number): number {
    this.prefix(line);
    const total = this.countForward(line, clue, cap + 1);
    return total > cap ? cap + 1 : total;
  }

  // Enumerate up to `limit` consistent placements (each a list of block
  // start positions). Assumes forward+backward ran for this line/clue.
  enumerate(line: Int8Array, clue: number[], limit: number): number[][] {
    const L = line.length;
    const k = clue.length;
    const W = L + 1;
    const W2 = L + 2;
    const out: number[][] = [];
    const starts: number[] = [];
    const rec = (j: number, from: number): void => {
      if (out.length >= limit) return;
      if (j === k) {
        if (this.noFilled(from, L)) out.push(starts.slice());
        return;
      }
      const len = clue[j]!;
      for (let s = from; s + len <= L; s++) {
        if (out.length >= limit) return;
        // Gap cells [from, s) must be empty; the first filled gap cell ends
        // the scan (every larger s keeps it in the gap).
        if (s > from && line[s - 1] === FILLED) break;
        if (!this.noEmpty(s, s + len)) continue;
        if (j > 0) {
          if (s < 1 || line[s - 1] === FILLED) continue;
          if (this.fwd[j * W + s - 1] !== 1) continue;
        }
        const e = s + len;
        if (j === k - 1) {
          if (!this.noFilled(e, L)) continue;
        } else {
          if (e >= L || line[e] === FILLED) continue;
          if (this.bwd[(j + 1) * W2 + e + 1] !== 1) continue;
        }
        starts.push(s);
        rec(j + 1, e + 1);
        starts.pop();
      }
    };
    rec(0, 0);
    return out;
  }
}

// ------------------------------------------------------------------- solver
type Branch =
  | { kind: 'placements'; isRow: boolean; idx: number; list: number[][] }
  | { kind: 'cell'; cell: number; value: number };

class Solver {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
  grid: Int8Array;
  tables: LineTables;
  rowLine: Int8Array;
  colLine: Int8Array;
  rowForced: Int8Array;
  colForced: Int8Array;
  seedRows: Uint8Array;
  seedCols: Uint8Array;
  lineSolves = 0;
  budget: number;
  nodes = 0;
  trials = 0;

  constructor(p: Puzzle, budget: number) {
    this.width = p.width;
    this.height = p.height;
    this.rows = p.rows;
    this.cols = p.cols;
    this.grid = new Int8Array(p.width * p.height);
    const maxLen = Math.max(p.width, p.height);
    let maxBlocks = 0;
    for (const c of [...p.rows, ...p.cols]) if (c.length > maxBlocks) maxBlocks = c.length;
    this.tables = new LineTables(maxLen, maxBlocks);
    this.rowLine = new Int8Array(p.width);
    this.colLine = new Int8Array(p.height);
    this.rowForced = new Int8Array(p.width);
    this.colForced = new Int8Array(p.height);
    this.seedRows = new Uint8Array(p.height);
    this.seedCols = new Uint8Array(p.width);
    this.budget = budget;
  }

  unknowns(): number {
    let n = 0;
    for (let i = 0; i < this.grid.length; i++) if (this.grid[i] === UNKNOWN) n++;
    return n;
  }

  private analyze(line: Int8Array, clue: number[], forced: Int8Array, marg?: Float64Array): boolean {
    this.lineSolves++;
    if (!this.tables.forward(line, clue)) return false;
    this.tables.backward(line, clue);
    return this.tables.forced(line, clue, forced, marg);
  }

  // Propagate line solving to a fixed point. Returns 'solved' | 'stuck' |
  // 'contradiction'. With seeds, only those lines run on the first pass.
  propagate(seedRows?: Uint8Array, seedCols?: Uint8Array): string {
    const W = this.width;
    const H = this.height;
    const rowDirty = seedRows ?? new Uint8Array(H).fill(1);
    const colDirty = seedCols ?? new Uint8Array(W).fill(1);
    for (let more = true; more; ) {
      more = false;
      for (let y = 0; y < H; y++) {
        if (!rowDirty[y]) continue;
        rowDirty[y] = 0;
        const base = y * W;
        let unk = 0;
        for (let x = 0; x < W; x++) {
          this.rowLine[x] = this.grid[base + x]!;
          if (this.rowLine[x] === UNKNOWN) unk++;
        }
        if (unk === 0) continue;
        this.rowForced.fill(UNKNOWN);
        if (!this.analyze(this.rowLine, this.rows[y]!, this.rowForced)) return 'contradiction';
        for (let x = 0; x < W; x++) {
          if (this.rowForced[x] !== UNKNOWN && this.rowForced[x] !== this.rowLine[x]) {
            this.grid[base + x] = this.rowForced[x]!;
            colDirty[x] = 1;
            more = true;
          }
        }
      }
      for (let x = 0; x < W; x++) {
        if (!colDirty[x]) continue;
        colDirty[x] = 0;
        let unk = 0;
        for (let y = 0; y < H; y++) {
          this.colLine[y] = this.grid[y * W + x]!;
          if (this.colLine[y] === UNKNOWN) unk++;
        }
        if (unk === 0) continue;
        this.colForced.fill(UNKNOWN);
        if (!this.analyze(this.colLine, this.cols[x]!, this.colForced)) return 'contradiction';
        for (let y = 0; y < H; y++) {
          if (this.colForced[y] !== UNKNOWN && this.colForced[y] !== this.colLine[y]) {
            this.grid[y * W + x] = this.colForced[y]!;
            rowDirty[y] = 1;
            more = true;
          }
        }
      }
    }
    for (let i = 0; i < this.grid.length; i++) if (this.grid[i] === UNKNOWN) return 'stuck';
    return this.verify() ? 'solved' : 'contradiction';
  }

  verify(): boolean {
    const W = this.width;
    const H = this.height;
    const clueOf = (cells: Int8Array): number[] => {
      const out: number[] = [];
      let run = 0;
      for (let i = 0; i < cells.length; i++) {
        if (cells[i] === FILLED) run++;
        else if (run > 0) {
          out.push(run);
          run = 0;
        }
      }
      if (run > 0) out.push(run);
      return out;
    };
    const same = (a: number[], b: number[]): boolean =>
      a.length === b.length && a.every((v, i) => v === b[i]);
    for (let y = 0; y < H; y++) {
      if (!same(clueOf(this.grid.subarray(y * W, (y + 1) * W)), this.rows[y]!)) return false;
    }
    const col = new Int8Array(H);
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) col[y] = this.grid[y * W + x]!;
      if (!same(clueOf(col), this.cols[x]!)) return false;
    }
    return true;
  }

  // Trial: set one cell on a scratch copy, propagate seeded from that cell's
  // row and column. Returns the trial status; the scratch holds its grid.
  private trial(cell: number, value: number, target: Int8Array): string {
    target.set(this.grid);
    target[cell] = value;
    const saved = this.grid;
    this.grid = target;
    const W = this.width;
    this.seedRows.fill(0);
    this.seedCols.fill(0);
    this.seedRows[(cell / W) | 0] = 1;
    this.seedCols[cell % W] = 1;
    const s = this.propagate(this.seedRows, this.seedCols);
    this.grid = saved;
    return s;
  }

  // Probe unknown cells: try both values; rule out a contradicting value,
  // force cells both trials agree on. Returns false when the current grid is
  // proven impossible. `maxTrials` bounds the work of this one call
  // (deterministic); the global line-solve budget bounds it overall.
  probe(maxTrials: number): boolean {
    const n = this.grid.length;
    const startTrials = this.trials;
    const trialA = new Int8Array(n);
    const trialB = new Int8Array(n);
    for (let pass = 0; pass < 3; pass++) {
      let moved = false;
      for (let cell = 0; cell < n; cell++) {
        if (this.grid[cell] !== UNKNOWN) continue;
        if (this.trials - startTrials >= maxTrials || this.lineSolves > this.budget) return true;
        this.trials++;
        const a = this.trial(cell, FILLED, trialA);
        if (a === 'solved') {
          this.grid.set(trialA);
          return true;
        }
        if (this.trials - startTrials >= maxTrials || this.lineSolves > this.budget) return true;
        this.trials++;
        const b = this.trial(cell, EMPTY, trialB);
        if (b === 'solved') {
          this.grid.set(trialB);
          return true;
        }
        if (a === 'contradiction' && b === 'contradiction') return false;
        if (a === 'contradiction') {
          this.grid[cell] = EMPTY;
          moved = true;
        } else if (b === 'contradiction') {
          this.grid[cell] = FILLED;
          moved = true;
        } else {
          let changed = false;
          for (let i = 0; i < n; i++) {
            if (this.grid[i] === UNKNOWN && trialA[i] !== UNKNOWN && trialA[i] === trialB[i]) {
              this.grid[i] = trialA[i]!;
              changed = true;
            }
          }
          if (changed) moved = true;
        }
      }
      if (!moved) break;
      const s = this.propagate();
      if (s === 'solved') return true;
      if (s === 'contradiction') return false;
    }
    return true;
  }

  // Pick the branch: the line with the fewest consistent placements. When it
  // has few enough placements, branch over them (most-likely first by
  // marginals); otherwise branch on its most-certain marginal cell.
  private chooseBranch(): Branch | null {
    const W = this.width;
    const H = this.height;
    let bestIsRow = true;
    let bestIdx = -1;
    let bestCount = Infinity;
    let bestUnk = Infinity;
    const consider = (isRow: boolean, idx: number, unk: number, line: Int8Array, clue: number[]) => {
      if (unk === 0) return;
      const count = this.tables.placementCount(line, clue, PLACEMENT_COUNT_CAP);
      if (count < bestCount || (count === bestCount && unk < bestUnk)) {
        bestCount = count;
        bestUnk = unk;
        bestIsRow = isRow;
        bestIdx = idx;
      }
    };
    for (let y = 0; y < H; y++) {
      const base = y * W;
      let unk = 0;
      for (let x = 0; x < W; x++) {
        this.rowLine[x] = this.grid[base + x]!;
        if (this.rowLine[x] === UNKNOWN) unk++;
      }
      if (unk > 0) consider(true, y, unk, this.rowLine, this.rows[y]!);
    }
    for (let x = 0; x < W; x++) {
      let unk = 0;
      for (let y = 0; y < H; y++) {
        this.colLine[y] = this.grid[y * W + x]!;
        if (this.colLine[y] === UNKNOWN) unk++;
      }
      if (unk > 0) consider(false, x, unk, this.colLine, this.cols[x]!);
    }
    if (bestIdx < 0) return null;
    const len = bestIsRow ? W : H;
    const line = bestIsRow ? this.rowLine : this.colLine;
    const clue = bestIsRow ? this.rows[bestIdx]! : this.cols[bestIdx]!;
    const forced = bestIsRow ? this.rowForced : this.colForced;
    if (bestIsRow) {
      const base = bestIdx * W;
      for (let x = 0; x < W; x++) line[x] = this.grid[base + x]!;
    } else {
      for (let y = 0; y < H; y++) line[y] = this.grid[y * W + bestIdx]!;
    }
    // Marginals for ordering / cell choice.
    const marg = new Float64Array(len);
    forced.fill(UNKNOWN);
    this.lineSolves++;
    if (!this.tables.forward(line, clue)) return null;
    this.tables.backward(line, clue);
    if (!this.tables.forced(line, clue, forced, marg)) return null;
    if (bestCount <= PLACEMENT_ENUM_LIMIT) {
      const list = this.tables.enumerate(line, clue, PLACEMENT_ENUM_LIMIT + 1);
      if (list.length > 1 && list.length <= PLACEMENT_ENUM_LIMIT) {
        // Most-likely placement first: sum of log-likelihood under marginals.
        const score = (starts: number[]): number => {
          const filled = new Uint8Array(len);
          for (let j = 0; j < starts.length; j++) {
            const s = starts[j]!;
            const l = clue[j]!;
            for (let c = s; c < s + l; c++) filled[c] = 1;
          }
          let sc = 0;
          for (let c = 0; c < len; c++) {
            const p = marg[c]!;
            sc += filled[c] ? Math.log(0.01 + 0.98 * p) : Math.log(0.01 + 0.98 * (1 - p));
          }
          return sc;
        };
        list.sort((a, b) => score(b) - score(a));
        return { kind: 'placements', isRow: bestIsRow, idx: bestIdx, list };
      }
    }
    // Fallback: most-certain marginal cell of this line, likeliest value first.
    let bestCell = -1;
    let bestCert = -1;
    let bestVal = FILLED;
    for (let i = 0; i < len; i++) {
      if (line[i] !== UNKNOWN) continue;
      const p = marg[i]!;
      const cert = Math.max(p, 1 - p);
      if (cert > bestCert) {
        bestCert = cert;
        bestCell = bestIsRow ? bestIdx * W + i : i * W + bestIdx;
        bestVal = p >= 0.5 ? FILLED : EMPTY;
      }
    }
    return bestCell < 0 ? null : { kind: 'cell', cell: bestCell, value: bestVal };
  }

  private applyPlacement(isRow: boolean, idx: number, starts: number[]): void {
    const W = this.width;
    const clue = isRow ? this.rows[idx]! : this.cols[idx]!;
    const len = isRow ? W : this.height;
    const filled = new Uint8Array(len);
    for (let j = 0; j < starts.length; j++) {
      const s = starts[j]!;
      const l = clue[j]!;
      for (let c = s; c < s + l; c++) filled[c] = 1;
    }
    for (let c = 0; c < len; c++) {
      const cell = isRow ? idx * W + c : c * W + idx;
      this.grid[cell] = filled[c] ? FILLED : EMPTY;
    }
  }

  search(depth: number): boolean {
    if (this.lineSolves > this.budget) return false;
    this.nodes++;
    let status = this.propagate();
    if (status === 'solved') return true;
    if (status === 'contradiction') return false;
    if (this.lineSolves > this.budget) return false;
    if (!this.probe(PROBE_TRIALS_PER_CALL)) return false;
    status = this.propagate();
    if (status === 'solved') return true;
    if (status === 'contradiction') return false;
    if (this.lineSolves > this.budget) return false;
    if (process.env.NONO_DEBUG) {
      console.error(
        `  [debug depth=${depth}] unknowns=${this.unknowns()} lineSolves=${this.lineSolves} nodes=${this.nodes} trials=${this.trials}`,
      );
    }
    const branch = this.chooseBranch();
    if (branch === null) return this.unknowns() === 0 && this.verify();
    const saved = this.grid.slice();
    if (branch.kind === 'placements') {
      for (const starts of branch.list) {
        this.grid.set(saved);
        this.applyPlacement(branch.isRow, branch.idx, starts);
        if (this.search(depth + 1)) return true;
        if (this.lineSolves > this.budget) {
          this.grid.set(saved);
          return false;
        }
      }
    } else {
      for (const v of [branch.value, branch.value === FILLED ? EMPTY : FILLED]) {
        this.grid.set(saved);
        this.grid[branch.cell] = v;
        if (this.search(depth + 1)) return true;
        if (this.lineSolves > this.budget) {
          this.grid.set(saved);
          return false;
        }
      }
    }
    this.grid.set(saved);
    return false;
  }
}

function gridText(p: Puzzle, grid: Int8Array): string {
  const out: string[] = [];
  for (let y = 0; y < p.height; y++) {
    let row = '';
    for (let x = 0; x < p.width; x++) row += grid[y * p.width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

const INPUT = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Work budget per puzzle in counted line solves (deterministic, no clock).
// Sized by puzzle: small puzzles need almost nothing; the big 60-70 ones get
// a bounded share so the whole set stays well inside the 60 s wall.
function budgetFor(p: Puzzle): number {
  const cells = p.width * p.height;
  if (cells <= 900) return 20000;
  if (cells <= 2500) return 150000;
  return 150000;
}

for (const id of readdirSync(INPUT).sort()) {
  const puzzle = parsePuzzle(readFileSync(join(INPUT, id, 'puzzle.txt'), 'utf8'));
  const solver = new Solver(puzzle, budgetFor(puzzle));
  const solved = solver.search(0);
  mkdirSync(join(OUTPUT, id), { recursive: true });
  writeFileSync(join(OUTPUT, id, 'solution.txt'), gridText(puzzle, solver.grid));
  console.error(
    `${id}: ${puzzle.width}x${puzzle.height} solved=${solved} lineSolves=${solver.lineSolves} nodes=${solver.nodes} trials=${solver.trials}`,
  );
}
