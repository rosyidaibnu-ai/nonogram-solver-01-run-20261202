// Nonogram solver for make.fun nonogram-solver-01-run-20261202.
// Written from scratch for this entry. Exact line solving by forward/backward
// dynamic programming over block placements, constraint propagation to a fixed
// point, and depth-first search branching on the unknown cell whose fill
// marginal (over all placements of its lines) is most certain, most-likely
// value first. Fully deterministic: work is bounded by counted line solves,
// never by the clock, so two executions write identical bytes.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

type Puzzle = { width: number; height: number; rows: number[][]; cols: number[][] };

function readPuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.split(' ').map(Number);
  const clue = (l: string) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  return {
    width: width!,
    height: height!,
    rows: lines.slice(1, 1 + height).map(clue),
    cols: lines.slice(1 + height, 1 + height + width).map(clue),
  };
}

// ------------------------------------------------------------ line solving
// Scratch buffers shared across calls (single-threaded, reused).
class LineWork {
  filledBefore: Int32Array;
  emptyBefore: Int32Array;
  fwd: Uint8Array;
  bwd: Uint8Array;
  cntF: Float64Array;
  cntB: Float64Array;
  canEmpty: Uint8Array;
  fillMark: Float64Array;
  constructor(maxLen: number, maxBlocks: number) {
    const L = maxLen;
    const k = maxBlocks;
    this.filledBefore = new Int32Array(L + 1);
    this.emptyBefore = new Int32Array(L + 1);
    this.fwd = new Uint8Array((k + 1) * (L + 1));
    this.bwd = new Uint8Array((k + 1) * (L + 2));
    this.cntF = new Float64Array((k + 1) * (L + 1));
    this.cntB = new Float64Array((k + 1) * (L + 2));
    this.canEmpty = new Uint8Array(L);
    this.fillMark = new Float64Array(L + 1);
  }
}

const COUNT_CAP = 1e15;

// Solve one line exactly. `line` holds UNKNOWN/FILLED/EMPTY, `clue` its blocks.
// Writes every cell all consistent placements agree on into `out` (only
// UNKNOWN cells of `line` are written). Returns false on contradiction.
// `marg` (optional) receives the fill probability of each cell over all
// consistent placements (0..1), or 0.5 when the line is contradictory.
function solveLine(
  line: Int8Array, clue: number[], out: Int8Array, w: LineWork, marg?: Float64Array,
): boolean {
  const L = line.length;
  const k = clue.length;
  const { filledBefore, emptyBefore, fwd, bwd, cntF, cntB } = w;
  // Scratch buffers are reused across calls: clear the DP tables first, so
  // no stale boundary value (fwd[j][0], bwd[j][L], counts) leaks between lines.
  // Count tables are cleared only when marginals are requested.
  fwd.fill(0);
  bwd.fill(0);
  if (marg) {
    cntF.fill(0);
    cntB.fill(0);
  }
  for (let i = 0; i < L; i++) {
    filledBefore[i + 1] = filledBefore[i]! + (line[i] === FILLED ? 1 : 0);
    emptyBefore[i + 1] = emptyBefore[i]! + (line[i] === EMPTY ? 1 : 0);
  }
  const noFilled = (a: number, b: number) => filledBefore[b]! - filledBefore[a]! === 0;
  const noEmpty = (a: number, b: number) => emptyBefore[b]! - emptyBefore[a]! === 0;

  const W = L + 1;
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    const base = j * W;
    const prev = (j - 1) * W;
    for (let i = 1; i <= L; i++) {
      let ok = fwd[base + i - 1] === 1 && line[i - 1] !== FILLED;
      const s = i - len;
      if (!ok && s >= 0 && noEmpty(s, i)) {
        if (j === 1) ok = fwd[s] === 1;
        else ok = s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
      }
      fwd[base + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W + L] !== 1) return false;

  const W2 = L + 2;
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j]!;
    const base = j * W2;
    const next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[base + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && noEmpty(i, e)) {
        if (j === k - 1) ok = bwd[k * W2 + e] === 1;
        else ok = e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
      }
      bwd[base + i] = ok ? 1 : 0;
    }
  }

  // Forced cells.
  const { canEmpty, fillMark } = w;
  canEmpty.fill(0, 0, L);
  fillMark.fill(0, 0, L + 1);
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W + c] === 1 && bwd[j * W2 + c + 1] === 1) {
        canEmpty[c] = 1;
        break;
      }
    }
  }
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * W + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right =
        j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      fillMark[s]!++;
      fillMark[e]!--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c]!;
    const f = run > 0;
    const e = canEmpty[c] === 1;
    if (line[c] === UNKNOWN) {
      if (f && !e) out[c] = FILLED;
      else if (e && !f) out[c] = EMPTY;
      else if (!f && !e) return false;
      else out[c] = UNKNOWN;
    }
  }

  if (marg) {
    // Placement counts (capped) for marginal probabilities.
    for (let i = 0; i <= L; i++) cntF[i] = noFilled(0, i) ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1]!;
      const base = j * W;
      const prev = (j - 1) * W;
      for (let i = 1; i <= L; i++) {
        let c = 0;
        if (line[i - 1] !== FILLED) c += cntF[base + i - 1]!;
        const s = i - len;
        if (s >= 0 && noEmpty(s, i)) {
          if (j === 1) c += cntF[s]!;
          else if (s >= 1 && line[s - 1] !== FILLED) c += cntF[prev + s - 1]!;
        }
        cntF[base + i] = c > COUNT_CAP ? COUNT_CAP : c;
      }
    }
    for (let i = 0; i <= L; i++) cntB[k * W2 + i] = noFilled(i, L) ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j]!;
      const base = j * W2;
      const next = (j + 1) * W2;
      for (let i = L - 1; i >= 0; i--) {
        let c = 0;
        if (line[i] !== FILLED) c += cntB[base + i + 1]!;
        const e = i + len;
        if (e <= L && noEmpty(i, e)) {
          if (j === k - 1) c += cntB[k * W2 + e]!;
          else if (e < L && line[e] !== FILLED) c += cntB[next + e + 1]!;
        }
        cntB[base + i] = c > COUNT_CAP ? COUNT_CAP : c;
      }
    }
    const total = cntF[k * W + L]!;
    // fillCount[c] via difference array over block placements.
    fillMark.fill(0, 0, L + 1);
    for (let j = 0; j < k; j++) {
      const len = clue[j]!;
      for (let s = 0; s + len <= L; s++) {
        if (!noEmpty(s, s + len)) continue;
        const e = s + len;
        let left: number;
        if (j === 0) left = cntF[s]!;
        else {
          if (!(s >= 1 && line[s - 1] !== FILLED)) continue;
          left = cntF[j * W + s - 1]!;
        }
        if (left === 0) continue;
        let right: number;
        if (j === k - 1) right = cntB[k * W2 + e]!;
        else {
          if (!(e < L && line[e] !== FILLED)) continue;
          right = cntB[(j + 1) * W2 + e + 1]!;
        }
        if (right === 0) continue;
        const ways = left * right;
        if (ways === 0) continue;
        fillMark[s]! += ways;
        fillMark[e]! -= ways;
      }
    }
    let acc = 0;
    for (let c = 0; c < L; c++) {
      acc += fillMark[c]!;
      marg[c] = total > 0 ? acc / total : 0.5;
    }
  }
  return true;
}

// ------------------------------------------------------------------- solver
class Solver {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
  grid: Int8Array;
  work: LineWork;
  rowBuf: Int8Array;
  colBuf: Int8Array;
  rowOut: Int8Array;
  colOut: Int8Array;
  drBuf: Uint8Array;
  dcBuf: Uint8Array;
  lineSolves = 0;
  budget: number;
  nodes = 0;
  probeTrials = 0;

  constructor(p: Puzzle, budget: number) {
    this.width = p.width;
    this.height = p.height;
    this.rows = p.rows;
    this.cols = p.cols;
    this.grid = new Int8Array(p.width * p.height);
    const maxLen = Math.max(p.width, p.height);
    let maxBlocks = 0;
    for (const c of [...p.rows, ...p.cols]) if (c.length > maxBlocks) maxBlocks = c.length;
    this.work = new LineWork(maxLen, maxBlocks);
    this.rowBuf = new Int8Array(p.width);
    this.colBuf = new Int8Array(p.height);
    this.rowOut = new Int8Array(p.width);
    this.colOut = new Int8Array(p.height);
    this.drBuf = new Uint8Array(p.height);
    this.dcBuf = new Uint8Array(p.width);
    this.budget = budget;
  }

  unknowns(): number {
    let n = 0;
    for (let i = 0; i < this.grid.length; i++) if (this.grid[i] === UNKNOWN) n++;
    return n;
  }

  // Propagate line solving to a fixed point. 'solved' | 'stuck' | 'contradiction'.
  // `seedRows`/`seedCols` restrict the first pass to those lines (used by
  // trials, where only the changed cell's row and column can move).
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
          this.rowBuf[x] = this.grid[base + x]!;
          if (this.rowBuf[x] === UNKNOWN) unk++;
        }
        if (unk === 0) continue;
        this.rowOut.fill(UNKNOWN);
        this.lineSolves++;
        if (!solveLine(this.rowBuf, this.rows[y]!, this.rowOut, this.work)) return 'contradiction';
        for (let x = 0; x < W; x++) {
          if (this.rowOut[x] !== UNKNOWN && this.rowOut[x] !== this.rowBuf[x]) {
            this.grid[base + x] = this.rowOut[x]!;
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
          this.colBuf[y] = this.grid[y * W + x]!;
          if (this.colBuf[y] === UNKNOWN) unk++;
        }
        if (unk === 0) continue;
        this.colOut.fill(UNKNOWN);
        this.lineSolves++;
        if (!solveLine(this.colBuf, this.cols[x]!, this.colOut, this.work)) return 'contradiction';
        for (let y = 0; y < H; y++) {
          if (this.colOut[y] !== UNKNOWN && this.colOut[y] !== this.colBuf[y]) {
            this.grid[y * W + x] = this.colOut[y]!;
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
    const same = (a: number[], b: number[]) => a.length === b.length && a.every((v, i) => v === b[i]);
    const clueOf = (cells: Int8Array | number[]): number[] => {
      const out: number[] = [];
      let run = 0;
      for (const c of cells) {
        if (c === FILLED) run++;
        else if (run > 0) {
          out.push(run);
          run = 0;
        }
      }
      if (run > 0) out.push(run);
      return out;
    };
    for (let y = 0; y < H; y++) {
      if (!same(clueOf(this.grid.subarray(y * W, (y + 1) * W)), this.rows[y]!)) return false;
    }
    for (let x = 0; x < W; x++) {
      const col = new Int8Array(H);
      for (let y = 0; y < H; y++) col[y] = this.grid[y * W + x]!;
      if (!same(clueOf(col), this.cols[x]!)) return false;
    }
    return true;
  }

  // Trial: set cell to value on a copy, propagate only from that cell's row
  // and column. Returns the status.
  trialInto(cell: number, value: number, target: Int8Array): string {
    target.set(this.grid);
    target[cell] = value;
    const saved = this.grid;
    this.grid = target;
    const W = this.width;
    this.drBuf.fill(0);
    this.dcBuf.fill(0);
    this.drBuf[((cell / W) | 0)] = 1;
    this.dcBuf[cell % W] = 1;
    const s = this.propagate(this.drBuf, this.dcBuf);
    this.grid = saved;
    return s;
  }

  // Probe the most uncertain cells: try both values; a contradicting value is
  // ruled out. `maxTrials` bounds the work (deterministic). Returns false when
  // a contradiction proves the current grid impossible.
  probe(maxTrials: number): boolean {
    const W = this.width;
    const H = this.height;
    void W;
    void H;
    const trialGrid = new Int8Array(this.grid.length);
    const aGrid = new Int8Array(this.grid.length);
    // Candidate cells: unknowns, ordered by row-major scan (deterministic).
    for (let pass = 0; pass < 2; pass++) {
      let moved = false;
      for (let cell = 0; cell < this.grid.length; cell++) {
        if (this.probeTrials >= maxTrials || this.lineSolves > this.budget) return true;
        if (this.grid[cell] !== UNKNOWN) continue;
        this.probeTrials++;
        const a = this.trialInto(cell, FILLED, trialGrid);
        aGrid.set(trialGrid);
        if (a === 'solved') {
          this.grid.set(trialGrid);
          return true;
        }
        this.probeTrials++;
        const b = this.trialInto(cell, EMPTY, trialGrid);
        if (b === 'solved') {
          this.grid.set(trialGrid);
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
          // Cells both trials agree on are forced.
          let changed = false;
          for (let i = 0; i < this.grid.length; i++) {
            if (this.grid[i] === UNKNOWN && aGrid[i] !== UNKNOWN && aGrid[i] === trialGrid[i]) {
              this.grid[i] = aGrid[i]!;
              changed = true;
            }
          }
          if (changed) moved = true;
        }
      }
      if (!moved) break;
      const s = this.propagate();
      if (s !== 'stuck') return s === 'solved';
    }
    return true;
  }

  // Choose the unknown cell to branch on: the line (row or column) with the
  // fewest unknown cells, and inside it the cell whose fill marginal is most
  // certain, most-likely value first. Returns [cell, value] or null.
  branchChoice(): [number, number] | null {
    const W = this.width;
    const H = this.height;
    // Fewest-unknowns line.
    let bestIsRow = true;
    let bestIdx = -1;
    let bestN = Infinity;
    for (let y = 0; y < H; y++) {
      const base = y * W;
      let n = 0;
      for (let x = 0; x < W; x++) if (this.grid[base + x] === UNKNOWN) n++;
      if (n > 0 && n < bestN) {
        bestN = n;
        bestIsRow = true;
        bestIdx = y;
      }
    }
    for (let x = 0; x < W; x++) {
      let n = 0;
      for (let y = 0; y < H; y++) if (this.grid[y * W + x] === UNKNOWN) n++;
      if (n > 0 && n < bestN) {
        bestN = n;
        bestIsRow = false;
        bestIdx = x;
      }
    }
    if (bestIdx < 0) return null;
    // Marginals for that one line only.
    const len = bestIsRow ? W : H;
    const buf = bestIsRow ? this.rowBuf : this.colBuf;
    const out = bestIsRow ? this.rowOut : this.colOut;
    if (bestIsRow) {
      const base = bestIdx * W;
      for (let x = 0; x < W; x++) buf[x] = this.grid[base + x]!;
    } else {
      for (let y = 0; y < H; y++) buf[y] = this.grid[y * W + bestIdx]!;
    }
    const marg = new Float64Array(len);
    out.fill(UNKNOWN);
    this.lineSolves++;
    if (!solveLine(buf, bestIsRow ? this.rows[bestIdx]! : this.cols[bestIdx]!, out, this.work, marg)) {
      return null;
    }
    let bestCell = -1;
    let bestCert = -1;
    let bestVal = FILLED;
    for (let i = 0; i < len; i++) {
      if (buf[i] !== UNKNOWN) continue;
      const p = marg[i]!;
      const cert = Math.max(p, 1 - p);
      if (cert > bestCert) {
        bestCert = cert;
        bestCell = bestIsRow ? bestIdx * W + i : i * W + bestIdx;
        bestVal = p >= 0.5 ? FILLED : EMPTY;
      }
    }
    return bestCell < 0 ? null : [bestCell, bestVal];
  }

  search(depth: number): boolean {
    if (this.lineSolves > this.budget) return false;
    this.nodes++;
    const status = this.propagate();
    if (status === 'solved') return true;
    if (status === 'contradiction') return false;
    if (this.lineSolves > this.budget) return false;
    // Probe at every node (like the strongest reference search): after a
    // branch, a full probe pass rules out many values at once and collapses
    // the puzzle. Bounded by the work budget.
    const ok = this.probe(100000);
    if (!ok) return false;
    const s2 = this.propagate();
    if (s2 === 'solved') return true;
    if (s2 === 'contradiction') return false;
    if (this.lineSolves > this.budget) return false;
    if (process.env.NONO_DEBUG) {
      console.error(`  [debug depth=${depth}] after probe: unknowns=${this.unknowns()} lineSolves=${this.lineSolves} probes=${this.probeTrials}`);
    }
    const choice = this.branchChoice();
    if (choice === null) return this.unknowns() === 0 && this.verify();
    const [cell, val] = choice;
    const saved = this.grid.slice();
    for (const v of [val, val === FILLED ? EMPTY : FILLED]) {
      this.grid.set(saved);
      this.grid[cell] = v;
      if (this.search(depth + 1)) return true;
      if (this.lineSolves > this.budget) {
        this.grid.set(saved);
        return false;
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

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
// Work budget per puzzle in counted line solves (deterministic, no clock).
// Sized by puzzle: small puzzles need almost nothing; the big 60-70 ones get
// a bounded share so the whole set stays well inside the 60 s wall.
function budgetFor(p: Puzzle): number {
  const cells = p.width * p.height;
  if (cells <= 900) return Number(process.env.NONO_BUDGET_SMALL ?? '20000');
  if (cells <= 2500) return Number(process.env.NONO_BUDGET_MED ?? '200000');
  return Number(process.env.NONO_BUDGET_BIG ?? '150000');
}
for (const id of readdirSync(I).sort()) {
  const puzzle = readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const solver = new Solver(puzzle, budgetFor(puzzle));
  const solved = solver.search(0);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, solver.grid));
  console.error(
    `${id}: ${puzzle.width}x${puzzle.height} solved=${solved} lineSolves=${solver.lineSolves} nodes=${solver.nodes} probes=${solver.probeTrials}`,
  );
}
