// Nonogram solver for make.fun nonogram-solver-01-run-20261202.
//
// Written from scratch in this session. Design:
//  - Exact O(n*k) forward/backward DP line solver (boolean tables plus a
//    Float64 counting DP that yields per-cell fill probabilities).
//  - Dirty row/column FIFO propagation to a fixed point.
//  - Adaptive two-sided probing (try fill / try empty, commit contradictions
//    and common inferences), with probe-impact branch scoring.
//  - Explicit DFS with an assignment trail and rollback (no whole-grid copies
//    on the search path); probes use a scratch copy.
//  - Deterministic work budgeting: budgets are counted in DP state visits,
//    never in wall-clock time, so two runs produce byte-identical output.
//  - Independent verification of every written grid before it is saved;
//    unsolved instances get a deterministic, format-valid fallback grid.
//
// Only Node built-in modules are used. No network, no clock, no randomness.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

export const UNKNOWN = 0;
export const FILLED = 1;
export const EMPTY = 2;

// ---------------------------------------------------------------------------
// Line solver
// ---------------------------------------------------------------------------

// Scratch buffers for one line solve. Sized once per puzzle instance to the
// largest line/block counts, then reused for every line (zero allocation in
// the hot loop).
export class LineWork {
  maxN: number;
  maxK: number;
  stride: number;
  A: Uint8Array;
  C: Uint8Array;
  cntA: Float64Array;
  cntC: Float64Array;
  cells: Uint8Array;
  emptyPref: Int32Array;
  diff: Int32Array;
  diffF: Float64Array;
  possEmpty: Uint8Array;
  possFilled: Uint8Array;
  forced: Int8Array;
  prob: Float64Array;
  lastForced: number;
  // Min-flips (min-plus) line tables.
  minA: Int32Array;
  minC: Int32Array;
  cellCostFilled: Int32Array;
  cellCostEmpty: Int32Array;
  // Weighted-placement DP tables. Float64: prefix sums / DP totals over
  // weights up to INF32 (1e9) overflow Int32 after ~3 cells (H3).
  dpW: Float64Array;
  wPrefF: Float64Array;
  wPrefE: Float64Array;
  outPlace: Uint8Array;

  constructor(maxN: number, maxK: number) {
    this.maxN = maxN;
    this.maxK = maxK;
    this.stride = maxK + 1;
    const cells = (maxN + 1) * (maxK + 1);
    this.A = new Uint8Array(cells);
    this.C = new Uint8Array(cells);
    this.cntA = new Float64Array(cells);
    this.cntC = new Float64Array(cells);
    this.minA = new Int32Array(cells);
    this.minC = new Int32Array(cells);
    this.cells = new Uint8Array(maxN);
    this.emptyPref = new Int32Array(maxN + 1);
    this.diff = new Int32Array(maxN + 1);
    this.diffF = new Float64Array(maxN + 1);
    this.possEmpty = new Uint8Array(maxN);
    this.possFilled = new Uint8Array(maxN);
    this.forced = new Int8Array(maxN);
    this.prob = new Float64Array(maxN);
    this.cellCostFilled = new Int32Array(maxN);
    this.cellCostEmpty = new Int32Array(maxN);
    this.dpW = new Float64Array(cells);
    this.wPrefF = new Float64Array(maxN + 1);
    this.wPrefE = new Float64Array(maxN + 1);
    this.outPlace = new Uint8Array(maxN);
    this.lastForced = 0;
  }
}

export interface WorkCounter {
  used: number;
  limit: number;
}

// Solve one line exactly.
//   cells: length-n array of UNKNOWN/FILLED/EMPTY.
//   clue: block lengths (empty array = blank line).
// Fills lw.forced (0 = no new info, else FILLED/EMPTY) for unknown cells and
// returns 0 when the line is consistent, 1 on contradiction.
// `wk` counts DP state visits; the caller decides the budget.
export function solveLine(
  lw: LineWork,
  cells: Uint8Array,
  n: number,
  clue: number[],
  wk: WorkCounter,
): number {
  const k = clue.length;
  const S = lw.stride;
  const A = lw.A;
  const C = lw.C;
  const emptyPref = lw.emptyPref;
  emptyPref[0] = 0;
  for (let i = 0; i < n; i++) emptyPref[i + 1] = emptyPref[i] + (cells[i] === EMPTY ? 1 : 0);

  // Forward table: A[i][j] = first j blocks fit in cells [0, i).
  // B(x, j) (first j blocks fit in [0, x) with cell x-1 empty) is read off A:
  //   x == 0 ? (j == 0) : (cells[x-1] != FILLED && A[x-1][j]).
  A.fill(0, 0, (n + 1) * S);
  A[0] = 1;
  for (let i = 1; i <= n; i++) {
    const st = cells[i - 1];
    const row = i * S;
    const prow = (i - 1) * S;
    if (st !== FILLED && A[prow]) A[row] = 1;
    for (let j = 1; j <= k; j++) {
      let v = 0;
      if (st !== FILLED && A[prow + j]) {
        v = 1; // cell i-1 stays empty
      } else {
        const b = clue[j - 1];
        if (i >= b && emptyPref[i] - emptyPref[i - b] === 0) {
          const x = i - b;
          let bv = 0;
          if (x === 0) bv = j - 1 === 0 ? 1 : 0;
          else if (cells[x - 1] !== FILLED && A[(x - 1) * S + (j - 1)]) bv = 1;
          if (bv) v = 1; // block j-1 ends exactly at cell i-1
        }
      }
      A[row + j] = v;
    }
  }
  wk.used += (n + 1) * (k + 1);
  if (!A[n * S + k]) return 1;

  // Backward table: C[i][j] = blocks j..k-1 fit in cells [i, n).
  // D(x, j) (blocks j.. fit in [x+1, n) with cell x empty) is read off C:
  //   x == n ? (j == k) : (cells[x] != FILLED && C[x+1][j]).
  C.fill(0, 0, (n + 1) * S);
  C[n * S + k] = 1;
  for (let i = n - 1; i >= 0; i--) {
    const st = cells[i];
    const row = i * S;
    const nrow = (i + 1) * S;
    for (let j = 0; j <= k; j++) {
      let v = 0;
      if (st !== FILLED && C[nrow + j]) {
        v = 1; // cell i stays empty
      } else if (j < k) {
        const b = clue[j];
        if (i + b <= n && emptyPref[i + b] - emptyPref[i] === 0) {
          const x = i + b;
          let dv = 0;
          if (x === n) dv = j + 1 === k ? 1 : 0;
          else if (cells[x] !== FILLED && C[(x + 1) * S + (j + 1)]) dv = 1;
          if (dv) v = 1; // block j starts exactly at cell i
        }
      }
      C[row + j] = v;
    }
  }
  wk.used += (n + 1) * (k + 1);

  // Forced cells.
  const possEmpty = lw.possEmpty;
  const possFilled = lw.possFilled;
  const forced = lw.forced;
  const diff = lw.diff;
  for (let c = 0; c < n; c++) {
    if (cells[c] === FILLED) {
      possEmpty[c] = 0;
      continue;
    }
    let pe = 0;
    for (let j = 0; j <= k; j++) {
      if (A[c * S + j] && C[(c + 1) * S + j]) {
        pe = 1;
        break;
      }
    }
    possEmpty[c] = pe;
  }
  // Possibly-filled via a difference array over all valid (block, start)
  // placements: a cell is possibly filled iff some valid placement covers it.
  diff.fill(0, 0, n + 1);
  for (let j = 0; j < k; j++) {
    const b = clue[j];
    for (let s = 0; s + b <= n; s++) {
      if (emptyPref[s + b] - emptyPref[s] !== 0) continue;
      let bv = 0;
      if (s === 0) bv = j === 0 ? 1 : 0;
      else if (cells[s - 1] !== FILLED && A[(s - 1) * S + j]) bv = 1;
      if (!bv) continue;
      const x = s + b;
      let dv = 0;
      if (x === n) dv = j + 1 === k ? 1 : 0;
      else if (cells[x] !== FILLED && C[(x + 1) * S + (j + 1)]) dv = 1;
      if (!dv) continue;
      diff[s]++;
      diff[x]--;
    }
  }
  let run = 0;
  for (let c = 0; c < n; c++) {
    run += diff[c];
    possFilled[c] = run > 0 ? 1 : 0;
  }
  wk.used += n * (k + 1);

  let nForced = 0;
  for (let c = 0; c < n; c++) {
    forced[c] = 0;
    if (cells[c] !== UNKNOWN) continue;
    if (!possEmpty[c] && !possFilled[c]) return 1;
    if (!possEmpty[c]) {
      forced[c] = FILLED;
      nForced++;
    } else if (!possFilled[c]) {
      forced[c] = EMPTY;
      nForced++;
    }
  }
  lw.lastForced = nForced;
  return 0;
}

// Counting DP: per-cell probability of being filled over all completions
// consistent with the current fixed cells. Returns the total number of
// completions (0 when the line is contradictory) and fills lw.prob.
export function lineProbabilities(
  lw: LineWork,
  cells: Uint8Array,
  n: number,
  clue: number[],
  wk: WorkCounter,
): number {
  const k = clue.length;
  const S = lw.stride;
  const cntA = lw.cntA;
  const cntC = lw.cntC;
  const emptyPref = lw.emptyPref;
  emptyPref[0] = 0;
  for (let i = 0; i < n; i++) emptyPref[i + 1] = emptyPref[i] + (cells[i] === EMPTY ? 1 : 0);

  cntA.fill(0, 0, (n + 1) * S);
  cntA[0] = 1;
  for (let i = 1; i <= n; i++) {
    const st = cells[i - 1];
    const row = i * S;
    const prow = (i - 1) * S;
    if (st !== FILLED) cntA[row] = cntA[prow];
    for (let j = 1; j <= k; j++) {
      let v = 0;
      if (st !== FILLED) v += cntA[prow + j];
      const b = clue[j - 1];
      if (i >= b && emptyPref[i] - emptyPref[i - b] === 0) {
        const x = i - b;
        let bv = 0;
        if (x === 0) bv = j - 1 === 0 ? 1 : 0;
        else if (cells[x - 1] !== FILLED) bv = cntA[(x - 1) * S + (j - 1)];
        v += bv;
      }
      cntA[row + j] = v;
    }
  }
  const total = cntA[n * S + k];
  wk.used += (n + 1) * (k + 1);
  if (total === 0) {
    lw.prob.fill(0, 0, n);
    return 0;
  }

  cntC.fill(0, 0, (n + 1) * S);
  cntC[n * S + k] = 1;
  for (let i = n - 1; i >= 0; i--) {
    const st = cells[i];
    const row = i * S;
    const nrow = (i + 1) * S;
    for (let j = 0; j <= k; j++) {
      let v = 0;
      if (st !== FILLED) v += cntC[nrow + j];
      if (j < k) {
        const b = clue[j];
        if (i + b <= n && emptyPref[i + b] - emptyPref[i] === 0) {
          const x = i + b;
          let dv = 0;
          if (x === n) dv = j + 1 === k ? 1 : 0;
          else if (cells[x] !== FILLED) dv = cntC[(x + 1) * S + (j + 1)];
          v += dv;
        }
      }
      cntC[row + j] = v;
    }
  }
  wk.used += (n + 1) * (k + 1);

  const diffF = lw.diffF;
  diffF.fill(0, 0, n + 1);
  for (let j = 0; j < k; j++) {
    const b = clue[j];
    for (let s = 0; s + b <= n; s++) {
      if (emptyPref[s + b] - emptyPref[s] !== 0) continue;
      let bv = 0;
      if (s === 0) bv = j === 0 ? 1 : 0;
      else if (cells[s - 1] !== FILLED) bv = cntA[(s - 1) * S + j];
      if (bv === 0) continue;
      const x = s + b;
      let dv = 0;
      if (x === n) dv = j + 1 === k ? 1 : 0;
      else if (cells[x] !== FILLED) dv = cntC[(x + 1) * S + (j + 1)];
      if (dv === 0) continue;
      const w = bv * dv;
      diffF[s] += w;
      diffF[x] -= w;
    }
  }
  let acc = 0;
  for (let c = 0; c < n; c++) {
    acc += diffF[c];
    lw.prob[c] = acc / total;
  }
  wk.used += n * (k + 1);
  return total;
}

const INF32 = 1000000000;
// Float64 infinity for weighted-placement DP totals (H3): sums of weights
// up to INF32 over up to 70 cells reach ~7e10, far above Int32 range.
const INF64 = 1e15;

// Cap-safe helpers for conditional min-flip costs (H1/H2). C1/C0 are the
// min-flip costs of a line conditioned on a cell being filled / empty,
// measured against the *current* grid (lineFlipDeltas). Flipping the cell
// changes its own flip cost by 1, so the min cost *after* the flip is
// min(Cs+1, Co-1), where Cs is the current value's conditional cost and Co
// the opposite value's. INF32 means "no valid placement with that value".
export function minCostAfterFlip(Cs: number, Co: number): number {
  const a = Cs >= INF32 ? INF32 : Cs + 1;
  const b = Co >= INF32 ? INF32 : Co - 1;
  return Math.min(a, b);
}

// True single-cell flip delta: post-flip line minimum minus current line
// minimum M (H1). The old code used Co - M, which is 0 whenever the
// opposite value is unreachable-or-expensive in the old grid (e.g. a 1x1
// [1] line, current empty: Co=1, M=1, delta 0, but flipping really drops
// the line cost 1 -> 0).
export function flipDelta(Cs: number, Co: number, M: number): number {
  return minCostAfterFlip(Cs, Co) - M;
}

// Transformed bestPlacement weights for one cell of the *other* line (H2):
// the weight of setting the cell to v must be the other line's true minimum
// *after* that setting, not its conditional cost against the current grid.
// Staying put costs the line minimum M = min(C1, C0); moving costs
// minCostAfterFlip(current, opposite).
// Returns [wF, wE].
export function transformedWeights(C1: number, C0: number, cur: number): [number, number] {
  const M = Math.min(C1, C0);
  if (cur === FILLED) return [M, minCostAfterFlip(C1, C0)];
  return [minCostAfterFlip(C0, C1), M];
}

// Min-flips line DP (min-plus version of solveLine): the minimum number of
// cells to flip so the line satisfies its clue, plus, for every cell, the
// minimum cost of a valid placement with that cell filled
// (lw.cellCostFilled) and with it empty (lw.cellCostEmpty). Returns the
// minimum flip count. Cells are current values (any value is flippable, so
// the result is always finite for a placeable clue).
export function lineFlipDeltas(
  lw: LineWork,
  cells: Uint8Array,
  n: number,
  clue: number[],
  wk: WorkCounter,
): number {
  const k = clue.length;
  const S = lw.stride;
  const minA = lw.minA;
  const minC = lw.minC;
  const emptyPref = lw.emptyPref;
  emptyPref[0] = 0;
  for (let i = 0; i < n; i++) emptyPref[i + 1] = emptyPref[i] + (cells[i] === EMPTY ? 1 : 0);
  const costEmpty = (c: number): number => (cells[c] === FILLED ? 1 : 0);
  const blockCost = (s: number, e: number): number => emptyPref[e] - emptyPref[s];

  // Forward: minA[i][j] = min flips for the first j blocks in [0, i).
  // B(x, j) (first j blocks in [0, x) with cell x-1 empty) = minA[x-1][j]
  //   + costEmpty(x-1), or 0 when x == 0 and j == 0.
  minA.fill(INF32, 0, (n + 1) * S);
  minA[0] = 0;
  for (let i = 1; i <= n; i++) {
    const row = i * S;
    const prow = (i - 1) * S;
    const ce = costEmpty(i - 1);
    const a0 = minA[prow];
    minA[row] = a0 >= INF32 ? INF32 : a0 + ce;
    for (let j = 1; j <= k; j++) {
      let v = minA[prow + j];
      if (v < INF32) v += ce;
      const b = clue[j - 1];
      if (i >= b) {
        const x = i - b;
        let bv = INF32;
        if (x === 0) bv = j - 1 === 0 ? 0 : INF32;
        else {
          const t = minA[(x - 1) * S + (j - 1)];
          if (t < INF32) bv = t + costEmpty(x - 1);
        }
        if (bv < INF32) {
          const cand = bv + blockCost(x, i);
          if (cand < v) v = cand;
        }
      }
      minA[row + j] = v;
    }
  }
  const totalMin = minA[n * S + k];
  wk.used += (n + 1) * (k + 1);

  // Backward: minC[i][j] = min flips for blocks j..k-1 in [i, n).
  // D(x, j) (blocks j.. in [x+1, n) with cell x empty) = minC[x+1][j]
  //   + costEmpty(x), or 0 when x == n and j == k.
  minC.fill(INF32, 0, (n + 1) * S);
  minC[n * S + k] = 0;
  for (let i = n - 1; i >= 0; i--) {
    const row = i * S;
    const nrow = (i + 1) * S;
    const ce = costEmpty(i);
    for (let j = 0; j <= k; j++) {
      let v = minC[nrow + j];
      if (v < INF32) v += ce;
      if (j < k) {
        const b = clue[j];
        if (i + b <= n) {
          const x = i + b;
          let dv = INF32;
          if (x === n) dv = j + 1 === k ? 0 : INF32;
          else {
            const t = minC[(x + 1) * S + (j + 1)];
            if (t < INF32) dv = t + costEmpty(x);
          }
          if (dv < INF32) {
            const cand = dv + blockCost(i, x);
            if (cand < v) v = cand;
          }
        }
      }
      minC[row + j] = v;
    }
  }
  wk.used += (n + 1) * (k + 1);

  // Per-cell min cost with the cell empty: costEmpty(c) + min_j
  // (minA[c][j] + minC[c+1][j]).
  const cellCostEmpty = lw.cellCostEmpty;
  const cellCostFilled = lw.cellCostFilled;
  for (let c = 0; c < n; c++) {
    let best = INF32;
    for (let j = 0; j <= k; j++) {
      const a = minA[c * S + j];
      const cc = minC[(c + 1) * S + j];
      if (a < INF32 && cc < INF32) {
        const cand = a + cc;
        if (cand < best) best = cand;
      }
    }
    cellCostEmpty[c] = best >= INF32 ? INF32 : best + costEmpty(c);
    cellCostFilled[c] = INF32;
  }
  // Per-cell min cost with the cell filled: min over valid (block, start)
  // placements covering c of B(s, j) + blockCost + D(s+b, j+1).
  for (let j = 0; j < k; j++) {
    const b = clue[j];
    for (let s = 0; s + b <= n; s++) {
      let bv = INF32;
      if (s === 0) bv = j === 0 ? 0 : INF32;
      else {
        const t = minA[(s - 1) * S + j];
        if (t < INF32) bv = t + costEmpty(s - 1);
      }
      if (bv >= INF32) continue;
      const x = s + b;
      let dv = INF32;
      if (x === n) dv = j + 1 === k ? 0 : INF32;
      else {
        const t = minC[(x + 1) * S + (j + 1)];
        if (t < INF32) dv = t + costEmpty(x);
      }
      if (dv >= INF32) continue;
      const val = bv + blockCost(s, x) + dv;
      for (let c = s; c < x; c++) {
        if (val < cellCostFilled[c]) cellCostFilled[c] = val;
      }
    }
  }
  wk.used += n * (k + 1);
  return totalMin;
}

// Best valid placement of a line under per-cell weights: choose the placement
// (a valid block layout for `clue`) minimizing sum over cells of
// (filled ? wF[c] : wE[c]). Fills lw.outPlace (1 = filled) and returns the
// minimum cost. Deterministic: ties prefer the block-ending branch.
export function bestPlacement(
  lw: LineWork,
  wF: Int32Array,
  wE: Int32Array,
  n: number,
  clue: number[],
  wk: WorkCounter,
): number {
  const k = clue.length;
  const S = lw.stride;
  const dp = lw.dpW;
  const wPrefF = lw.wPrefF;
  const wPrefE = lw.wPrefE;
  wPrefF[0] = 0;
  wPrefE[0] = 0;
  for (let i = 0; i < n; i++) {
    wPrefF[i + 1] = wPrefF[i] + wF[i];
    wPrefE[i + 1] = wPrefE[i] + wE[i];
  }
  dp.fill(INF64, 0, (n + 1) * S);
  dp[0] = 0;
  for (let i = 1; i <= n; i++) {
    const row = i * S;
    const prow = (i - 1) * S;
    const a0 = dp[prow];
    dp[row] = a0 >= INF64 ? INF64 : a0 + wE[i - 1];
    for (let j = 1; j <= k; j++) {
      let v = dp[prow + j];
      if (v < INF64) v += wE[i - 1];
      const b = clue[j - 1];
      if (i >= b) {
        const x = i - b;
        let bv = INF64;
        if (x === 0) bv = j - 1 === 0 ? 0 : INF64;
        else {
          const t = dp[(x - 1) * S + (j - 1)];
          if (t < INF64) bv = t + wE[x - 1];
        }
        if (bv < INF64) {
          const cand = bv + (wPrefF[i] - wPrefF[x]);
          if (cand < v) v = cand;
        }
      }
      dp[row + j] = v;
    }
  }
  wk.used += (n + 1) * (k + 1);
  // Backtrack.
  const out = lw.outPlace;
  out.fill(0, 0, n);
  let i = n;
  let j = k;
  while (i > 0) {
    let tookBlock = false;
    if (j > 0) {
      const b = clue[j - 1];
      if (i >= b) {
        const x = i - b;
        let bv = INF64;
        if (x === 0) bv = j - 1 === 0 ? 0 : INF64;
        else {
          const t = dp[(x - 1) * S + (j - 1)];
          if (t < INF64) bv = t + wE[x - 1];
        }
        if (bv < INF64 && dp[i * S + j] === bv + (wPrefF[i] - wPrefF[x])) tookBlock = true;
      }
    }
    if (tookBlock) {
      const b = clue[j - 1];
      for (let c = i - b; c < i; c++) out[c] = 1;
      i = i - b - 1;
      j--;
    } else {
      i--;
    }
  }
  return dp[n * S + k];
}

// ---------------------------------------------------------------------------
// Propagation state (grid + trail + dirty-line queue)
// ---------------------------------------------------------------------------

export class PropState {
  W: number;
  H: number;
  rowClues: number[][];
  colClues: number[][];
  lw: LineWork;
  wk: WorkCounter;
  grid: Uint8Array;
  unknown: number;
  rowUnk: Int32Array;
  colUnk: Int32Array;
  trail: Int32Array;
  trailLen: number;
  queue: Int32Array;
  qHead: number;
  qTail: number;
  qCap: number;
  inQueue: Uint8Array;

  constructor(W: number, H: number, rowClues: number[][], colClues: number[][], lw: LineWork, wk: WorkCounter) {
    this.W = W;
    this.H = H;
    this.rowClues = rowClues;
    this.colClues = colClues;
    this.lw = lw;
    this.wk = wk;
    this.grid = new Uint8Array(W * H);
    this.unknown = W * H;
    this.rowUnk = new Int32Array(H).fill(W);
    this.colUnk = new Int32Array(W).fill(H);
    this.trail = new Int32Array(W * H);
    this.trailLen = 0;
    this.qCap = W + H + 8;
    this.queue = new Int32Array(this.qCap);
    this.qHead = 0;
    this.qTail = 0;
    this.inQueue = new Uint8Array(W + H);
    // Queue every line initially.
    for (let id = 0; id < W + H; id++) this.enqueue(id);
  }

  enqueue(id: number): void {
    if (this.inQueue[id]) return;
    this.inQueue[id] = 1;
    this.queue[this.qTail] = id;
    this.qTail = (this.qTail + 1) % this.qCap;
  }

  clearQueue(): void {
    this.qHead = 0;
    this.qTail = 0;
    this.inQueue.fill(0);
  }

  setCell(idx: number, v: number): void {
    this.grid[idx] = v;
    this.trail[this.trailLen++] = idx;
    this.unknown--;
    const y = (idx / this.W) | 0;
    const x = idx - y * this.W;
    this.rowUnk[y]--;
    this.colUnk[x]--;
    this.enqueue(y);
    this.enqueue(this.H + x);
  }

  undo(toLen: number): void {
    while (this.trailLen > toLen) {
      const idx = this.trail[--this.trailLen];
      this.grid[idx] = UNKNOWN;
      this.unknown++;
      const y = (idx / this.W) | 0;
      const x = idx - y * this.W;
      this.rowUnk[y]++;
      this.colUnk[x]++;
    }
  }

  cloneFrom(other: PropState): void {
    this.grid.set(other.grid);
    this.unknown = other.unknown;
    this.rowUnk.set(other.rowUnk);
    this.colUnk.set(other.colUnk);
    this.trailLen = 0;
    this.clearQueue();
  }

  // Verify one full line directly (cheap run-length check).
  verifyLine(id: number): boolean {
    const clue = id < this.H ? this.rowClues[id] : this.colClues[id - this.H];
    const n = id < this.H ? this.W : this.H;
    let bi = 0;
    let runLen = 0;
    for (let c = 0; c < n; c++) {
      const idx = id < this.H ? id * this.W + c : c * this.W + (id - this.H);
      if (this.grid[idx] === FILLED) {
        runLen++;
      } else {
        if (runLen > 0) {
          if (bi >= clue.length || clue[bi] !== runLen) return false;
          bi++;
          runLen = 0;
        }
      }
    }
    if (runLen > 0) {
      if (bi >= clue.length || clue[bi] !== runLen) return false;
      bi++;
    }
    return bi === clue.length;
  }

  // Solve one line (by id) and apply its forced cells.
  // Returns 0 ok, 1 contradiction.
  solveLineId(id: number): number {
    if (id < this.H) {
      if (this.rowUnk[id] === 0) return this.verifyLine(id) ? 0 : 1;
      const y = id;
      const n = this.W;
      const cells = this.lw.cells;
      const base = y * this.W;
      for (let c = 0; c < n; c++) cells[c] = this.grid[base + c];
      const r = solveLine(this.lw, cells, n, this.rowClues[y], this.wk);
      if (r === 1) return 1;
      const forced = this.lw.forced;
      for (let c = 0; c < n; c++) {
        if (forced[c]) this.setCell(base + c, forced[c]);
      }
      return 0;
    }
    const x = id - this.H;
    if (this.colUnk[x] === 0) return this.verifyLine(id) ? 0 : 1;
    const n = this.H;
    const cells = this.lw.cells;
    for (let c = 0; c < n; c++) cells[c] = this.grid[c * this.W + x];
    const r = solveLine(this.lw, cells, n, this.colClues[x], this.wk);
    if (r === 1) return 1;
    const forced = this.lw.forced;
    for (let c = 0; c < n; c++) {
      if (forced[c]) this.setCell(c * this.W + x, forced[c]);
    }
    return 0;
  }

  // Propagate dirty lines to a fixed point.
  // Returns 0 ok, 1 contradiction, 2 work budget exhausted.
  propagate(): number {
    while (this.qHead !== this.qTail) {
      if (this.wk.used > this.wk.limit) return 2;
      const id = this.queue[this.qHead];
      this.qHead = (this.qHead + 1) % this.qCap;
      this.inQueue[id] = 0;
      if (this.solveLineId(id) === 1) return 1;
    }
    return 0;
  }

  // Full independent verification of the whole grid.
  verify(): boolean {
    for (let y = 0; y < this.H; y++) if (!this.verifyLine(y)) return false;
    for (let x = 0; x < this.W; x++) if (!this.verifyLine(this.H + x)) return false;
    return true;
  }
}

// ---------------------------------------------------------------------------
// Search: probing + DFS
// ---------------------------------------------------------------------------

export interface ProbeResult {
  status: 'ok' | 'contradiction' | 'budget' | 'solved';
  idxs: number[];
  vals: number[];
}

export class NonogramSolver {
  W: number;
  H: number;
  rowClues: number[][];
  colClues: number[][];
  lw: LineWork;
  wk: WorkCounter;
  main: PropState;
  scratch: PropState;
  bestIdx: number;
  bestD0: number;
  bestD1: number;
  nodes: number;
  // H4: deterministic branch variant (0 = default). Later phases retry an
  // unsolved instance with a different variant so the search does not
  // repeat an identical prefix: variant 1 reverses the branch value order
  // and the candidate tie-break; variant 2 prioritises row/column
  // probability disagreement over tightness when ordering candidates.
  variant: number;

  constructor(W: number, H: number, rowClues: number[][], colClues: number[][], wk: WorkCounter, variant = 0) {
    this.W = W;
    this.H = H;
    this.rowClues = rowClues;
    this.colClues = colClues;
    let maxK = 0;
    for (const c of rowClues) maxK = Math.max(maxK, c.length);
    for (const c of colClues) maxK = Math.max(maxK, c.length);
    this.lw = new LineWork(Math.max(W, H), maxK);
    this.wk = wk;
    this.main = new PropState(W, H, rowClues, colClues, this.lw, wk);
    this.scratch = new PropState(W, H, rowClues, colClues, this.lw, wk);
    this.bestIdx = -1;
    this.bestD0 = 0;
    this.bestD1 = 0;
    this.nodes = 0;
    this.variant = variant;
  }

  // Probe: copy the current grid, fix one cell, propagate on the copy.
  probe(idx: number, value: number): ProbeResult {
    const s = this.scratch;
    s.cloneFrom(this.main);
    s.setCell(idx, value);
    const r = s.propagate();
    if (r === 1) return { status: 'contradiction', idxs: [], vals: [] };
    if (r === 2) return { status: 'budget', idxs: [], vals: [] };
    if (s.unknown === 0) {
      if (!s.verify()) return { status: 'contradiction', idxs: [], vals: [] };
      return { status: 'solved', idxs: [], vals: [] };
    }
    const n = s.trailLen;
    const idxs = new Array<number>(n);
    const vals = new Array<number>(n);
    for (let i = 0; i < n; i++) {
      const ci = s.trail[i];
      idxs[i] = ci;
      vals[i] = s.grid[ci];
    }
    return { status: 'ok', idxs, vals };
  }

  // Adopt the scratch grid wholesale (used when a probe solved the puzzle).
  adoptScratch(): void {
    this.main.grid.set(this.scratch.grid);
    this.main.unknown = 0;
    this.main.rowUnk.fill(0);
    this.main.colUnk.fill(0);
    this.main.trailLen = 0;
    this.main.clearQueue();
  }

  // One probing round over candidate unknown cells.
  // Returns 'progress' (committed something), 'stalled' (nothing forced,
  // best branch recorded), 'solved', 'contradiction', 'budget'.
  probeRound(): string {
    const m = this.main;
    const unk = m.unknown;
    let kMax: number;
    if (unk > 1500) kMax = 16;
    else if (unk > 500) kMax = 24;
    else if (unk > 100) kMax = 32;
    else kMax = unk;

    // Candidates: most constrained first (fewest unknowns in row+column),
    // ties by lowest flat index (deterministic). The counting-DP ordering
    // (review item C) was tried and reverted: on i006 it raised the work
    // to solve from 30.7M to 54.2M, because every probe round paid for a
    // full counting-DP pass over all lines. H4 variants only change the
    // deterministic tie-break / direction, at no extra DP cost.
    const cand: number[] = [];
    for (let i = 0; i < m.grid.length; i++) if (m.grid[i] === UNKNOWN) cand.push(i);
    cand.sort((a, b) => {
      const ya = (a / this.W) | 0;
      const yb = (b / this.W) | 0;
      const sa = m.rowUnk[ya] + m.colUnk[a - ya * this.W];
      const sb = m.rowUnk[yb] + m.colUnk[b - yb * this.W];
      if (sa !== sb) return this.variant === 2 ? sb - sa : sa - sb;
      return this.variant === 1 ? b - a : a - b;
    });
    const take = Math.min(kMax, cand.length);

    this.bestIdx = -1;
    let bestS = -1;
    for (let ci = 0; ci < take; ci++) {
      const idx = cand[ci];
      if (this.wk.used > this.wk.limit) return 'budget';
      const pE = this.probe(idx, EMPTY);
      if (pE.status === 'contradiction') {
        m.setCell(idx, FILLED);
        return 'progress';
      }
      if (pE.status === 'budget') return 'budget';
      if (pE.status === 'solved') {
        this.adoptScratch();
        return 'solved';
      }
      const pF = this.probe(idx, FILLED);
      if (pF.status === 'contradiction') {
        m.setCell(idx, EMPTY);
        return 'progress';
      }
      if (pF.status === 'budget') return 'budget';
      if (pF.status === 'solved') {
        this.adoptScratch();
        return 'solved';
      }
      // Common inferences: assigned by both probes with the same value.
      const inE = new Set<number>(pE.idxs);
      const valE = new Map<number, number>();
      for (let i = 0; i < pE.idxs.length; i++) valE.set(pE.idxs[i], pE.vals[i]);
      let committed = false;
      for (let i = 0; i < pF.idxs.length; i++) {
        const cIdx = pF.idxs[i];
        if (inE.has(cIdx) && valE.get(cIdx) === pF.vals[i] && m.grid[cIdx] === UNKNOWN) {
          m.setCell(cIdx, pF.vals[i]);
          committed = true;
        }
      }
      if (committed) return 'progress';
      const d0 = pE.idxs.length;
      const d1 = pF.idxs.length;
      const s = 4 * Math.min(d0, d1) + Math.max(d0, d1);
      if (s > bestS) {
        bestS = s;
        this.bestIdx = idx;
        this.bestD0 = d0;
        this.bestD1 = d1;
      }
    }
    return 'stalled';
  }

  // Value order for the branch cell: combine row/column fill probabilities.
  branchOrder(idx: number): number[] {
    const y = (idx / this.W) | 0;
    const x = idx - y * this.W;
    const cells = this.lw.cells;
    let pRow = 0.5;
    let pCol = 0.5;
    const base = y * this.W;
    for (let c = 0; c < this.W; c++) cells[c] = this.main.grid[base + c];
    if (lineProbabilities(this.lw, cells, this.W, this.rowClues[y], this.wk) > 0) {
      pRow = this.lw.prob[x];
    }
    for (let c = 0; c < this.H; c++) cells[c] = this.main.grid[c * this.W + x];
    if (lineProbabilities(this.lw, cells, this.H, this.colClues[x], this.wk) > 0) {
      pCol = this.lw.prob[y];
    }
    const w1 = pRow * pCol;
    const w0 = (1 - pRow) * (1 - pCol);
    const ph = w1 + w0 > 0 ? w1 / (w1 + w0) : 0.5;
    const order = ph >= 0.5 ? [FILLED, EMPTY] : [EMPTY, FILLED];
    // H4 variant 1 tries the less likely value first (different prefix).
    return this.variant === 1 ? order.reverse() : order;
  }

  // Depth-first search with trail rollback.
  // Returns 'solved' | 'failed' | 'budget' | 'deep'.
  // H8: deterministic depth guard — beyond MAX_DEPTH the search returns
  // the distinct status 'deep' (an unfinished result, not a proof of
  // failure) instead of recursing until the stack overflows.
  dfs(depth = 0): string {
    if (depth > 4000) return 'deep';
    for (;;) {
      const r = this.main.propagate();
      if (r === 1) return 'failed';
      if (r === 2) return 'budget';
      if (this.main.unknown === 0) return this.main.verify() ? 'solved' : 'failed';
      const pr = this.probeRound();
      if (pr === 'solved') return 'solved';
      if (pr === 'contradiction') return 'failed';
      if (pr === 'budget') return 'budget';
      if (pr === 'progress') continue;
      // Stalled: branch on the best probed cell.
      if (this.bestIdx < 0) return 'failed';
      const idx = this.bestIdx;
      const order = this.branchOrder(idx);
      this.nodes++;
      const cp = this.main.trailLen;
      for (const v of order) {
        this.main.setCell(idx, v);
        const r2 = this.dfs(depth + 1);
        if (r2 === 'solved') return 'solved';
        if (r2 === 'budget' || r2 === 'deep') {
          this.main.undo(cp);
          return r2;
        }
        this.main.undo(cp);
      }
      return 'failed';
    }
  }

  solve(): string {
    return this.dfs();
  }
}

// ---------------------------------------------------------------------------
// Local search (min-conflicts): coordinate descent over whole-line placements
// + single-cell greedy flips + deterministic iterated-local-search kicks.
// Used only as a bonus attempt for instances the exact search could not
// solve; it replaces a grid only when it reaches total cost 0 (a verified
// solution). All choices are deterministic; effort is bounded by the shared
// work counter.
// ---------------------------------------------------------------------------

export class LocalSearch {
  W: number;
  H: number;
  rowClues: number[][];
  colClues: number[][];
  lw: LineWork;
  wk: WorkCounter;
  grid: Uint8Array;
  lineBuf: Uint8Array;
  rowCost: Int32Array;
  colCost: Int32Array;
  rowCF: Int32Array[];
  rowCE: Int32Array[];
  colCF: Int32Array[];
  colCE: Int32Array[];
  rowDelta: Int32Array;
  colDelta: Int32Array;
  wF: Int32Array;
  wE: Int32Array;
  bestCost: number;
  bestGrid: Uint8Array;

  constructor(W: number, H: number, rowClues: number[][], colClues: number[][], wk: WorkCounter) {
    this.W = W;
    this.H = H;
    this.rowClues = rowClues;
    this.colClues = colClues;
    let maxK = 0;
    for (const c of rowClues) maxK = Math.max(maxK, c.length);
    for (const c of colClues) maxK = Math.max(maxK, c.length);
    this.lw = new LineWork(Math.max(W, H), maxK);
    this.wk = wk;
    const N = W * H;
    this.grid = new Uint8Array(N).fill(EMPTY);
    this.lineBuf = new Uint8Array(Math.max(W, H));
    this.rowCost = new Int32Array(H);
    this.colCost = new Int32Array(W);
    this.rowCF = Array.from({ length: H }, () => new Int32Array(W));
    this.rowCE = Array.from({ length: H }, () => new Int32Array(W));
    this.colCF = Array.from({ length: W }, () => new Int32Array(H));
    this.colCE = Array.from({ length: W }, () => new Int32Array(H));
    this.rowDelta = new Int32Array(N);
    this.colDelta = new Int32Array(N);
    this.wF = new Int32Array(Math.max(W, H));
    this.wE = new Int32Array(Math.max(W, H));
    this.initGrid();
    for (let y = 0; y < H; y++) this.recomputeRow(y);
    for (let x = 0; x < W; x++) this.recomputeCol(x);
    this.bestCost = this.totalCost();
    this.bestGrid = new Uint8Array(this.grid);
  }

  // F: start from the exact propagator's root grid instead of all-empty.
  // Known cells come from propagation to a fixed point; unknown cells are
  // completed row by row with weighted placements (column transformed
  // weights), with forced cells hard-respected (opposite weight = INF32).
  // On any propagation failure / budget exhaustion, fall back to the old
  // all-empty start. The result is a complete grid whose rows already
  // satisfy their clues, instead of a blank grid with every line violated.
  initGrid(): void {
    const N = this.W * this.H;
    this.grid.fill(EMPTY);
    let forced: Uint8Array | null = null;
    try {
      const solver = new NonogramSolver(this.W, this.H, this.rowClues, this.colClues, this.wk);
      if (solver.main.propagate() === 0 && solver.main.unknown < N) {
        forced = new Uint8Array(solver.main.grid);
      }
    } catch {
      forced = null;
    }
    if (!forced) return;
    for (let i = 0; i < N; i++) this.grid[i] = forced[i] === UNKNOWN ? EMPTY : forced[i];
    if (forced.every((v) => v !== UNKNOWN)) return; // already complete
    for (let y = 0; y < this.H; y++) this.recomputeRow(y);
    for (let x = 0; x < this.W; x++) this.recomputeCol(x);
    for (let y = 0; y < this.H; y++) {
      if (this.wk.used > this.wk.limit) return;
      for (let x = 0; x < this.W; x++) {
        const [wf, we] = transformedWeights(this.colCF[x][y], this.colCE[x][y], this.grid[y * this.W + x]);
        this.wF[x] = wf;
        this.wE[x] = we;
        if (forced[y * this.W + x] === FILLED) this.wE[x] = INF32;
        else if (forced[y * this.W + x] === EMPTY) this.wF[x] = INF32;
      }
      bestPlacement(this.lw, this.wF, this.wE, this.W, this.rowClues[y], this.wk);
      const place = this.lw.outPlace;
      const changed: number[] = [];
      for (let x = 0; x < this.W; x++) {
        const v = place[x] ? FILLED : EMPTY;
        if (forced[y * this.W + x] !== UNKNOWN && v !== forced[y * this.W + x]) continue; // never override a forced cell
        if (this.grid[y * this.W + x] !== v) { this.grid[y * this.W + x] = v; changed.push(x); }
      }
      this.recomputeRow(y);
      for (const x of changed) this.recomputeCol(x);
    }
  }

  recomputeRow(y: number): void {
    for (let x = 0; x < this.W; x++) this.lineBuf[x] = this.grid[y * this.W + x];
    this.rowCost[y] = lineFlipDeltas(this.lw, this.lineBuf, this.W, this.rowClues[y], this.wk);
    this.rowCF[y].set(this.lw.cellCostFilled.subarray(0, this.W));
    this.rowCE[y].set(this.lw.cellCostEmpty.subarray(0, this.W));
    for (let x = 0; x < this.W; x++) {
      const idx = y * this.W + x;
      // H1: true post-flip line minimum minus current line minimum.
      this.rowDelta[idx] = this.grid[idx] === FILLED
        ? flipDelta(this.rowCF[y][x], this.rowCE[y][x], this.rowCost[y])
        : flipDelta(this.rowCE[y][x], this.rowCF[y][x], this.rowCost[y]);
    }
  }

  recomputeCol(x: number): void {
    for (let y = 0; y < this.H; y++) this.lineBuf[y] = this.grid[y * this.W + x];
    this.colCost[x] = lineFlipDeltas(this.lw, this.lineBuf, this.H, this.colClues[x], this.wk);
    this.colCF[x].set(this.lw.cellCostFilled.subarray(0, this.H));
    this.colCE[x].set(this.lw.cellCostEmpty.subarray(0, this.H));
    for (let y = 0; y < this.H; y++) {
      const idx = y * this.W + x;
      // H1: see recomputeRow.
      this.colDelta[idx] = this.grid[idx] === FILLED
        ? flipDelta(this.colCF[x][y], this.colCE[x][y], this.colCost[x])
        : flipDelta(this.colCE[x][y], this.colCF[x][y], this.colCost[x]);
    }
  }

  totalCost(): number {
    let s = 0;
    for (let y = 0; y < this.H; y++) s += this.rowCost[y];
    for (let x = 0; x < this.W; x++) s += this.colCost[x];
    return s;
  }

  restoreBest(): void {
    this.grid.set(this.bestGrid);
    for (let y = 0; y < this.H; y++) this.recomputeRow(y);
    for (let x = 0; x < this.W; x++) this.recomputeCol(x);
  }

  // One coordinate-descent sweep set; returns true when solved.
  // H2: bestPlacement weights are the *transformed* other-line costs
  // (true minimum after the setting), and `cur` is the true current total
  // for this line (row minimum + sum of column minima), so the predicted
  // change pc - cur equals the actual total-cost change of the move.
  // H6: the budget is checked before every atomic place+recompute
  // operation, not once per sweep; aborting mid-sweep leaves the cached
  // costs consistent with the grid because no partial move is applied.
  coordinateDescent(): boolean {
    for (let sweep = 0; sweep < 30; sweep++) {
      if (this.wk.used > this.wk.limit) return false;
      let improved = false;
      for (let y = 0; y < this.H; y++) {
        if (this.wk.used > this.wk.limit) return false;
        let cur = this.rowCost[y];
        for (let x = 0; x < this.W; x++) {
          const [wf, we] = transformedWeights(this.colCF[x][y], this.colCE[x][y], this.grid[y * this.W + x]);
          this.wF[x] = wf;
          this.wE[x] = we;
          cur += Math.min(this.colCF[x][y], this.colCE[x][y]);
        }
        const pc = bestPlacement(this.lw, this.wF, this.wE, this.W, this.rowClues[y], this.wk);
        if (pc < cur) {
          const place = this.lw.outPlace;
          const changed: number[] = [];
          for (let x = 0; x < this.W; x++) {
            const v = place[x] ? FILLED : EMPTY;
            if (this.grid[y * this.W + x] !== v) { this.grid[y * this.W + x] = v; changed.push(x); }
          }
          this.recomputeRow(y);
          for (const x of changed) this.recomputeCol(x);
          improved = true;
        }
      }
      for (let x = 0; x < this.W; x++) {
        if (this.wk.used > this.wk.limit) return false;
        let cur = this.colCost[x];
        for (let y = 0; y < this.H; y++) {
          const [wf, we] = transformedWeights(this.rowCF[y][x], this.rowCE[y][x], this.grid[y * this.W + x]);
          this.wF[y] = wf;
          this.wE[y] = we;
          cur += Math.min(this.rowCF[y][x], this.rowCE[y][x]);
        }
        const pc = bestPlacement(this.lw, this.wF, this.wE, this.H, this.colClues[x], this.wk);
        if (pc < cur) {
          const place = this.lw.outPlace;
          const changed: number[] = [];
          for (let y = 0; y < this.H; y++) {
            const v = place[y] ? FILLED : EMPTY;
            if (this.grid[y * this.W + x] !== v) { this.grid[y * this.W + x] = v; changed.push(y); }
          }
          this.recomputeCol(x);
          for (const y of changed) this.recomputeRow(y);
          improved = true;
        }
      }
      if (this.totalCost() === 0) return true;
      if (!improved) return false;
    }
    return this.totalCost() === 0;
  }

  // Greedy single-cell flips; returns true when solved.
  // H6: budget checked before applying the chosen flip (the atomic
  // flip+recompute), so an abort never leaves cached costs inconsistent.
  // H7: the O(N) best-flip scan is uncounted DP work, so each scan is
  // charged N work units (conservative bookkeeping, not wall clock).
  singleCellDescent(): boolean {
    const N = this.W * this.H;
    for (let flips = 0; flips < 200000; flips++) {
      if (this.wk.used > this.wk.limit) return false;
      if (this.totalCost() === 0) return true;
      let bi = -1;
      let bd = 0;
      for (let i = 0; i < N; i++) {
        const d = this.rowDelta[i] + this.colDelta[i];
        if (d < bd) { bd = d; bi = i; }
      }
      this.wk.used += N;
      if (bi < 0) return false;
      if (this.wk.used > this.wk.limit) return false;
      this.grid[bi] = this.grid[bi] === FILLED ? EMPTY : FILLED;
      const y = (bi / this.W) | 0;
      const x = bi - y * this.W;
      this.recomputeRow(y);
      this.recomputeCol(x);
    }
    return this.totalCost() === 0;
  }

  localSearch(): boolean {
    for (;;) {
      if (this.coordinateDescent()) return true;
      if (this.singleCellDescent()) return true;
      const before = this.totalCost();
      if (this.coordinateDescent()) return true;
      if (this.totalCost() < before) continue;
      return false;
    }
  }

  // Deterministic kick: re-place a most-violated line with a penalty for
  // keeping its current cell values.
  kick(k: number): void {
    const worst: { c: number; isRow: boolean; id: number }[] = [];
    for (let y = 0; y < this.H; y++) worst.push({ c: this.rowCost[y], isRow: true, id: y });
    for (let x = 0; x < this.W; x++) worst.push({ c: this.colCost[x], isRow: false, id: x });
    worst.sort((a, b) => b.c - a.c || (a.isRow === b.isRow ? a.id - b.id : a.isRow ? -1 : 1));
    const pick = worst[k % Math.min(5, worst.length)];
    const pen = 1 + (Math.floor(k / 5) % 4);
    if (pick.isRow) {
      const y = pick.id;
      for (let x = 0; x < this.W; x++) {
        // H2: transform to true post-setting minima first, then penalise
        // keeping the current value (diversity penalty on the stay weight).
        const [wf, we] = transformedWeights(this.colCF[x][y], this.colCE[x][y], this.grid[y * this.W + x]);
        this.wF[x] = wf + (this.grid[y * this.W + x] === FILLED ? pen : 0);
        this.wE[x] = we + (this.grid[y * this.W + x] === EMPTY ? pen : 0);
      }
      bestPlacement(this.lw, this.wF, this.wE, this.W, this.rowClues[y], this.wk);
      const place = this.lw.outPlace;
      const changed: number[] = [];
      for (let x = 0; x < this.W; x++) {
        const v = place[x] ? FILLED : EMPTY;
        if (this.grid[y * this.W + x] !== v) { this.grid[y * this.W + x] = v; changed.push(x); }
      }
      this.recomputeRow(y);
      for (const x of changed) this.recomputeCol(x);
    } else {
      const x = pick.id;
      for (let y = 0; y < this.H; y++) {
        // H2: transform first, then penalise keeping the current value.
        const [wf, we] = transformedWeights(this.rowCF[y][x], this.rowCE[y][x], this.grid[y * this.W + x]);
        this.wF[y] = wf + (this.grid[y * this.W + x] === FILLED ? pen : 0);
        this.wE[y] = we + (this.grid[y * this.W + x] === EMPTY ? pen : 0);
      }
      bestPlacement(this.lw, this.wF, this.wE, this.H, this.colClues[x], this.wk);
      const place = this.lw.outPlace;
      const changed: number[] = [];
      for (let y = 0; y < this.H; y++) {
        const v = place[y] ? FILLED : EMPTY;
        if (this.grid[y * this.W + x] !== v) { this.grid[y * this.W + x] = v; changed.push(y); }
      }
      this.recomputeCol(x);
      for (const y of changed) this.recomputeRow(y);
    }
  }

  // Run local search + kicks until solved or the work budget is exhausted.
  // Returns true when a verified solution was found (grid holds it).
  run(maxKicks: number): boolean {
    if (this.localSearch()) return true;
    this.bestCost = this.totalCost();
    this.bestGrid = new Uint8Array(this.grid);
    for (let k = 0; k < maxKicks; k++) {
      if (this.wk.used > this.wk.limit) return false;
      this.kick(k);
      if (this.localSearch()) return true;
      const after = this.totalCost();
      if (after < this.bestCost) {
        this.bestCost = after;
        this.bestGrid = new Uint8Array(this.grid);
      } else {
        this.restoreBest();
      }
    }
    return false;
  }
}

// ---------------------------------------------------------------------------
// Puzzle I/O and driver
// ---------------------------------------------------------------------------

export interface Puzzle {
  id: string;
  W: number;
  H: number;
  rows: number[][];
  cols: number[][];
  // M21: set when the clues failed to parse but the header was usable;
  // such an instance is never solved, only given a format-valid fallback.
  parseFailed?: boolean;
}

export function parsePuzzle(id: string, text: string): Puzzle {
  // M20: parse per the official grammar — fields separated by any
  // whitespace, no assumption of exactly one space. Throws on malformed
  // input (the caller writes a format-valid fallback instead of silently
  // skipping the instance, M21).
  const lines = text.trim().split(/\r?\n/);
  if (lines.length < 1) throw new Error(`puzzle ${id}: empty file`);
  const head = lines[0].trim().split(/\s+/);
  if (head.length !== 2) throw new Error(`puzzle ${id}: bad header ${JSON.stringify(lines[0])}`);
  const W = Number(head[0]);
  const H = Number(head[1]);
  if (!Number.isInteger(W) || !Number.isInteger(H) || W <= 0 || H <= 0) {
    throw new Error(`puzzle ${id}: bad dimensions ${JSON.stringify(lines[0])}`);
  }
  if (lines.length < 1 + H + W) {
    throw new Error(`puzzle ${id}: expected ${1 + H + W} lines, got ${lines.length}`);
  }
  const clue = (l: string, what: string): number[] => {
    const t = l.trim();
    if (t === '' || t === '0') return [];
    const parts = t.split(/\s+/).map(Number);
    for (const v of parts) {
      if (!Number.isInteger(v) || v < 0) throw new Error(`puzzle ${id}: bad clue ${what}: ${JSON.stringify(l)}`);
    }
    return parts;
  };
  const rows: number[][] = [];
  const cols: number[][] = [];
  for (let y = 0; y < H; y++) rows.push(clue(lines[1 + y], `row ${y}`));
  for (let x = 0; x < W; x++) cols.push(clue(lines[1 + H + x], `col ${x}`));
  return { id, W, H, rows, cols };
}

// Best-effort header read for a puzzle whose clues failed to parse (M21):
// if the dimensions are known, a format-valid all-empty fallback can still
// be written. Returns null when even the header is unusable.
export function parsePuzzleHeader(id: string, text: string): { W: number; H: number } | null {
  try {
    const first = text.trim().split(/\r?\n/)[0].trim().split(/\s+/);
    if (first.length !== 2) return null;
    const W = Number(first[0]);
    const H = Number(first[1]);
    if (!Number.isInteger(W) || !Number.isInteger(H) || W <= 0 || H <= 0) return null;
    return { W, H };
  } catch {
    return null;
  }
}

export function gridToText(grid: Uint8Array, W: number, H: number): string {
  const out: string[] = [];
  for (let y = 0; y < H; y++) {
    let line = '';
    for (let x = 0; x < W; x++) line += grid[y * W + x] === FILLED ? '#' : '.';
    out.push(line);
  }
  return out.join('\n') + '\n';
}

// Total deterministic work budget (DP state visits) for the whole set.
// Calibrated on the practice set; see BUILD_LOG.md. The exact search gets
// the first two thirds; the local search gets the last third for instances
// the exact search could not solve.
const TOTAL_WORK = 600000000;
const DFS_WORK = (TOTAL_WORK * 2) / 3;

export interface AttemptResult {
  status: string;
  workUsed: number;
  nodes: number;
  grid: Uint8Array;
}

function solveOne(p: Puzzle, wk: WorkCounter, cap: number, variant = 0): AttemptResult {
  wk.limit = wk.used + cap;
  try {
    const solver = new NonogramSolver(p.W, p.H, p.rows, p.cols, wk, variant);
    const status = solver.solve();
    return { status, workUsed: wk.used, nodes: solver.nodes, grid: solver.main.grid };
  } catch {
    // M21: a solver exception never kills the whole set; this instance
    // falls back to the all-empty grid written up front (M24).
    return { status: 'error', workUsed: wk.used, nodes: 0, grid: new Uint8Array(p.W * p.H) };
  }
}

function main(): void {
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(I).sort();
  const puzzles: Puzzle[] = [];
  for (const id of ids) {
    // M21: every readable instance gets an output, even when parsing or
    // solving fails. Only a directory entry with no readable puzzle.txt
    // and no usable header is excluded (nothing is known about it).
    let text: string;
    try {
      text = readFileSync(join(I, id, 'puzzle.txt'), 'utf8');
    } catch {
      console.error(`instance ${id}: puzzle.txt unreadable, skipped`);
      continue;
    }
    try {
      puzzles.push(parsePuzzle(id, text));
    } catch (e) {
      console.error(`instance ${id}: parse failed (${e instanceof Error ? e.message : e}), writing fallback`);
      const hdr = parsePuzzleHeader(id, text);
      if (!hdr) continue;
      puzzles.push({
        id,
        W: hdr.W,
        H: hdr.H,
        rows: Array.from({ length: hdr.H }, () => [] as number[]),
        cols: Array.from({ length: hdr.W }, () => [] as number[]),
        parseFailed: true,
      });
    }
  }

  // M24: write a format-valid fallback for every instance up front, then
  // overwrite with solved / partial grids as they are produced, so a
  // later crash never leaves an already-known instance without output.
  for (const p of puzzles) {
    try {
      mkdirSync(join(O, p.id), { recursive: true });
      writeFileSync(join(O, p.id, 'solution.txt'), gridToText(new Uint8Array(p.W * p.H), p.W, p.H));
    } catch (e) {
      console.error(`instance ${p.id}: fallback write failed (${e instanceof Error ? e.message : e})`);
    }
  }

  const wk: WorkCounter = { used: 0, limit: TOTAL_WORK };
  const order = [...puzzles].sort((a, b) => a.W * a.H - b.W * b.H);
  const results = new Map<string, AttemptResult>();

  // Exact search in three phases (40/40/20 of the DFS budget).
  // H5: each phase has two stages. Stage A gives every unsolved instance
  // a guaranteed minimum first slice (2% of the phase budget), so no
  // instance can be starved by earlier ones. Stage B hands out
  // continuation slices only after every unsolved instance has had its
  // first slice, to instances that ran out of budget ('budget'/'deep'),
  // smallest first, at 3x their size-weighted share of the stage-B pool,
  // with proportions recomputed over the remaining unsolved instances
  // each pass; unused budget rolls into later passes/phases. Slices must
  // stay large because each attempt restarts DFS from scratch: a 1x
  // share (~12M for i006) can never finish a search that needs ~31M in
  // one run, which is why the first version of this fix scored 400,000.
  // H4: later phases use a different deterministic branch variant, so a
  // retry does not repeat an identical search prefix.
  const phaseEnds = [DFS_WORK * 0.4, DFS_WORK * 0.8, DFS_WORK];
  for (let phase = 0; phase < 3; phase++) {
    const phaseEnd = phaseEnds[phase];
    const phaseBudget = phaseEnd - (phase === 0 ? 0 : phaseEnds[phase - 1]);
    // Stage A: guaranteed minimum first slice for every unsolved instance.
    const minFirst = phaseBudget * 0.02;
    {
      const pending = order.filter((p) => {
        if (p.parseFailed) return false;
        const r = results.get(p.id);
        return !r || r.status !== 'solved';
      });
      for (const p of pending) {
        if (wk.used >= phaseEnd) break;
        const cap = Math.min(phaseEnd - wk.used, minFirst);
        if (cap <= 0) break;
        const res = solveOne(p, wk, cap, phase);
        const prev = results.get(p.id);
        if (res.status === 'solved' || !prev) {
          results.set(p.id, res);
        } else if (res.status === 'budget' || res.status === 'deep') {
          results.set(p.id, res);
        } else {
          // 'failed'/'error': record the status (so later stages do not
          // retry the identical search) but keep the furthest grid seen.
          results.set(p.id, { ...res, grid: prev.grid });
        }
      }
    }
    // Stage B: continuation slices for instances that ran out of budget.
    for (let pass = 0; ; pass++) {
      if (wk.used >= phaseEnd) break;
      const cont = order.filter((p) => {
        if (p.parseFailed) return false;
        const r = results.get(p.id);
        return !!r && r.status !== 'solved' && (r.status === 'budget' || r.status === 'deep');
      });
      if (cont.length === 0) break;
      const pool = phaseEnd - wk.used;
      const contCells = cont.reduce((s, p) => s + p.W * p.H, 0);
      let spent = false;
      for (const p of cont) {
        if (wk.used >= phaseEnd) break;
        const share = (p.W * p.H / contCells) * pool * 3;
        const cap = Math.min(phaseEnd - wk.used, share);
        if (cap <= 0) break;
        spent = true;
        const res = solveOne(p, wk, cap, phase);
        const prev = results.get(p.id);
        if (res.status === 'solved') {
          results.set(p.id, res);
        } else if (res.status === 'budget' || res.status === 'deep') {
          results.set(p.id, res);
        } else if (prev) {
          // 'failed'/'error': record the status (so the next pass does
          // not retry the identical search) but keep the furthest grid.
          results.set(p.id, { ...res, grid: prev.grid });
        }
      }
      if (!spent) break;
      void pass;
    }
  }

  // Local-search bonus attempts for instances the exact search could not
  // solve, sharing the rest of the budget. A local-search grid is only
  // used when it reaches total cost 0 (verified again before writing).
  // H5: each instance first gets a 1x size-weighted share of the
  // remaining budget (recomputed per instance as earlier ones use less).
  const lsEnd = TOTAL_WORK;
  const lsPending = order.filter((p) => {
    if (p.parseFailed) return false;
    const r = results.get(p.id);
    return !r || r.status !== 'solved';
  });
  for (const p of lsPending) {
    if (wk.used >= lsEnd) break;
    const remaining = lsPending.filter((q) => {
      const r = results.get(q.id);
      return !r || r.status !== 'solved';
    });
    const remainingCells = remaining.reduce((s, q) => s + q.W * q.H, 0);
    const cap = Math.min(lsEnd - wk.used, (p.W * p.H / remainingCells) * (lsEnd - wk.used));
    if (cap <= 0) break;
    wk.limit = wk.used + cap;
    try {
      const ls = new LocalSearch(p.W, p.H, p.rows, p.cols, wk);
      if (ls.run(60)) {
        results.set(p.id, { status: 'solved', workUsed: wk.used, nodes: 0, grid: new Uint8Array(ls.grid) });
      }
    } catch (e) {
      console.error(`instance ${p.id}: local search failed (${e instanceof Error ? e.message : e})`);
    }
  }

  // Write every instance: solved grids as found, anything else as the
  // deterministic fallback (partial assignments kept, unknowns empty).
  // Every written grid is re-verified when it claims to be solved; a grid
  // that fails verification is replaced by the all-empty fallback.
  // M21: one instance's write failure never blocks the others.
  for (const p of puzzles) {
    try {
      const res = results.get(p.id);
      let text: string;
      if (p.parseFailed) {
        text = gridToText(new Uint8Array(p.W * p.H), p.W, p.H);
      } else if (res && res.status === 'solved') {
      const check = new NonogramSolver(p.W, p.H, p.rows, p.cols, { used: 0, limit: 0 });
      check.main.grid.set(res.grid);
      text = check.main.verify() ? gridToText(res.grid, p.W, p.H) : gridToText(new Uint8Array(p.W * p.H), p.W, p.H);
    } else if (res) {
      text = gridToText(res.grid, p.W, p.H);
    } else {
      text = gridToText(new Uint8Array(p.W * p.H), p.W, p.H);
    }
    mkdirSync(join(O, p.id), { recursive: true });
    writeFileSync(join(O, p.id, 'solution.txt'), text);
    } catch (e) {
      console.error(`instance ${p.id}: solution write failed (${e instanceof Error ? e.message : e})`);
    }
  }
}

const isMain = (() => {
  try {
    const argv1 = process.argv[1];
    if (!argv1) return false;
    return resolve(argv1) === fileURLToPath(import.meta.url);
  } catch {
    return false;
  }
})();
if (isMain) main();
