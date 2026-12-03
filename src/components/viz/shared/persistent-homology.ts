/**
 * Persistent-homology computational core for the persistent-homology topic.
 *
 * - `boundaryColumns` builds the filtered Z/2 boundary matrix (column j lists the
 *   row indices of the codimension-1 faces of simplex j).
 * - `reduceWithTrace` runs the standard left-to-right column reduction and records
 *   every scan / column-addition / settle event (drives MatrixReductionAnimator).
 * - `reduceColumns` is the same algorithm without the trace (fast path).
 * - `extendedPersistence` computes extended persistence of a lower-star function on
 *   a simplicial complex via the cone construction (drives ExtendedPersistenceDiagram).
 * - `torusMesh` triangulates a (possibly tilted, rippled) embedded torus.
 */

export interface FilteredSimplex {
  /** Vertex indices, any order (sorted internally). */
  verts: number[];
  /** Filtration time at which the simplex enters. */
  time: number;
  /** Display label, e.g. "v₀" or "ab". */
  label: string;
}

const key = (verts: number[]): string => [...verts].sort((a, b) => a - b).join(',');

/**
 * Filtered boundary matrix as sparse Z/2 columns (sorted ascending row indices).
 * Throws if a face of some simplex appears later in the order (not a filtration).
 */
export function boundaryColumns(simplices: { verts: number[] }[]): number[][] {
  const index = new Map<string, number>();
  simplices.forEach((s, i) => index.set(key(s.verts), i));
  return simplices.map((s, j) => {
    if (s.verts.length <= 1) return [];
    const rows: number[] = [];
    for (let drop = 0; drop < s.verts.length; drop++) {
      const face = s.verts.filter((_, k) => k !== drop);
      const r = index.get(key(face));
      if (r === undefined) throw new Error(`face {${face}} of simplex ${j} missing`);
      if (r >= j) throw new Error(`face {${face}} enters after simplex ${j}`);
      rows.push(r);
    }
    return rows.sort((a, b) => a - b);
  });
}

/** Symmetric difference of two sorted index lists — column addition over Z/2. */
export function addMod2(a: number[], b: number[]): number[] {
  const out: number[] = [];
  let p = 0;
  let q = 0;
  while (p < a.length || q < b.length) {
    if (q >= b.length || (p < a.length && a[p] < b[q])) out.push(a[p++]);
    else if (p >= a.length || b[q] < a[p]) out.push(b[q++]);
    else {
      p++;
      q++;
    }
  }
  return out;
}

const lowOf = (col: number[]): number => (col.length ? col[col.length - 1] : -1);

export interface ReductionResult {
  /** Reduced columns R. */
  columns: number[][];
  /** low(j) for each reduced column, −1 if zero. */
  low: Int32Array;
  /** (creator, destroyer) index pairs, destroyer = column with low(destroyer) = creator. */
  pairs: [number, number][];
  /** Creators never destroyed (essential classes). */
  essential: number[];
}

function finish(columns: number[][]): ReductionResult {
  const n = columns.length;
  const low = new Int32Array(n).fill(-1);
  const isPivotRow = new Uint8Array(n);
  const pairs: [number, number][] = [];
  for (let j = 0; j < n; j++) {
    const l = lowOf(columns[j]);
    low[j] = l;
    if (l >= 0) {
      pairs.push([l, j]);
      isPivotRow[l] = 1;
    }
  }
  const essential: number[] = [];
  for (let j = 0; j < n; j++) if (low[j] < 0 && !isPivotRow[j]) essential.push(j);
  return { columns, low, pairs, essential };
}

/**
 * Standard column reduction with the clearing optimization (a column whose index
 * is already a pivot row is necessarily zero in R, so it is zeroed without work).
 * Clearing is only valid when every column of dimension p+1 is processed before
 * the columns of dimension p, so columns are visited by decreasing dimension.
 */
export function reduceColumns(input: number[][], dims?: number[]): ReductionResult {
  const columns = input.map((c) => c.slice());
  const n = columns.length;
  const owner = new Int32Array(n).fill(-1); // pivot row -> owning column
  const order: number[] = Array.from({ length: n }, (_, j) => j);
  if (dims) order.sort((a, b) => dims[b] - dims[a] || a - b);
  const cleared = new Uint8Array(n);
  for (const j of order) {
    if (cleared[j]) {
      columns[j] = [];
      continue;
    }
    let col = columns[j];
    let l = lowOf(col);
    while (l >= 0 && owner[l] >= 0) {
      col = addMod2(col, columns[owner[l]]);
      l = lowOf(col);
    }
    columns[j] = col;
    if (l >= 0) {
      owner[l] = j;
      if (dims) cleared[l] = 1;
    }
  }
  return finish(columns);
}

export type ReductionEvent =
  /** Begin processing column `col`; its current low is `low` (−1 = zero column). */
  | { kind: 'scan'; col: number; low: number }
  /** Column `src` (which owns pivot row `pivot`) was added to `col`; new low is `low`. */
  | { kind: 'add'; col: number; src: number; pivot: number; low: number; changedRows: number[] }
  /** Column `col` is done: zero (creator) or owns pivot row `low` (destroyer). */
  | { kind: 'settle'; col: number; low: number };

export interface ReductionFrame {
  event: ReductionEvent;
  /** Snapshot of all columns after this event. */
  columns: number[][];
}

/** Left-to-right reduction that records a snapshot after every event. */
export function reduceWithTrace(input: number[][]): { frames: ReductionFrame[]; result: ReductionResult } {
  const columns = input.map((c) => c.slice());
  const owner = new Map<number, number>();
  const frames: ReductionFrame[] = [];
  const snap = () => columns.map((c) => c.slice());
  for (let j = 0; j < columns.length; j++) {
    frames.push({ event: { kind: 'scan', col: j, low: lowOf(columns[j]) }, columns: snap() });
    let l = lowOf(columns[j]);
    while (l >= 0 && owner.has(l)) {
      const src = owner.get(l)!;
      const before = new Set(columns[j]);
      columns[j] = addMod2(columns[j], columns[src]);
      const after = new Set(columns[j]);
      const changedRows = [...new Set([...before, ...after])].filter((r) => before.has(r) !== after.has(r))
        .sort((a, b) => a - b);
      const pivot = l;
      l = lowOf(columns[j]);
      frames.push({ event: { kind: 'add', col: j, src, pivot, low: l, changedRows }, columns: snap() });
    }
    if (l >= 0) owner.set(l, j);
    frames.push({ event: { kind: 'settle', col: j, low: l }, columns: snap() });
  }
  return { frames, result: finish(columns) };
}

export interface Bar {
  dim: number;
  birth: number;
  death: number; // Infinity for essential
  creator: number;
  destroyer: number; // −1 for essential
}

/** Barcode of a filtered complex (zero-length bars kept; callers may filter). */
export function barcode(simplices: FilteredSimplex[]): Bar[] {
  const cols = boundaryColumns(simplices);
  const { pairs, essential } = reduceColumns(cols);
  const bars: Bar[] = pairs.map(([c, d]) => ({
    dim: simplices[c].verts.length - 1,
    birth: simplices[c].time,
    death: simplices[d].time,
    creator: c,
    destroyer: d,
  }));
  for (const e of essential) {
    bars.push({ dim: simplices[e].verts.length - 1, birth: simplices[e].time, death: Infinity, creator: e, destroyer: -1 });
  }
  return bars;
}

// ---------------------------------------------------------------------------
// Extended persistence via the cone construction
// ---------------------------------------------------------------------------

export type ExtendedPairType = 'ordinary' | 'relative' | 'extended';

export interface ExtendedPair {
  type: ExtendedPairType;
  /** Homological dimension (relative pairs report the relative dimension). */
  dim: number;
  /** Function value at which the class is born. */
  birth: number;
  /** Function value at which the class dies. */
  death: number;
  /** Position on the two-phase sweep, s ∈ [0, 2]: [0,1] sublevel, [1,2] superlevel. */
  sBirth: number;
  sDeath: number;
}

export interface ExtendedResult {
  pairs: ExtendedPair[];
  fMin: number;
  fMax: number;
  /** Number of columns in the coned filtration (diagnostic). */
  size: number;
}

/**
 * Extended persistence of the lower-star filtration of f on complex K.
 *
 * Uses H_*(K, K^t) ≅ H̃_*(K ∪ ω·K^t): the coned filtration is
 *   ω, then K in increasing lower-star order, then ω*σ in decreasing upper-star order.
 * A pair's type is read off from where its creator and destroyer live:
 *   K/K → ordinary, K/cone → extended, cone/cone → relative (dimension shifted by one).
 * The class created by ω itself is the reduced-homology dummy and is discarded.
 *
 * @param simplices all simplices of K (closed under faces), each a vertex list
 * @param f vertex function values
 * @param minPersistence ordinary/relative pairs with |death − birth| below this are dropped
 */
export function extendedPersistence(
  simplices: number[][],
  f: ArrayLike<number>,
  minPersistence = 1e-9,
): ExtendedResult {
  let fMin = Infinity;
  let fMax = -Infinity;
  for (let i = 0; i < f.length; i++) {
    if (f[i] < fMin) fMin = f[i];
    if (f[i] > fMax) fMax = f[i];
  }
  const range = fMax - fMin || 1;

  const m = simplices.length;
  const dimK = simplices.map((s) => s.length - 1);
  const lower = simplices.map((s) => {
    let v = -Infinity;
    for (const x of s) if (f[x] > v) v = f[x];
    return v;
  });
  const upper = simplices.map((s) => {
    let v = Infinity;
    for (const x of s) if (f[x] < v) v = f[x];
    return v;
  });

  // Sublevel order: by value, then dimension (faces first), then index.
  const subOrder = Array.from({ length: m }, (_, i) => i).sort(
    (a, b) => lower[a] - lower[b] || dimK[a] - dimK[b] || a - b,
  );
  // Superlevel (cone) order: by decreasing value, then dimension, then index.
  const supOrder = Array.from({ length: m }, (_, i) => i).sort(
    (a, b) => upper[b] - upper[a] || dimK[a] - dimK[b] || a - b,
  );

  // Coned filtration: position 0 = ω, 1..m = K, m+1..2m = ω*σ.
  const posK = new Int32Array(m);
  subOrder.forEach((s, p) => (posK[s] = 1 + p));
  const posC = new Int32Array(m);
  supOrder.forEach((s, p) => (posC[s] = 1 + m + p));

  const faceIndex = new Map<string, number>();
  simplices.forEach((s, i) => faceIndex.set(key(s), i));
  const faces = (s: number[]): number[] =>
    s.length <= 1
      ? []
      : s.map((_, drop) => {
          const face = s.filter((__, k) => k !== drop);
          const idx = faceIndex.get(key(face));
          if (idx === undefined) throw new Error(`complex not closed: face {${face}} missing`);
          return idx;
        });

  const N = 1 + 2 * m;
  const cols: number[][] = new Array(N);
  const dims: number[] = new Array(N);
  const value: number[] = new Array(N);
  const sPos: number[] = new Array(N);
  cols[0] = [];
  dims[0] = 0;
  value[0] = -Infinity;
  sPos[0] = -1;
  for (let i = 0; i < m; i++) {
    const s = simplices[i];
    // ∂σ in K
    cols[posK[i]] = faces(s).map((fi) => posK[fi]).sort((a, b) => a - b);
    dims[posK[i]] = dimK[i];
    value[posK[i]] = lower[i];
    sPos[posK[i]] = (lower[i] - fMin) / range;
    // ∂(ω*σ) = σ + ω*∂σ  (over Z/2; for a vertex v, ∂(ωv) = v + ω)
    const coneFaces = s.length === 1 ? [0] : faces(s).map((fi) => posC[fi]);
    cols[posC[i]] = [posK[i], ...coneFaces].sort((a, b) => a - b);
    dims[posC[i]] = dimK[i] + 1;
    value[posC[i]] = upper[i];
    sPos[posC[i]] = 1 + (fMax - upper[i]) / range;
  }

  const { pairs } = reduceColumns(cols, dims);
  const out: ExtendedPair[] = [];
  for (const [c, d] of pairs) {
    if (c === 0) continue; // ω's dummy component
    const cInCone = c > m;
    const dInCone = d > m;
    const type: ExtendedPairType = !cInCone && !dInCone ? 'ordinary' : !cInCone ? 'extended' : 'relative';
    const birth = value[c];
    const death = value[d];
    if (type !== 'extended' && Math.abs(death - birth) < minPersistence) continue;
    out.push({ type, dim: dims[c], birth, death, sBirth: sPos[c], sDeath: sPos[d] });
  }
  return { pairs: out, fMin, fMax, size: N };
}

// ---------------------------------------------------------------------------
// Torus mesh
// ---------------------------------------------------------------------------

export interface TorusMesh {
  /** Rotated 3-D positions: x (left-right), y (depth), z (height). */
  pos: Float64Array; // length 3 * nVerts
  /** Height function on vertices (= z). */
  f: Float64Array;
  triangles: [number, number, number][];
  /** All simplices (vertices, edges, triangles), closed under faces. */
  simplices: number[][];
  nU: number;
  nV: number;
}

/**
 * Triangulated torus with tube radius r around a core circle of radius R, standing
 * upright (symmetry axis horizontal) and tilted by `tilt` radians about the x-axis.
 * `ripple` modulates the tube radius, adding small bumps (and small persistence pairs).
 * Grid sizes should satisfy nU % 4 === 0 and nV % 2 === 0 so the four critical points
 * of the upright torus land on grid vertices.
 */
export function torusMesh(opts: { nU?: number; nV?: number; R?: number; r?: number; tilt?: number; ripple?: number } = {}): TorusMesh {
  const { nU = 24, nV = 12, R = 2, r = 1, tilt = 0, ripple = 0 } = opts;
  const nVerts = nU * nV;
  const pos = new Float64Array(3 * nVerts);
  const f = new Float64Array(nVerts);
  const ct = Math.cos(tilt);
  const st = Math.sin(tilt);
  const id = (i: number, j: number) => ((i + nU) % nU) * nV + ((j + nV) % nV);
  for (let i = 0; i < nU; i++) {
    const u = (2 * Math.PI * i) / nU;
    for (let j = 0; j < nV; j++) {
      const v = (2 * Math.PI * j) / nV;
      const rr = r * (1 + ripple * Math.sin(3 * u + 0.4) * Math.cos(2 * v + 0.9));
      // Upright: symmetry axis along y; z is height.
      const x = (R + rr * Math.cos(v)) * Math.cos(u);
      const y = rr * Math.sin(v);
      const z = (R + rr * Math.cos(v)) * Math.sin(u);
      // Tilt about the x-axis.
      const k = id(i, j);
      pos[3 * k] = x;
      pos[3 * k + 1] = y * ct - z * st;
      pos[3 * k + 2] = y * st + z * ct;
      f[k] = pos[3 * k + 2];
    }
  }
  const triangles: [number, number, number][] = [];
  const edges = new Set<string>();
  const simplices: number[][] = [];
  for (let k = 0; k < nVerts; k++) simplices.push([k]);
  const addEdge = (a: number, b: number) => {
    const e = a < b ? `${a},${b}` : `${b},${a}`;
    if (!edges.has(e)) {
      edges.add(e);
      simplices.push(a < b ? [a, b] : [b, a]);
    }
  };
  for (let i = 0; i < nU; i++) {
    for (let j = 0; j < nV; j++) {
      const a = id(i, j);
      const b = id(i + 1, j);
      const c = id(i + 1, j + 1);
      const d = id(i, j + 1);
      addEdge(a, b);
      addEdge(a, d);
      addEdge(a, c);
      triangles.push([a, b, c], [a, c, d]);
    }
  }
  for (const t of triangles) simplices.push([...t].sort((x, y) => x - y));
  return { pos, f, triangles, simplices, nU, nV };
}

// ---------------------------------------------------------------------------
// Simplicial-complexes helpers: Betti numbers, Vietoris–Rips, closed surfaces
// ---------------------------------------------------------------------------

/** Close a list of simplices under taking faces; returns sorted vertex lists ordered by (dim, lexicographic). */
export function faceClosure(simplices: number[][]): number[][] {
  const seen = new Map<string, number[]>();
  const visit = (s: number[]) => {
    const sorted = [...s].sort((a, b) => a - b);
    const k = sorted.join(',');
    if (seen.has(k)) return;
    seen.set(k, sorted);
    if (sorted.length > 1) for (let d = 0; d < sorted.length; d++) visit(sorted.filter((_, i) => i !== d));
  };
  simplices.forEach(visit);
  return [...seen.values()].sort((a, b) => a.length - b.length || a.join(',').localeCompare(b.join(','), 'en', { numeric: true }));
}

/** f-vector (f_0, f_1, …) of a complex given as a face-closed list of simplices. */
export function fVector(simplices: number[][]): number[] {
  const f: number[] = [];
  for (const s of simplices) f[s.length - 1] = (f[s.length - 1] ?? 0) + 1;
  for (let k = 0; k < f.length; k++) f[k] = f[k] ?? 0;
  return f;
}

/** Z/2 Betti numbers β_0..β_top of a face-closed complex (via boundary-matrix reduction). */
export function bettiNumbers(simplices: number[][]): number[] {
  const ordered = [...simplices].sort((a, b) => a.length - b.length);
  const top = ordered.length ? ordered[ordered.length - 1].length - 1 : 0;
  const cols = boundaryColumns(ordered.map((verts) => ({ verts })));
  const { essential } = reduceColumns(
    cols,
    ordered.map((s) => s.length - 1),
  );
  const betti = new Array(top + 1).fill(0);
  for (const e of essential) betti[ordered[e].length - 1]++;
  return betti;
}

/** Euler characteristic Σ(−1)^k f_k. */
export const eulerChar = (f: number[]): number => f.reduce((acc, x, k) => acc + (k % 2 === 0 ? x : -x), 0);

/**
 * Vietoris–Rips 2-skeleton in the diameter convention (an edge enters at ε = d(p, q),
 * a triangle at the largest of its three edge lengths), ordered as a filtration.
 */
export function vietorisRips2(points: { x: number; y: number }[], maxEps = Infinity): FilteredSimplex[] {
  const n = points.length;
  const d = (i: number, j: number) => Math.hypot(points[i].x - points[j].x, points[i].y - points[j].y);
  const out: FilteredSimplex[] = [];
  for (let i = 0; i < n; i++) out.push({ verts: [i], time: 0, label: `p${i}` });
  for (let i = 0; i < n; i++)
    for (let j = i + 1; j < n; j++) {
      const t = d(i, j);
      if (t <= maxEps) out.push({ verts: [i, j], time: t, label: `p${i}p${j}` });
    }
  for (let i = 0; i < n; i++)
    for (let j = i + 1; j < n; j++)
      for (let k = j + 1; k < n; k++) {
        const t = Math.max(d(i, j), d(i, k), d(j, k));
        if (t <= maxEps) out.push({ verts: [i, j, k], time: t, label: `p${i}p${j}p${k}` });
      }
  return out.sort((a, b) => a.time - b.time || a.verts.length - b.verts.length);
}

/** Number of bars of dimension `dim` alive at ε (birth ≤ ε < death). */
export const bettiAt = (bars: Bar[], dim: number, eps: number): number =>
  bars.reduce((acc, b) => acc + (b.dim === dim && b.birth <= eps && eps < b.death ? 1 : 0), 0);

/** Triangles of the three closed surfaces in the simplicial-complexes topic, Example 4. */
export const CLOSED_SURFACES: { id: string; name: string; triangles: number[][] }[] = [
  {
    id: 'sphere',
    name: 'Sphere S² (tetrahedron boundary)',
    triangles: [
      [0, 1, 2],
      [0, 1, 3],
      [0, 2, 3],
      [1, 2, 3],
    ],
  },
  {
    id: 'torus',
    name: 'Torus T² (3×3 grid)',
    triangles: torusMesh({ nU: 3, nV: 3 }).triangles,
  },
  {
    id: 'rp2',
    name: 'Projective plane ℝP² (hemi-icosahedron)',
    triangles: [
      [0, 1, 2],
      [0, 2, 3],
      [0, 3, 4],
      [0, 4, 5],
      [0, 5, 1],
      [1, 2, 4],
      [2, 3, 5],
      [3, 4, 1],
      [4, 5, 2],
      [5, 1, 3],
    ],
  },
];

// ---------------------------------------------------------------------------
// Persistence scale-space kernel (Reininghaus, Huber, Bauer & Kwitt 2015)
// ---------------------------------------------------------------------------

/** A finite point (birth, death) of a persistence diagram. */
export interface DiagramPoint {
  birth: number;
  death: number;
}

/** Finite bars of one homological dimension, as diagram points. */
export const diagramOf = (bars: Bar[], dim: number): DiagramPoint[] =>
  bars.filter((b) => b.dim === dim && Number.isFinite(b.death) && b.death > b.birth).map((b) => ({ birth: b.birth, death: b.death }));

/**
 * k_σ(D, E) = 1/(8πσ) Σ_{p∈D} Σ_{q∈E} [exp(−‖p − q‖²/8σ) − exp(−‖p − q̄‖²/8σ)], q̄ = (d_q, b_q).
 * It equals the L²(Ω) inner product of the feature maps below over Ω = {death > birth}, so it is
 * positive semidefinite and nonnegative, and a point on the diagonal (q = q̄) contributes exactly zero.
 */
export function scaleSpaceKernel(D: DiagramPoint[], E: DiagramPoint[], sigma: number): number {
  const s8 = 8 * sigma;
  let acc = 0;
  for (const p of D)
    for (const q of E) {
      const db = p.birth - q.birth;
      const dd = p.death - q.death;
      const rb = p.birth - q.death; // p − q̄
      const rd = p.death - q.birth;
      acc += Math.exp(-(db * db + dd * dd) / s8) - Math.exp(-(rb * rb + rd * rd) / s8);
    }
  return acc / (Math.PI * s8);
}

/**
 * Feature map Φ_σ(D) evaluated at x = (b, d): the heat equation on the half-plane above the diagonal,
 * started from a unit Dirac mass at every diagram point and run for time σ with zero (Dirichlet)
 * boundary values on the diagonal — a sum of Gaussians minus their mirror images:
 * Φ_σ(D)(x) = 1/(4πσ) Σ_{p∈D} [exp(−‖x − p‖²/4σ) − exp(−‖x − p̄‖²/4σ)].
 */
export function scaleSpaceFeature(D: DiagramPoint[], sigma: number, b: number, d: number): number {
  const s4 = 4 * sigma;
  let acc = 0;
  for (const p of D) {
    const db = b - p.birth;
    const dd = d - p.death;
    const rb = b - p.death;
    const rd = d - p.birth;
    acc += Math.exp(-(db * db + dd * dd) / s4) - Math.exp(-(rb * rb + rd * rd) / s4);
  }
  return acc / (Math.PI * s4);
}

/** Gram matrix K[i][j] = k_σ(D_i, D_j), filled on the lower triangle and mirrored. */
export function scaleSpaceGram(diagrams: DiagramPoint[][], sigma: number): number[][] {
  const n = diagrams.length;
  const K = Array.from({ length: n }, () => new Array<number>(n).fill(0));
  for (let i = 0; i < n; i++)
    for (let j = 0; j <= i; j++) {
      const v = scaleSpaceKernel(diagrams[i], diagrams[j], sigma);
      K[i][j] = v;
      K[j][i] = v;
    }
  return K;
}

export interface SvmModel {
  alpha: number[];
  bias: number;
  /** Decision values f_i = Σ_j α_j y_j K_ij + b on the training set. */
  f: number[];
}

/**
 * Soft-margin SVM dual on a precomputed kernel, solved by SMO (Platt 1998) with the
 * max-|E_i − E_j| second-choice heuristic, so the result is deterministic.
 * Labels are ±1. Decision function: f(x) = Σ_i α_i y_i k(x_i, x) + b.
 */
export function svmPrecomputed(K: number[][], y: number[], C = 10, tol = 1e-6, maxSweeps = 500): SvmModel {
  const n = y.length;
  const alpha = new Array<number>(n).fill(0);
  let bias = 0;
  const f = new Array<number>(n).fill(0); // decision values; all-zero α gives f = b = 0
  const update = (i: number, j: number): boolean => {
    if (i === j) return false;
    const Ei = f[i] - y[i];
    const Ej = f[j] - y[j];
    const ai = alpha[i];
    const aj = alpha[j];
    const [L, H] = y[i] !== y[j] ? [Math.max(0, aj - ai), Math.min(C, C + aj - ai)] : [Math.max(0, ai + aj - C), Math.min(C, ai + aj)];
    if (H - L < 1e-12) return false;
    const eta = 2 * K[i][j] - K[i][i] - K[j][j];
    if (eta >= -1e-12) return false;
    let ajNew = aj - (y[j] * (Ei - Ej)) / eta;
    ajNew = Math.min(H, Math.max(L, ajNew));
    if (Math.abs(ajNew - aj) < 1e-10 * (ajNew + aj + 1e-10)) return false;
    const aiNew = ai + y[i] * y[j] * (aj - ajNew);
    const dai = aiNew - ai;
    const daj = ajNew - aj;
    const b1 = bias - Ei - y[i] * dai * K[i][i] - y[j] * daj * K[i][j];
    const b2 = bias - Ej - y[i] * dai * K[i][j] - y[j] * daj * K[j][j];
    const bNew = aiNew > 0 && aiNew < C ? b1 : ajNew > 0 && ajNew < C ? b2 : (b1 + b2) / 2;
    for (let k = 0; k < n; k++) f[k] += y[i] * dai * K[i][k] + y[j] * daj * K[j][k] + (bNew - bias);
    alpha[i] = aiNew;
    alpha[j] = ajNew;
    bias = bNew;
    return true;
  };
  for (let sweep = 0; sweep < maxSweeps; sweep++) {
    let changed = 0;
    for (let i = 0; i < n; i++) {
      const r = y[i] * (f[i] - y[i]); // y_i E_i
      if (!((r < -tol && alpha[i] < C) || (r > tol && alpha[i] > 0))) continue;
      const Ei = f[i] - y[i];
      const order = Array.from({ length: n }, (_, j) => j).sort((a, b) => Math.abs(Ei - f[b] + y[b]) - Math.abs(Ei - f[a] + y[a]));
      for (const j of order) if (update(i, j)) {
        changed++;
        break;
      }
    }
    if (changed === 0) break;
  }
  return { alpha, bias, f };
}

/**
 * Because k_σ is a double sum over diagram points, the SVM decision function on a new diagram D is
 * a sum over its points of one "witness" function on the plane:
 *   f(D) = Σ_{x∈D} w(x) + b,   w(x) = Σ_i α_i y_i k_σ(D_i, {x}).
 */
export function svmWitness(train: DiagramPoint[][], y: number[], model: SvmModel, sigma: number, b: number, d: number): number {
  const x = [{ birth: b, death: d }];
  let acc = 0;
  for (let i = 0; i < train.length; i++) if (model.alpha[i] > 0) acc += model.alpha[i] * y[i] * scaleSpaceKernel(train[i], x, sigma);
  return acc;
}

/** Decision value of the trained SVM on an arbitrary diagram. */
export function svmDecision(train: DiagramPoint[][], y: number[], model: SvmModel, sigma: number, D: DiagramPoint[]): number {
  let acc = model.bias;
  for (let i = 0; i < train.length; i++) if (model.alpha[i] > 0) acc += model.alpha[i] * y[i] * scaleSpaceKernel(train[i], D, sigma);
  return acc;
}

/** Seeded uniform PRNG (mulberry32) and a Box–Muller normal on top of it. */
export function mulberry32(seed: number): () => number {
  let a = seed | 0;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const normal = (rng: () => number) => Math.sqrt(-2 * Math.log(1 - rng())) * Math.cos(2 * Math.PI * rng());

export type CloudKind = 'circle' | 'blob' | 'two-circles';

/**
 * Small point clouds for the kernel-classification demo (statistical-tda §3 pipeline, scaled down):
 * a noisy unit circle, an isotropic Gaussian blob, and two circles of radius 0.6 side by side.
 * Circle angles are stratified (one uniform draw per arc of length 2π/m) so a sparse sample still
 * goes all the way round; Gaussian noise of standard deviation `noise` then blurs the loop.
 */
export function sampleCloud(kind: CloudKind, n: number, noise: number, rng: () => number): { x: number; y: number }[] {
  return Array.from({ length: n }, (_, i) => {
    if (kind === 'blob') return { x: 0.75 * normal(rng), y: 0.75 * normal(rng) };
    const two = kind === 'two-circles';
    const m = two ? Math.ceil(n / 2) : n;
    const k = two ? Math.floor(i / 2) : i;
    const t = (2 * Math.PI * (k + rng())) / m;
    const [cx, r] = two ? [i % 2 === 0 ? -0.75 : 0.75, 0.6] : [0, 1];
    return { x: cx + r * Math.cos(t) + noise * normal(rng), y: r * Math.sin(t) + noise * normal(rng) };
  });
}
