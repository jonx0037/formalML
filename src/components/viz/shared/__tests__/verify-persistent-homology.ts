/**
 * Numerical regression suite for src/components/viz/shared/persistent-homology.ts.
 *
 * Reference values:
 *  - Example 4 barcodes are the ones derived by hand in persistent-homology.mdx §"The Matrix Reduction Algorithm".
 *  - The upright torus with R = 2, r = 1 has critical heights a,b,c,d = −3,−1,1,3 and the known extended
 *    persistence diagram Ext0 {(a,d)}, Ext1 {(b,c),(c,b)}, Ext2 {(d,a)}, with no ordinary or relative pairs
 *    (Edelsbrunner & Harer, Computational Topology, §VII.3; Cohen-Steiner, Edelsbrunner & Harer 2009).
 *  - At tilt 60° = 90° − asin(r/R) the horizontal plane through the center is bitangent (Villarceau), so both
 *    saddles sit at height 0.
 *
 * Run: pnpm verify:persistent-homology
 */
import {
  CLOSED_SURFACES,
  barcode,
  bettiAt,
  bettiNumbers,
  boundaryColumns,
  eulerChar,
  faceClosure,
  fVector,
  vietorisRips2,
  extendedPersistence,
  reduceColumns,
  reduceWithTrace,
  torusMesh,
  type Bar,
  type ExtendedPair,
  type FilteredSimplex,
} from '../persistent-homology';

let fail = 0;
let pass = 0;
function ok(cond: boolean, msg: string) {
  if (cond) pass++;
  else {
    fail++;
    console.error(`  FAIL: ${msg}`);
  }
}
const near = (a: number, b: number, tol: number) => Math.abs(a - b) <= tol;
const barStr = (bars: Bar[]) =>
  bars
    .map((b) => `H${b.dim}[${b.birth},${b.death === Infinity ? '∞' : b.death})`)
    .sort()
    .join(' ');

const ex4: FilteredSimplex[] = [
  { verts: [0], time: 0, label: 'v0' },
  { verts: [1], time: 0, label: 'v1' },
  { verts: [2], time: 0, label: 'v2' },
  { verts: [0, 1], time: 1, label: 'v0v1' },
  { verts: [0, 2], time: 2, label: 'v0v2' },
  { verts: [1, 2], time: 3, label: 'v1v2' },
];

console.log('Example 4 (1-skeleton)');
ok(barStr(barcode(ex4)) === 'H0[0,1) H0[0,2) H0[0,∞) H1[3,∞)', `barcode ${barStr(barcode(ex4))}`);
{
  // Edge block of the boundary matrix matches the MDX's D, and column 3 reduces to zero via two additions.
  const cols = boundaryColumns(ex4);
  ok(JSON.stringify(cols.slice(3)) === '[[0,1],[0,2],[1,2]]', 'edge columns of D');
  const { frames, result } = reduceWithTrace(cols);
  const adds = frames.filter((f) => f.event.kind === 'add').map((f) => f.event);
  ok(adds.length === 2, `two column additions (got ${adds.length})`);
  ok(adds[0].kind === 'add' && adds[0].col === 5 && adds[0].src === 4, 'first: add column [v0v2] to [v1v2]');
  ok(adds[1].kind === 'add' && adds[1].col === 5 && adds[1].src === 3, 'second: add column [v0v1] to [v1v2]');
  ok(result.columns[5].length === 0, 'column [v1v2] reduces to zero');
}

console.log('Example 4 + triangle (full VR)');
{
  const bars = barcode([...ex4, { verts: [0, 1, 2], time: 3, label: 't' }]);
  ok(barStr(bars) === 'H0[0,1) H0[0,2) H0[0,∞) H1[3,3)', `barcode ${barStr(bars)}`);
}

console.log('Filled square');
{
  const sq: FilteredSimplex[] = [
    { verts: [0], time: 0, label: 'a' },
    { verts: [1], time: 0, label: 'b' },
    { verts: [2], time: 0, label: 'c' },
    { verts: [3], time: 0, label: 'd' },
    { verts: [0, 1], time: 1, label: 'ab' },
    { verts: [1, 2], time: 2, label: 'bc' },
    { verts: [2, 3], time: 3, label: 'cd' },
    { verts: [0, 3], time: 4, label: 'da' },
    { verts: [0, 2], time: 5, label: 'ac' },
    { verts: [0, 1, 2], time: 6, label: 'abc' },
    { verts: [0, 2, 3], time: 7, label: 'acd' },
  ];
  const bars = barcode(sq);
  ok(barStr(bars) === 'H0[0,1) H0[0,2) H0[0,3) H0[0,∞) H1[4,7) H1[5,6)', `barcode ${barStr(bars)}`);
  // acd's column needs abc added (nonzero result whose low moves from ac to da).
  const { frames } = reduceWithTrace(boundaryColumns(sq));
  const triAdd = frames.find((f) => f.event.kind === 'add' && f.event.col === 10);
  ok(!!triAdd && triAdd.event.kind === 'add' && triAdd.event.src === 9 && triAdd.event.low === 7, 'acd += abc, new low = da');
}

console.log('Clearing reduction agrees with plain reduction');
{
  const m = torusMesh({ tilt: 0.4, ripple: 0.3 });
  const idx = new Map(m.simplices.map((s, i) => [s.join(','), i]));
  // Lower-star filtration order on K itself.
  const val = m.simplices.map((s) => Math.max(...s.map((v) => m.f[v])));
  const order = m.simplices.map((_, i) => i).sort((a, b) => val[a] - val[b] || m.simplices[a].length - m.simplices[b].length || a - b);
  const filtered = order.map((i) => ({ verts: m.simplices[i] }));
  const cols = boundaryColumns(filtered);
  const plain = reduceColumns(cols);
  const cleared = reduceColumns(cols, filtered.map((s) => s.verts.length - 1));
  const sig = (r: typeof plain) => r.pairs.map((p) => p.join('-')).sort().join(';') + '|' + r.essential.join(',');
  ok(sig(plain) === sig(cleared), 'identical pairs with and without clearing');
  ok(idx.size === m.simplices.length, 'mesh simplices are distinct');
  // Torus Betti numbers from the essential classes of the sublevel filtration: 1, 2, 1.
  const ess = [0, 0, 0];
  for (const e of plain.essential) ess[filtered[e].verts.length - 1]++;
  ok(ess.join(',') === '1,2,1', `torus Betti numbers ${ess.join(',')}`);
}

const find = (ps: ExtendedPair[], type: string, dim: number) => ps.filter((p) => p.type === type && p.dim === dim);

console.log('Upright torus: Ext0 (a,d), Ext1 (b,c),(c,b), Ext2 (d,a)');
{
  const m = torusMesh({ tilt: 0 });
  const { pairs, fMin, fMax } = extendedPersistence(m.simplices, m.f);
  ok(near(fMin, -3, 1e-9) && near(fMax, 3, 1e-9), `range [${fMin}, ${fMax}]`);
  ok(pairs.length === 4, `exactly four pairs (got ${pairs.length})`);
  ok(pairs.every((p) => p.type === 'extended'), 'all pairs extended (no ordinary/relative)');
  const e0 = find(pairs, 'extended', 0);
  const e1 = find(pairs, 'extended', 1).sort((p, q) => p.birth - q.birth);
  const e2 = find(pairs, 'extended', 2);
  ok(e0.length === 1 && near(e0[0].birth, -3, 1e-9) && near(e0[0].death, 3, 1e-9), 'Ext0 = (−3, 3)');
  ok(e1.length === 2 && near(e1[0].birth, -1, 1e-9) && near(e1[0].death, 1, 1e-9), 'Ext1 ∋ (−1, 1)');
  ok(e1.length === 2 && near(e1[1].birth, 1, 1e-9) && near(e1[1].death, -1, 1e-9), 'Ext1 ∋ (1, −1)');
  ok(e2.length === 1 && near(e2[0].birth, 3, 1e-9) && near(e2[0].death, -3, 1e-9), 'Ext2 = (3, −3)');
  // Sweep positions: sublevel births in [0,1], superlevel deaths in [1,2].
  ok(pairs.every((p) => p.sBirth >= 0 && p.sBirth <= 1 && p.sDeath >= 1 && p.sDeath <= 2), 'sweep positions');
}

console.log('Villarceau tilt (60°): saddles meet at height 0');
{
  const m = torusMesh({ tilt: Math.PI / 3 });
  const { pairs } = extendedPersistence(m.simplices, m.f);
  const e1 = find(pairs, 'extended', 1);
  ok(e1.length === 2 && e1.every((p) => near(p.birth, 0, 1e-9) && near(p.death, 0, 1e-9)), 'Ext1 points at (0, 0)');
  const e0 = find(pairs, 'extended', 0);
  ok(e0.length === 1 && near(e0[0].birth, -2, 1e-9), `Ext0 birth −2 (got ${e0[0]?.birth})`);
}

console.log('Ripple: ordinary/relative pairs appear, mirrored by EP symmetry');
{
  const m = torusMesh({ tilt: (45 * Math.PI) / 180, ripple: 0.3 });
  const { pairs } = extendedPersistence(m.simplices, m.f);
  const o0 = find(pairs, 'ordinary', 0);
  const r2 = find(pairs, 'relative', 2);
  const o1 = find(pairs, 'ordinary', 1);
  const r1 = find(pairs, 'relative', 1);
  ok(o0.length >= 1 && o1.length >= 1, `ordinary pairs present (o0=${o0.length}, o1=${o1.length})`);
  ok(o0.length === r2.length && o1.length === r1.length, 'Ord_p and Rel_{2−p} counts match');
  ok(o0.every((p) => p.death > p.birth) && o1.every((p) => p.death > p.birth), 'ordinary pairs above the diagonal');
  ok(r1.every((p) => p.death < p.birth) && r2.every((p) => p.death < p.birth), 'relative pairs below the diagonal');
  // EP symmetry on a closed surface: each Ord_p point (b, d) has a Rel_{2−p} partner reflected across the diagonal, (d, b).
  const mirrored = (o: ExtendedPair, rs: ExtendedPair[]) => rs.some((r) => near(r.birth, o.death, 1e-9) && near(r.death, o.birth, 1e-9));
  ok(o1.every((o) => mirrored(o, r1)) && o0.every((o) => mirrored(o, r2)), 'Ord_p (b,d) ↔ Rel_{2−p} (d,b)');
  // The four extended points survive the ripple.
  ok(find(pairs, 'extended', 0).length === 1 && find(pairs, 'extended', 1).length === 2 && find(pairs, 'extended', 2).length === 1, 'extended points survive');
}

console.log('Closed surfaces (simplicial-complexes Example 4), Z/2 coefficients');
{
  const expected: Record<string, { f: number[]; chi: number; betti: number[] }> = {
    sphere: { f: [4, 6, 4], chi: 2, betti: [1, 0, 1] },
    torus: { f: [9, 27, 18], chi: 0, betti: [1, 2, 1] },
    // Over Z/2 the projective plane has β1 = β2 = 1 (over Q both vanish); χ = 1 either way.
    rp2: { f: [6, 15, 10], chi: 1, betti: [1, 1, 1] },
  };
  for (const s of CLOSED_SURFACES) {
    const K = faceClosure(s.triangles);
    const f = fVector(K);
    const b = bettiNumbers(K);
    const e = expected[s.id];
    ok(f.join(',') === e.f.join(','), `${s.id} f-vector ${f}`);
    ok(eulerChar(f) === e.chi, `${s.id} χ = ${eulerChar(f)}`);
    ok(b.join(',') === e.betti.join(','), `${s.id} Betti ${b}`);
    ok(eulerChar(b) === eulerChar(f), `${s.id} Euler–Poincaré`);
    // Puncturing (removing one triangle) kills β2 and lowers χ by one.
    const P = faceClosure(s.triangles.slice(1));
    ok(bettiNumbers(P)[2] === 0 && eulerChar(fVector(P)) === e.chi - 1, `${s.id} punctured`);
  }
}

console.log('Vietoris–Rips on 12 points of the unit circle');
{
  const circ = Array.from({ length: 12 }, (_, i) => ({ x: Math.cos((2 * Math.PI * i) / 12), y: Math.sin((2 * Math.PI * i) / 12) }));
  const bars = barcode(vietorisRips2(circ)).filter((b) => b.death > b.birth);
  const h1 = bars.filter((b) => b.dim === 1);
  ok(h1.length === 1, `one H1 bar (got ${h1.length})`);
  // Born when adjacent points connect (side 2 sin 15°), dies when the inscribed equilateral triangles enter (√3).
  ok(near(h1[0].birth, 2 * Math.sin(Math.PI / 12), 1e-12) && near(h1[0].death, Math.sqrt(3), 1e-12), `H1 bar [${h1[0].birth}, ${h1[0].death})`);
  ok(bettiAt(bars, 0, 0.3) === 12 && bettiAt(bars, 1, 0.3) === 0, 'ε = 0.3: β = (12, 0)');
  ok(bettiAt(bars, 0, 1.0) === 1 && bettiAt(bars, 1, 1.0) === 1, 'ε = 1.0: β = (1, 1)');
  ok(bettiAt(bars, 0, 2.0) === 1 && bettiAt(bars, 1, 2.0) === 0, 'ε = 2.0: β = (1, 0)');
}

console.log(`\n${pass} passed, ${fail} failed`);
process.exit(fail === 0 ? 0 : 1);
