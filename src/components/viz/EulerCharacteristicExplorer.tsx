import { useMemo, useState } from 'react';
import { useD3 } from './shared/useD3';
import { useResizeObserver } from './shared/useResizeObserver';
import { dimensionColors, dimensionTextColors } from './shared/colorScales';
import { CLOSED_SURFACES, bettiNumbers, eulerChar, faceClosure, fVector } from './shared/persistent-homology';

/**
 * EulerCharacteristicExplorer — a click-to-edit planar simplicial complex. Every edit
 * recomputes the f-vector (simplex counts) and the Z/2 Betti numbers (by boundary-matrix
 * reduction), so the two sides of the Euler–Poincaré formula χ = Σ(−1)^k f_k = Σ(−1)^k β_k
 * can be compared after each click. A strip below runs the same computation on the three
 * closed surfaces of Example 4, with an option to puncture each one.
 */

type Mode = 'vertex' | 'edge' | 'fill' | 'erase';
interface V {
  id: number;
  x: number; // normalized [0, 1]
  y: number;
}
interface Complex {
  verts: V[];
  edges: [number, number][];
  tris: [number, number, number][];
}

const ring = (n: number, cx: number, cy: number, r: number, phase = 0) =>
  Array.from({ length: n }, (_, i) => ({ x: cx + r * Math.cos(phase + (2 * Math.PI * i) / n), y: cy + r * Math.sin(phase + (2 * Math.PI * i) / n) }));

function makeComplex(pts: { x: number; y: number }[], edges: [number, number][], tris: [number, number, number][]): Complex {
  return {
    verts: pts.map((p, i) => ({ id: i, ...p })),
    edges: edges.map(([a, b]) => (a < b ? [a, b] : [b, a])),
    tris: tris.map((t) => [...t].sort((a, b) => a - b) as [number, number, number]),
  };
}

const tri = [
  { x: 0.5, y: 0.2 },
  { x: 0.26, y: 0.74 },
  { x: 0.74, y: 0.74 },
];
const annulus = (() => {
  const outer = ring(6, 0.5, 0.5, 0.36, -Math.PI / 2);
  const inner = ring(6, 0.5, 0.5, 0.15, -Math.PI / 2 + Math.PI / 6);
  const edges: [number, number][] = [];
  const tris: [number, number, number][] = [];
  for (let i = 0; i < 6; i++) {
    const o = i;
    const o2 = (i + 1) % 6;
    const n = 6 + i;
    const n2 = 6 + ((i + 1) % 6);
    edges.push([o, o2], [n, n2], [o2, n], [o, n], [n, o2]);
    tris.push([o, o2, n], [n, n2, o2]);
  }
  // Dedupe edges.
  const seen = new Set<string>();
  const uniq = edges.filter(([a, b]) => {
    const k = a < b ? `${a},${b}` : `${b},${a}`;
    if (seen.has(k)) return false;
    seen.add(k);
    return true;
  });
  return makeComplex([...outer, ...inner], uniq, tris);
})();

const PRESETS: { id: string; label: string; build: () => Complex }[] = [
  { id: 'wire', label: 'Wireframe triangle', build: () => makeComplex(tri, [[0, 1], [0, 2], [1, 2]], []) },
  { id: 'filled', label: 'Filled triangle', build: () => makeComplex(tri, [[0, 1], [0, 2], [1, 2]], [[0, 1, 2]]) },
  { id: 'annulus', label: 'Annulus', build: () => annulus },
  {
    id: 'two',
    label: 'Two loops + a dot',
    build: () =>
      makeComplex(
        [
          { x: 0.12, y: 0.3 },
          { x: 0.4, y: 0.3 },
          { x: 0.4, y: 0.7 },
          { x: 0.12, y: 0.7 },
          { x: 0.66, y: 0.28 },
          { x: 0.86, y: 0.5 },
          { x: 0.66, y: 0.72 },
          { x: 0.9, y: 0.86 },
        ],
        [[0, 1], [1, 2], [2, 3], [3, 0], [1, 4], [4, 5], [5, 6], [6, 2]],
        [],
      ),
  },
  { id: 'empty', label: 'Clear', build: () => makeComplex([], [], []) },
];

const MODES: { id: Mode; label: string; hint: string }[] = [
  { id: 'vertex', label: 'Vertex', hint: 'Click empty space to add a vertex.' },
  { id: 'edge', label: 'Edge', hint: 'Click two vertices to toggle the edge between them.' },
  { id: 'fill', label: 'Fill', hint: 'Click inside a dashed triangle (three edges present) to fill or unfill it.' },
  { id: 'erase', label: 'Erase', hint: 'Click a simplex to remove it, along with every simplex that has it as a face.' },
];

const btn: React.CSSProperties = {
  padding: '0.25rem 0.65rem',
  border: '1px solid var(--color-border)',
  borderRadius: 4,
  background: 'transparent',
  color: 'var(--color-text)',
  cursor: 'pointer',
  fontSize: '0.8rem',
};
const active: React.CSSProperties = { borderColor: 'var(--color-accent)', color: 'var(--color-accent)', fontWeight: 600 };

const ekey = (a: number, b: number) => (a < b ? `${a},${b}` : `${b},${a}`);
const tkey = (t: number[]) => [...t].sort((a, b) => a - b).join(',');

function segDist(px: number, py: number, ax: number, ay: number, bx: number, by: number) {
  const dx = bx - ax;
  const dy = by - ay;
  const L = dx * dx + dy * dy || 1;
  const t = Math.max(0, Math.min(1, ((px - ax) * dx + (py - ay) * dy) / L));
  return Math.hypot(px - (ax + t * dx), py - (ay + t * dy));
}
const area = (a: V, b: V, c: V) => Math.abs((b.x - a.x) * (c.y - a.y) - (c.x - a.x) * (b.y - a.y)) / 2;
function inTri(px: number, py: number, a: V, b: V, c: V) {
  const s = (p: V, q: V) => (q.x - p.x) * (py - p.y) - (q.y - p.y) * (px - p.x);
  const d1 = s(a, b);
  const d2 = s(b, c);
  const d3 = s(c, a);
  return !((d1 < 0 || d2 < 0 || d3 < 0) && (d1 > 0 || d2 > 0 || d3 > 0));
}

export default function EulerCharacteristicExplorer() {
  const { ref: containerRef, width: containerWidth } = useResizeObserver<HTMLDivElement>();
  const [cx, setCx] = useState<Complex>(() => PRESETS[0].build());
  const [mode, setMode] = useState<Mode>('edge');
  const [sel, setSel] = useState<number | null>(null);
  const [punctured, setPunctured] = useState(false);

  const W = Math.max(280, containerWidth || 640);
  const wide = W >= 660;
  const canvasW = wide ? Math.min(420, W - 240) : W;
  const canvasH = Math.round(canvasW * 0.8);

  const edgeSet = useMemo(() => new Set(cx.edges.map(([a, b]) => ekey(a, b))), [cx.edges]);
  const triSet = useMemo(() => new Set(cx.tris.map(tkey)), [cx.tris]);
  const vById = useMemo(() => new Map(cx.verts.map((v) => [v.id, v])), [cx.verts]);

  // Candidate triangles: 3-cliques of the edge graph.
  const cliques = useMemo(() => {
    const adj = new Map<number, Set<number>>();
    cx.verts.forEach((v) => adj.set(v.id, new Set()));
    cx.edges.forEach(([a, b]) => {
      adj.get(a)?.add(b);
      adj.get(b)?.add(a);
    });
    const out: [number, number, number][] = [];
    for (const [a, b] of cx.edges)
      for (const c of adj.get(a) ?? []) if (c > b && adj.get(b)?.has(c)) out.push([a, b, c].sort((p, q) => p - q) as [number, number, number]);
    return out;
  }, [cx]);

  const stats = useMemo(() => {
    const simplices = faceClosure([...cx.verts.map((v) => [v.id]), ...cx.edges, ...cx.tris]);
    const f = fVector(simplices);
    while (f.length < 3) f.push(0);
    const b = simplices.length ? bettiNumbers(simplices) : [0];
    while (b.length < 3) b.push(0);
    return { f, b, chi: eulerChar(f), chiB: eulerChar(b) };
  }, [cx]);

  const surfaces = useMemo(
    () =>
      CLOSED_SURFACES.map((s) => {
        const K = faceClosure(punctured ? s.triangles.slice(1) : s.triangles);
        const f = fVector(K);
        const b = bettiNumbers(K);
        return { ...s, f, b, chi: eulerChar(f) };
      }),
    [punctured],
  );

  const handleClick = (e: React.MouseEvent<SVGSVGElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const px = (e.clientX - rect.left) / rect.width;
    const py = (e.clientY - rect.top) / rect.height;
    const tolE = 8 / canvasW; // edge tolerance in width-normalized units
    // Vertex hit-test in screen pixels (14 px radius).
    const hitV = cx.verts.find((v) => Math.hypot((v.x - px) * canvasW, (v.y - py) * canvasH) < 14);

    if (mode === 'vertex') {
      if (hitV) return;
      const id = cx.verts.reduce((m, v) => Math.max(m, v.id), -1) + 1;
      setCx({ ...cx, verts: [...cx.verts, { id, x: px, y: py }] });
      return;
    }
    if (mode === 'edge') {
      if (!hitV) {
        setSel(null);
        return;
      }
      if (sel === null || sel === hitV.id) {
        setSel(sel === hitV.id ? null : hitV.id);
        return;
      }
      const k = ekey(sel, hitV.id);
      if (edgeSet.has(k)) {
        setCx({
          ...cx,
          edges: cx.edges.filter(([a, b]) => ekey(a, b) !== k),
          tris: cx.tris.filter((t) => !(t.includes(sel) && t.includes(hitV.id))),
        });
      } else {
        setCx({ ...cx, edges: [...cx.edges, sel < hitV.id ? [sel, hitV.id] : [hitV.id, sel]] });
      }
      setSel(null);
      return;
    }
    // Triangle hit: smallest candidate (filled or not, by mode) containing the point.
    const triHit = (pool: [number, number, number][]) =>
      pool
        .filter((t) => inTri(px, py * (canvasH / canvasW), ...(t.map((id) => ({ ...vById.get(id)!, y: vById.get(id)!.y * (canvasH / canvasW) })) as [V, V, V])))
        .sort((s, t) => area(...(s.map((id) => vById.get(id)!) as [V, V, V])) - area(...(t.map((id) => vById.get(id)!) as [V, V, V])))[0];
    if (mode === 'fill') {
      const t = triHit(cliques);
      if (!t) return;
      const k = tkey(t);
      setCx({ ...cx, tris: triSet.has(k) ? cx.tris.filter((u) => tkey(u) !== k) : [...cx.tris, t] });
      return;
    }
    // Erase: vertex > edge > triangle.
    if (hitV) {
      setCx({
        verts: cx.verts.filter((v) => v.id !== hitV.id),
        edges: cx.edges.filter((ed) => !ed.includes(hitV.id)),
        tris: cx.tris.filter((t) => !t.includes(hitV.id)),
      });
      return;
    }
    const hitE = cx.edges.find(([a, b]) => {
      const A = vById.get(a)!;
      const B = vById.get(b)!;
      return segDist(px, py * (canvasH / canvasW), A.x, A.y * (canvasH / canvasW), B.x, B.y * (canvasH / canvasW)) < tolE;
    });
    if (hitE) {
      setCx({ ...cx, edges: cx.edges.filter((ed) => ed !== hitE), tris: cx.tris.filter((t) => !(t.includes(hitE[0]) && t.includes(hitE[1]))) });
      return;
    }
    const t = triHit(cx.tris);
    if (t) setCx({ ...cx, tris: cx.tris.filter((u) => u !== t) });
  };

  const svgRef = useD3<SVGSVGElement>(
    (svg) => {
      svg.selectAll('*').remove();
      const X = (v: V) => v.x * canvasW;
      const Y = (v: V) => v.y * canvasH;
      const g = svg.append('g');
      g.append('rect').attr('width', canvasW).attr('height', canvasH).attr('rx', 6).style('fill', 'var(--color-muted-bg)').style('stroke', 'var(--color-muted-border)');
      // Fillable hints.
      if (mode === 'fill') {
        for (const t of cliques) {
          if (triSet.has(tkey(t))) continue;
          const [a, b, c] = t.map((id) => vById.get(id)!);
          g.append('path')
            .attr('d', `M${X(a)},${Y(a)}L${X(b)},${Y(b)}L${X(c)},${Y(c)}Z`)
            .attr('fill', 'none')
            .style('stroke', dimensionColors[2])
            .attr('stroke-dasharray', '4 3')
            .attr('stroke-width', 1.2)
            .attr('opacity', 0.8);
        }
      }
      for (const t of cx.tris) {
        const [a, b, c] = t.map((id) => vById.get(id)!);
        g.append('path').attr('d', `M${X(a)},${Y(a)}L${X(b)},${Y(b)}L${X(c)},${Y(c)}Z`).attr('fill', dimensionColors[2]).attr('fill-opacity', 0.28);
      }
      for (const [p, q] of cx.edges) {
        const a = vById.get(p)!;
        const b = vById.get(q)!;
        g.append('line').attr('x1', X(a)).attr('y1', Y(a)).attr('x2', X(b)).attr('y2', Y(b)).attr('stroke', dimensionColors[1]).attr('stroke-width', 2.2);
      }
      for (const v of cx.verts) {
        if (v.id === sel) g.append('circle').attr('cx', X(v)).attr('cy', Y(v)).attr('r', 11).attr('fill', 'none').style('stroke', 'var(--color-accent)').attr('stroke-width', 2);
        g.append('circle').attr('cx', X(v)).attr('cy', Y(v)).attr('r', 6).attr('fill', dimensionColors[0]).style('stroke', 'var(--color-bg)').attr('stroke-width', 1.5);
      }
      if (!cx.verts.length) {
        g.append('text').attr('x', canvasW / 2).attr('y', canvasH / 2).attr('text-anchor', 'middle').attr('font-size', 12).style('fill', 'var(--color-text-secondary)').text('Empty complex. Pick Vertex mode and click to add points.');
      }
    },
    [cx, mode, sel, cliques, triSet, vById, canvasW, canvasH],
  );

  const { f, b, chi, chiB } = stats;
  const row = (label: string, vals: number[], colors = true) =>
    vals.slice(0, 3).map((x, k) => (
      <span key={`${label}${k}`} className="tabular-nums" style={{ color: colors ? dimensionTextColors[k] : undefined, fontWeight: 600 }}>
        {k > 0 ? (k % 2 ? ' − ' : ' + ') : ''}
        {x}
      </span>
    ));

  return (
    <div ref={containerRef} className="not-prose my-8 w-full" style={{ fontFamily: 'var(--font-sans)', fontSize: '0.85rem' }}>
      <div className="mb-2 flex flex-wrap items-center gap-2">
        <span style={{ color: 'var(--color-text-secondary)' }}>Mode</span>
        {MODES.map((m) => (
          <button key={m.id} style={{ ...btn, ...(mode === m.id ? active : {}) }} onClick={() => { setMode(m.id); setSel(null); }}>
            {m.label}
          </button>
        ))}
        <span className="mx-1" style={{ color: 'var(--color-border)' }}>|</span>
        <span style={{ color: 'var(--color-text-secondary)' }}>Start from</span>
        {PRESETS.map((p) => (
          <button key={p.id} style={btn} onClick={() => { setCx(p.build()); setSel(null); }}>
            {p.label}
          </button>
        ))}
      </div>
      <p className="mb-2 text-xs" style={{ color: 'var(--color-text-secondary)' }}>
        {MODES.find((m) => m.id === mode)!.hint}
      </p>

      <div className={wide ? 'flex items-start gap-6' : 'flex flex-col gap-4'}>
        <svg
          ref={svgRef}
          width={canvasW}
          height={canvasH}
          viewBox={`0 0 ${canvasW} ${canvasH}`}
          style={{ maxWidth: '100%', display: 'block', cursor: 'crosshair', touchAction: 'manipulation' }}
          onClick={handleClick}
          role="img"
          aria-label="Editable simplicial complex"
        />
        <div className="flex-1 space-y-3" style={{ color: 'var(--color-text)' }}>
          <div>
            <div className="text-xs" style={{ color: 'var(--color-text-secondary)' }}>Count simplices</div>
            <div className="text-base">
              χ = f₀ − f₁ + f₂ = {row('f', f)} = <strong className="tabular-nums">{chi}</strong>
            </div>
          </div>
          <div>
            <div className="text-xs" style={{ color: 'var(--color-text-secondary)' }}>Count holes (ℤ₂ homology, by matrix reduction)</div>
            <div className="text-base">
              β₀ − β₁ + β₂ = {row('b', b)} = <strong className="tabular-nums">{chiB}</strong>
            </div>
          </div>
          <div className="rounded px-3 py-2 text-sm" style={{ background: chi === chiB ? 'var(--color-badge-green-bg)' : 'var(--color-badge-red-bg)', color: chi === chiB ? 'var(--color-badge-green-text)' : 'var(--color-badge-red-text)' }}>
            {chi === chiB ? '✓ Euler–Poincaré: the two counts agree.' : '✗ The counts disagree. This should be impossible.'}
          </div>
          <ul className="space-y-1 text-xs" style={{ color: 'var(--color-text-secondary)' }}>
            <li>
              <span style={{ color: dimensionTextColors[0] }}>β₀ = {b[0]}</span> connected component{b[0] === 1 ? '' : 's'},{' '}
              <span style={{ color: dimensionTextColors[1] }}>β₁ = {b[1]}</span> independent loop{b[1] === 1 ? '' : 's'}.
            </li>
            <li>Filling a triangle adds one to f₂. If it fills a hole, β₁ drops by one; otherwise it caps a cycle that was already a boundary. Either way, χ changes by exactly as much on both sides.</li>
          </ul>
        </div>
      </div>

      <div className="mt-6">
        <div className="mb-2 flex flex-wrap items-center gap-3">
          <span className="text-sm font-medium" style={{ color: 'var(--color-text)' }}>Closed surfaces from Example 4</span>
          <label className="flex items-center gap-2 text-xs" style={{ color: 'var(--color-text-secondary)' }}>
            <input type="checkbox" checked={punctured} onChange={(e) => setPunctured(e.target.checked)} />
            Puncture each surface (remove one triangle)
          </label>
        </div>
        <div className="grid gap-3" style={{ gridTemplateColumns: `repeat(auto-fit, minmax(190px, 1fr))` }}>
          {surfaces.map((s) => (
            <div key={s.id} className="rounded-md px-3 py-2" style={{ border: '1px solid var(--color-border)', background: 'var(--color-surface)' }}>
              <div className="text-xs font-medium" style={{ color: 'var(--color-text)' }}>{s.name}</div>
              <div className="mt-1 text-xs tabular-nums" style={{ color: 'var(--color-text-secondary)' }}>
                f = ({s.f.join(', ')}) → χ = <strong style={{ color: 'var(--color-text)' }}>{s.chi}</strong>
              </div>
              <div className="text-xs tabular-nums" style={{ color: 'var(--color-text-secondary)' }}>
                β = ({s.b.join(', ')}) → {s.b[0]} − {s.b[1]} + {s.b[2]} = <strong style={{ color: 'var(--color-text)' }}>{eulerChar(s.b)}</strong>
              </div>
              {s.id === 'rp2' && (
                <div className="mt-1 text-xs" style={{ color: 'var(--color-text-secondary)' }}>
                  Over ℤ₂, ℝP² has β₁ = β₂ = 1 (over ℚ both are 0). The alternating sum is {eulerChar(s.b)} either way.
                </div>
              )}
            </div>
          ))}
        </div>
        <p className="mt-2 text-xs" style={{ color: 'var(--color-text-secondary)' }}>
          {punctured
            ? 'Removing one triangle drops f₂ by one and destroys the enclosed 2-cycle (β₂: 1 → 0), so χ falls by one on both sides.'
            : 'Each closed surface carries exactly one 2-cycle over ℤ₂: the sum of all its triangles. Puncture it to see that cycle disappear.'}
        </p>
      </div>
    </div>
  );
}
