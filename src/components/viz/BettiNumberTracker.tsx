import { useMemo, useState } from 'react';
import * as d3 from 'd3';
import { useD3 } from './shared/useD3';
import { useResizeObserver } from './shared/useResizeObserver';
import { dimensionColors, dimensionTextColors } from './shared/colorScales';
import { barcode, bettiAt, eulerChar, vietorisRips2 } from './shared/persistent-homology';

/**
 * BettiNumberTracker — β₀(ε) and β₁(ε) of the Vietoris–Rips complex (diameter convention:
 * an edge enters when d(p, q) ≤ ε) as step functions of the scale, with a draggable ε
 * cursor and a compact drawing of the complex at that scale. The Betti numbers are read
 * off the persistence barcode of the 2-skeleton: β_k(ε) = number of H_k bars alive at ε.
 */

type Pt = { x: number; y: number };

const circle12: Pt[] = Array.from({ length: 12 }, (_, i) => ({ x: Math.cos((2 * Math.PI * i) / 12), y: Math.sin((2 * Math.PI * i) / 12) }));
const noisy16: Pt[] = Array.from({ length: 16 }, (_, i) => {
  const a = (2 * Math.PI * i) / 16 + 0.08 * Math.sin(5 * i);
  const r = 1 + 0.14 * Math.sin(7 * i + 1);
  return { x: r * Math.cos(a), y: r * Math.sin(a) };
});
const twoCircles: Pt[] = [
  ...Array.from({ length: 8 }, (_, i) => ({ x: -1.45 + 0.75 * Math.cos((2 * Math.PI * i) / 8), y: 0.75 * Math.sin((2 * Math.PI * i) / 8) })),
  ...Array.from({ length: 8 }, (_, i) => ({ x: 1.45 + 0.75 * Math.cos((2 * Math.PI * i) / 8 + 0.3), y: 0.75 * Math.sin((2 * Math.PI * i) / 8 + 0.3) })),
];
const figureEight: Pt[] = [
  { x: 0, y: 0 },
  ...Array.from({ length: 8 }, (_, i) => ({ x: -1 + Math.cos((2 * Math.PI * (i + 1)) / 9), y: Math.sin((2 * Math.PI * (i + 1)) / 9) })),
  ...Array.from({ length: 8 }, (_, i) => ({ x: 1 - Math.cos((2 * Math.PI * (i + 1)) / 9), y: Math.sin((2 * Math.PI * (i + 1)) / 9) })),
];

const PRESETS: { id: string; label: string; pts: Pt[]; note: string }[] = [
  { id: 'circle', label: 'Circle (12 points)', pts: circle12, note: 'The same 12 points as the complex above. One loop lives on [2 sin 15°, √3) ≈ [0.52, 1.73).' },
  { id: 'noisy', label: 'Noisy circle', pts: noisy16, note: 'Jitter staggers the merges, so β₀ falls in many small steps, but the one long-lived loop survives.' },
  { id: 'two', label: 'Two circles', pts: twoCircles, note: 'Two components until ε bridges the gap, and two loops for a while: β₀ and β₁ both reach 2.' },
  { id: 'eight', label: 'Figure eight', pts: figureEight, note: 'One component, but two independent loops that share a point.' },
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

export default function BettiNumberTracker() {
  const { ref: containerRef, width: containerWidth } = useResizeObserver<HTMLDivElement>();
  const [presetId, setPresetId] = useState('circle');
  const preset = PRESETS.find((p) => p.id === presetId)!;
  const pts = preset.pts;

  const { bars, simplices, epsMax, events } = useMemo(() => {
    const filt = vietorisRips2(pts);
    const bs = barcode(filt).filter((b) => b.death > b.birth);
    let diam = 0;
    for (const s of filt) if (s.verts.length === 2) diam = Math.max(diam, s.time);
    // Every ε where β0 or β1 can change.
    const ev = new Set<number>([0]);
    bs.forEach((b) => {
      if (b.dim <= 1) {
        ev.add(b.birth);
        if (Number.isFinite(b.death)) ev.add(b.death);
      }
    });
    return { bars: bs, simplices: filt, epsMax: Math.ceil(diam * 1.08 * 10) / 10, events: [...ev].sort((a, b) => a - b) };
  }, [pts]);

  const [eps, setEps] = useState(0.8);
  const e = Math.min(eps, epsMax);

  const b0 = bettiAt(bars, 0, e);
  const b1 = bettiAt(bars, 1, e);
  const b2 = bettiAt(bars, 2, e);
  const f = [0, 0, 0];
  for (const s of simplices) if (s.time <= e) f[s.verts.length - 1]++;

  const W = Math.max(280, containerWidth || 680);
  const wide = W >= 640;
  const drawS = wide ? Math.min(260, Math.floor(W * 0.38)) : Math.min(W, 300);
  const chartW = wide ? W - drawS - 24 : W;
  const chartH = 230;

  const drawRef = useD3<SVGSVGElement>(
    (svg) => {
      svg.selectAll('*').remove();
      const xs = d3.extent(pts, (p) => p.x) as [number, number];
      const ys = d3.extent(pts, (p) => p.y) as [number, number];
      const span = Math.max(xs[1] - xs[0], ys[1] - ys[0]) || 1;
      const pad = 18;
      const sc = (drawS - 2 * pad) / span;
      const X = (x: number) => drawS / 2 + (x - (xs[0] + xs[1]) / 2) * sc;
      const Y = (y: number) => drawS / 2 - (y - (ys[0] + ys[1]) / 2) * sc;
      const g = svg.append('g');
      g.append('rect').attr('width', drawS).attr('height', drawS).attr('rx', 6).style('fill', 'var(--color-muted-bg)').style('stroke', 'var(--color-muted-border)');
      pts.forEach((p) =>
        g.append('circle').attr('cx', X(p.x)).attr('cy', Y(p.y)).attr('r', (e / 2) * sc).style('fill', 'var(--color-accent)').attr('opacity', 0.06),
      );
      for (const s of simplices) {
        if (s.time > e) break;
        const P = s.verts.map((i) => pts[i]);
        if (s.verts.length === 3) {
          g.append('path')
            .attr('d', `M${X(P[0].x)},${Y(P[0].y)}L${X(P[1].x)},${Y(P[1].y)}L${X(P[2].x)},${Y(P[2].y)}Z`)
            .attr('fill', dimensionColors[2])
            .attr('fill-opacity', 0.07);
        } else if (s.verts.length === 2) {
          g.append('line').attr('x1', X(P[0].x)).attr('y1', Y(P[0].y)).attr('x2', X(P[1].x)).attr('y2', Y(P[1].y)).attr('stroke', dimensionColors[1]).attr('stroke-width', 1.3).attr('opacity', 0.75);
        }
      }
      pts.forEach((p) => g.append('circle').attr('cx', X(p.x)).attr('cy', Y(p.y)).attr('r', 4).attr('fill', dimensionColors[0]));
    },
    [pts, simplices, e, drawS],
  );

  const chartRef = useD3<SVGSVGElement>(
    (svg) => {
      svg.selectAll('*').remove();
      const m = { top: 12, right: 14, bottom: 34, left: 40 };
      const gap = 18;
      const panelH = (chartH - m.top - m.bottom - gap) / 2;
      const x = d3.scaleLinear().domain([0, epsMax]).range([m.left, chartW - m.right]);
      const grid = d3.range(0, 401).map((i) => (i / 400) * epsMax);
      const samples = [...new Set([...grid, ...events.filter((t) => t <= epsMax)])].sort((a, b) => a - b);

      const panels: { dim: number; top: number; max: number }[] = [
        { dim: 0, top: m.top, max: Math.max(1, pts.length) },
        { dim: 1, top: m.top + panelH + gap, max: Math.max(2, ...samples.map((t) => bettiAt(bars, 1, t))) },
      ];
      const g = svg.append('g');
      for (const p of panels) {
        const y = d3.scaleLinear().domain([0, p.max]).range([p.top + panelH, p.top]);
        const col = dimensionColors[p.dim];
        const line = d3
          .line<number>()
          .x((t) => x(t))
          .y((t) => y(bettiAt(bars, p.dim, t)))
          .curve(d3.curveStepAfter);
        const area = d3
          .area<number>()
          .x((t) => x(t))
          .y0(y(0))
          .y1((t) => y(bettiAt(bars, p.dim, t)))
          .curve(d3.curveStepAfter);
        g.append('path').attr('d', area(samples) ?? '').attr('fill', col).attr('fill-opacity', 0.12);
        g.append('path').attr('d', line(samples) ?? '').attr('fill', 'none').attr('stroke', col).attr('stroke-width', 2);
        g.append('g')
          .attr('transform', `translate(${m.left}, 0)`)
          .call(d3.axisLeft(y).ticks(Math.min(p.max, 4)).tickFormat(d3.format('d')).tickSizeOuter(0))
          .call((a) => a.selectAll('text').attr('font-size', 10));
        g.append('text')
          .attr('x', m.left + 6)
          .attr('y', p.top + 11)
          .attr('font-size', 11)
          .attr('font-weight', 600)
          .style('fill', dimensionTextColors[p.dim])
          .text(p.dim === 0 ? 'β₀ (components)' : 'β₁ (loops)');
      }
      g.append('g')
        .attr('transform', `translate(0, ${chartH - m.bottom})`)
        .call(d3.axisBottom(x).ticks(6).tickSizeOuter(0))
        .call((a) => a.selectAll('text').attr('font-size', 10));
      g.append('text')
        .attr('x', (m.left + chartW - m.right) / 2)
        .attr('y', chartH - 4)
        .attr('text-anchor', 'middle')
        .attr('font-size', 11)
        .style('fill', 'var(--color-text)')
        .text('ε (edge enters when distance ≤ ε)');

      // Cursor.
      g.append('line')
        .attr('x1', x(e))
        .attr('x2', x(e))
        .attr('y1', m.top - 4)
        .attr('y2', chartH - m.bottom)
        .style('stroke', 'var(--color-accent)')
        .attr('stroke-width', 1.8);
      g.append('circle').attr('cx', x(e)).attr('cy', m.top - 4).attr('r', 5).style('fill', 'var(--color-accent)');

      // Drag / click to set ε.
      const overlay = g
        .append('rect')
        .attr('x', m.left)
        .attr('y', 0)
        .attr('width', chartW - m.left - m.right)
        .attr('height', chartH - m.bottom)
        .attr('fill', 'transparent')
        .style('cursor', 'ew-resize');
      const setFrom = (ev: PointerEvent) => {
        const [px] = d3.pointer(ev, svg.node());
        setEps(Math.max(0, Math.min(epsMax, x.invert(px))));
      };
      overlay.on('pointerdown', (ev: PointerEvent) => {
        (ev.target as Element).setPointerCapture?.(ev.pointerId);
        setFrom(ev);
      });
      overlay.on('pointermove', (ev: PointerEvent) => {
        if (ev.buttons & 1) setFrom(ev);
      });
    },
    [bars, events, epsMax, chartW, e, pts.length],
  );

  return (
    <div ref={containerRef} className="not-prose my-8 w-full" style={{ fontFamily: 'var(--font-sans)', fontSize: '0.85rem' }}>
      <div className="mb-2 flex flex-wrap items-center gap-2">
        <span style={{ color: 'var(--color-text-secondary)' }}>Point cloud</span>
        {PRESETS.map((p) => (
          <button
            key={p.id}
            style={{ ...btn, ...(p.id === presetId ? { borderColor: 'var(--color-accent)', color: 'var(--color-accent)', fontWeight: 600 } : {}) }}
            onClick={() => setPresetId(p.id)}
          >
            {p.label}
          </button>
        ))}
      </div>
      <p className="mb-3 text-xs" style={{ color: 'var(--color-text-secondary)' }}>
        {preset.note}
      </p>
      <div className={wide ? 'flex items-start gap-6' : 'flex flex-col gap-4'}>
        <svg ref={drawRef} width={drawS} height={drawS} viewBox={`0 0 ${drawS} ${drawS}`} style={{ maxWidth: '100%', display: 'block' }} role="img" aria-label={`Vietoris–Rips complex at epsilon ${e.toFixed(2)}`} />
        <div style={{ flex: 1, minWidth: 0 }}>
          <svg ref={chartRef} width={chartW} height={chartH} viewBox={`0 0 ${chartW} ${chartH}`} style={{ maxWidth: '100%', display: 'block', touchAction: 'none' }} role="img" aria-label="Betti numbers as functions of epsilon" />
          <input
            type="range"
            min={0}
            max={epsMax}
            step={0.005}
            value={e}
            onChange={(ev) => setEps(Number(ev.target.value))}
            aria-label="Scale parameter epsilon"
            style={{ width: '100%' }}
          />
        </div>
      </div>
      <div className="mt-2 flex flex-wrap items-baseline gap-x-6 gap-y-1">
        <span className="tabular-nums" style={{ color: 'var(--color-text)' }}>
          ε = <strong>{e.toFixed(2)}</strong>
        </span>
        <span className="tabular-nums">
          <strong style={{ color: dimensionTextColors[0] }}>β₀ = {b0}</strong> · <strong style={{ color: dimensionTextColors[1] }}>β₁ = {b1}</strong>
        </span>
        <span className="tabular-nums text-xs" style={{ color: 'var(--color-text-secondary)' }}>
          {f[0]} vertices, {f[1]} edges, {f[2]} triangles
        </span>
      </div>
      <p className="mt-1 text-xs tabular-nums" style={{ color: 'var(--color-text-secondary)' }}>
        Euler check: f₀ − f₁ + f₂ = {f[0]} − {f[1]} + {f[2]} = {eulerChar(f)} = β₀ − β₁ + β₂ = {b0} − {b1} + {b2}
        {b2 > 0 && ' (β₂ counts hollow tetrahedra: this complex stops at triangles, so nothing fills them)'}.
      </p>
    </div>
  );
}
