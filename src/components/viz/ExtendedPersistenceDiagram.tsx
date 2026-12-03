import { useEffect, useMemo, useRef, useState } from 'react';
import * as d3 from 'd3';
import { useD3 } from './shared/useD3';
import { useResizeObserver } from './shared/useResizeObserver';
import { dimensionColors, dimensionTextColors } from './shared/colorScales';
import { extendedPersistence, torusMesh, type ExtendedPair, type ExtendedPairType } from './shared/persistent-homology';

/**
 * ExtendedPersistenceDiagram — extended persistence of the height function on a
 * triangulated torus (24 × 12 grid, R = 2, r = 1), computed live in the browser via
 * the cone construction. The sweep slider walks the two-phase extended filtration:
 * s ∈ [0, 1] raises the sublevel set K_t, s ∈ [1, 2] lowers the superlevel set K^t,
 * which is coned off (drawn gray) so the homology shown is that of the pair (K, K^t).
 */

const DEG = Math.PI / 180;
const SHAPES: Record<ExtendedPairType, d3.SymbolType> = {
  ordinary: d3.symbolCircle,
  relative: d3.symbolSquare,
  extended: d3.symbolDiamond,
};
const TYPE_LABEL: Record<ExtendedPairType, string> = { ordinary: 'Ord', relative: 'Rel', extended: 'Ext' };
const sub = (k: number) => '₀₁₂₃₄₅₆₇₈₉'[k] ?? String(k);

const PRESETS = [
  { id: 'upright', label: 'Upright (Example 5)', tilt: 0, ripple: 0 },
  { id: 'villarceau', label: 'Tilt 60° (saddles meet)', tilt: 60, ripple: 0 },
  { id: 'bumpy', label: 'Bumpy torus', tilt: 45, ripple: 0.3 },
];

const btnStyle: React.CSSProperties = {
  padding: '0.25rem 0.65rem',
  border: '1px solid var(--color-border)',
  borderRadius: 4,
  background: 'transparent',
  color: 'var(--color-text)',
  cursor: 'pointer',
  fontSize: '0.8rem',
};

/** Is the class alive at sweep position s? Deaths in the superlevel phase never precede s ≤ 1. */
function aliveAt(p: ExtendedPair, s: number): boolean {
  if (p.sBirth > s) return false;
  return s <= 1 ? p.sDeath >= 1 || p.sDeath > s : p.sDeath > s;
}

export default function ExtendedPersistenceDiagram() {
  const { ref: containerRef, width: containerWidth } = useResizeObserver<HTMLDivElement>();
  const [tilt, setTilt] = useState(0);
  const [ripple, setRipple] = useState(0);
  const [sweep, setSweep] = useState(0.62);
  const [playing, setPlaying] = useState(false);
  const rafRef = useRef<number | null>(null);

  const { mesh, ep } = useMemo(() => {
    const m = torusMesh({ tilt: tilt * DEG, ripple });
    return { mesh: m, ep: extendedPersistence(m.simplices, m.f, 1e-6) };
  }, [tilt, ripple]);
  const { fMin, fMax, pairs } = ep;
  const range = fMax - fMin || 1;
  const phase: 1 | 2 = sweep <= 1 ? 1 : 2;
  const level = phase === 1 ? fMin + sweep * range : fMax - (sweep - 1) * range;

  // Play the sweep 0 → 2 over ~9 s.
  useEffect(() => {
    if (!playing) return;
    let last = performance.now();
    const tick = (now: number) => {
      const dt = (now - last) / 1000;
      last = now;
      let stop = false;
      setSweep((s) => {
        const next = s + dt * (2 / 9);
        if (next >= 2) {
          stop = true;
          return 2;
        }
        return next;
      });
      if (stop) setPlaying(false);
      else rafRef.current = requestAnimationFrame(tick);
    };
    rafRef.current = requestAnimationFrame(tick);
    return () => {
      if (rafRef.current) cancelAnimationFrame(rafRef.current);
    };
  }, [playing]);

  const W = Math.max(300, containerWidth || 720);
  const wide = W >= 700;
  const panelW = wide ? Math.floor((W - 24) / 2) : W;
  const torusH = Math.round(Math.min(panelW, 420) * 0.86);
  const diagS = Math.min(panelW, 400);

  // Projection (yaw only, so horizontal planes stay horizontal lines on screen).
  const yaw = 0.55;
  const proj = useMemo(() => {
    const n = mesh.f.length;
    const sx = new Float64Array(n);
    const depth = new Float64Array(n);
    for (let k = 0; k < n; k++) {
      const x = mesh.pos[3 * k];
      const y = mesh.pos[3 * k + 1];
      sx[k] = x * Math.cos(yaw) + y * Math.sin(yaw);
      depth[k] = y * Math.cos(yaw) - x * Math.sin(yaw);
    }
    return { sx, depth };
  }, [mesh]);

  const torusRef = useD3<SVGSVGElement>(
    (svg) => {
      svg.selectAll('*').remove();
      const pad = 18;
      const ext = 3.6; // fixed world half-extent so tilting doesn't rescale
      const scale = Math.min((panelW - 2 * pad) / (2 * ext), (torusH - 2 * pad) / (2 * ext));
      const cx = panelW / 2;
      const cy = torusH / 2;
      const X = (v: number) => cx + v * scale;
      const Y = (z: number) => cy - z * scale;
      const color = d3.scaleSequential(d3.interpolateViridis).domain([fMin, fMax]);
      const L = (() => {
        const l = [-0.45, -0.6, 0.66];
        const nrm = Math.hypot(l[0], l[1], l[2]);
        return l.map((c) => c / nrm);
      })();

      const tris = mesh.triangles.map((t) => {
        const [a, b, c] = t;
        const P = (k: number) => [mesh.pos[3 * k], mesh.pos[3 * k + 1], mesh.pos[3 * k + 2]];
        const pa = P(a);
        const pb = P(b);
        const pc = P(c);
        const u = [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]];
        const v = [pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]];
        const nx = u[1] * v[2] - u[2] * v[1];
        const ny = u[2] * v[0] - u[0] * v[2];
        const nz = u[0] * v[1] - u[1] * v[0];
        const nn = Math.hypot(nx, ny, nz) || 1;
        const lambert = Math.abs((nx * L[0] + ny * L[1] + nz * L[2]) / nn);
        const fmax = Math.max(mesh.f[a], mesh.f[b], mesh.f[c]);
        const fmin = Math.min(mesh.f[a], mesh.f[b], mesh.f[c]);
        const fmean = (mesh.f[a] + mesh.f[b] + mesh.f[c]) / 3;
        const depth = (proj.depth[a] + proj.depth[b] + proj.depth[c]) / 3;
        const d = `M${X(proj.sx[a])},${Y(mesh.f[a])}L${X(proj.sx[b])},${Y(mesh.f[b])}L${X(proj.sx[c])},${Y(mesh.f[c])}Z`;
        return { d, depth, lambert, fmax, fmin, fmean };
      });
      tris.sort((p, q) => q.depth - p.depth);

      const g = svg.append('g');
      for (const t of tris) {
        const shade = 0.42 + 0.58 * t.lambert;
        let present: boolean;
        let coned = false;
        if (phase === 1) present = t.fmax <= level + 1e-12;
        else {
          present = true;
          coned = t.fmin >= level - 1e-12;
        }
        if (!present) {
          g.append('path')
            .attr('d', t.d)
            .style('fill', 'var(--color-muted-bg)')
            .attr('fill-opacity', 0.25)
            .style('stroke', 'var(--color-muted-border)')
            .attr('stroke-opacity', 0.35)
            .attr('stroke-width', 0.4);
          continue;
        }
        const base = d3.rgb(coned ? '#9ca3af' : color(t.fmean));
        const c = d3.rgb(base.r * shade, base.g * shade, base.b * shade);
        g.append('path')
          .attr('d', t.d)
          .attr('fill', c.formatHex())
          .attr('stroke', c.darker(0.4).formatHex())
          .attr('stroke-width', 0.3);
      }

      // Level line.
      g.append('line')
        .attr('x1', 4)
        .attr('x2', panelW - 4)
        .attr('y1', Y(level))
        .attr('y2', Y(level))
        .style('stroke', 'var(--color-accent)')
        .attr('stroke-width', 1.6)
        .attr('stroke-dasharray', '6 4');
      g.append('text')
        .attr('x', panelW - 6)
        .attr('y', Y(level) - 5)
        .attr('text-anchor', 'end')
        .attr('font-size', 11)
        .style('fill', 'var(--color-accent)')
        .text(`${phase === 1 ? '↑' : '↓'} f = ${level.toFixed(2)}`);
    },
    [mesh, proj, panelW, torusH, level, phase, fMin, fMax],
  );

  const diagramRef = useD3<SVGSVGElement>(
    (svg) => {
      svg.selectAll('*').remove();
      const m = { top: 14, right: 14, bottom: 40, left: 44 };
      const lo = fMin - 0.12 * range;
      const hi = fMax + 0.12 * range;
      const x = d3.scaleLinear().domain([lo, hi]).range([m.left, diagS - m.right]);
      const y = d3.scaleLinear().domain([lo, hi]).range([diagS - m.bottom, m.top]);
      const g = svg.append('g');

      // Above / below diagonal shading.
      g.append('path')
        .attr('d', `M${x(lo)},${y(lo)}L${x(hi)},${y(hi)}L${x(lo)},${y(hi)}Z`)
        .style('fill', 'var(--color-muted-bg)')
        .attr('opacity', 0.6);
      g.append('line')
        .attr('x1', x(lo))
        .attr('y1', y(lo))
        .attr('x2', x(hi))
        .attr('y2', y(hi))
        .style('stroke', 'var(--color-text-secondary)')
        .attr('stroke-dasharray', '4 4');
      g.append('text')
        .attr('x', x(lo) + 6)
        .attr('y', y(hi) + 14)
        .attr('font-size', 10)
        .style('fill', 'var(--color-text-secondary)')
        .text('death > birth');
      g.append('text')
        .attr('x', x(hi) - 6)
        .attr('y', y(lo) - 8)
        .attr('text-anchor', 'end')
        .attr('font-size', 10)
        .style('fill', 'var(--color-text-secondary)')
        .text('death < birth');

      g.append('g')
        .attr('transform', `translate(0, ${diagS - m.bottom})`)
        .call(d3.axisBottom(x).ticks(5).tickSizeOuter(0))
        .call((a) => a.selectAll('text').attr('font-size', 10));
      g.append('g')
        .attr('transform', `translate(${m.left}, 0)`)
        .call(d3.axisLeft(y).ticks(5).tickSizeOuter(0))
        .call((a) => a.selectAll('text').attr('font-size', 10));
      g.append('text')
        .attr('x', (m.left + diagS - m.right) / 2)
        .attr('y', diagS - 6)
        .attr('text-anchor', 'middle')
        .attr('font-size', 11)
        .style('fill', 'var(--color-text)')
        .text('birth (height)');
      g.append('text')
        .attr('transform', 'rotate(-90)')
        .attr('x', -(m.top + diagS - m.bottom) / 2)
        .attr('y', 12)
        .attr('text-anchor', 'middle')
        .attr('font-size', 11)
        .style('fill', 'var(--color-text)')
        .text('death (height)');

      // Points: draw unborn first, then dead, then alive on top.
      const status = (p: ExtendedPair) => (p.sBirth > sweep ? 0 : aliveAt(p, sweep) ? 2 : 1);
      const ordered = [...pairs].sort((a, b) => status(a) - status(b));
      for (const p of ordered) {
        const st = status(p);
        const px = x(p.birth);
        const py = y(p.death);
        const size = p.type === 'extended' ? 120 : 70;
        const col = dimensionColors[p.dim] ?? dimensionColors[2];
        if (st === 2) {
          g.append('circle').attr('cx', px).attr('cy', py).attr('r', 11).attr('fill', 'none').style('stroke', 'var(--color-accent)').attr('stroke-width', 1.5);
        }
        g.append('path')
          .attr('d', d3.symbol().type(SHAPES[p.type]).size(size)() ?? '')
          .attr('transform', `translate(${px},${py})`)
          .attr('fill', st === 0 ? 'none' : col)
          .attr('fill-opacity', st === 1 ? 0.55 : 0.95)
          .attr('stroke', col)
          .attr('stroke-width', 1.2)
          .attr('stroke-opacity', st === 0 ? 0.35 : 1);
        if (p.type === 'extended') {
          g.append('text')
            .attr('x', px + 9)
            .attr('y', py - 7)
            .attr('font-size', 10)
            .style('fill', dimensionTextColors[p.dim] ?? dimensionTextColors[2])
            .attr('opacity', st === 0 ? 0.4 : 1)
            .text(`Ext${sub(p.dim)}`);
        }
      }
    },
    [pairs, sweep, diagS, fMin, fMax, range],
  );

  const betti = [0, 1, 2].map((k) => pairs.filter((p) => p.dim === k && aliveAt(p, sweep)).length);
  const counts = (['ordinary', 'relative', 'extended'] as ExtendedPairType[]).map((t) => [t, pairs.filter((p) => p.type === t).length] as const);
  const tableRows = [...pairs].sort(
    (a, b) => ['extended', 'ordinary', 'relative'].indexOf(a.type) - ['extended', 'ordinary', 'relative'].indexOf(b.type) || a.dim - b.dim || a.birth - b.birth,
  );

  return (
    <div ref={containerRef} className="not-prose my-8 w-full" style={{ fontFamily: 'var(--font-sans)', fontSize: '0.85rem' }}>
      <div className="mb-3 flex flex-wrap items-end gap-x-6 gap-y-2">
        <label className="flex flex-col" style={{ color: 'var(--color-text-secondary)' }}>
          <span>
            Tilt <span className="tabular-nums" style={{ color: 'var(--color-text)' }}>{tilt}°</span>
          </span>
          <input type="range" min={0} max={85} step={1} value={tilt} onChange={(e) => setTilt(Number(e.target.value))} aria-label="Torus tilt angle in degrees" className="w-44" />
        </label>
        <label className="flex flex-col" style={{ color: 'var(--color-text-secondary)' }}>
          <span>
            Ripple <span className="tabular-nums" style={{ color: 'var(--color-text)' }}>{ripple.toFixed(2)}</span>
          </span>
          <input type="range" min={0} max={0.4} step={0.01} value={ripple} onChange={(e) => setRipple(Number(e.target.value))} aria-label="Ripple amplitude of the tube radius" className="w-44" />
        </label>
        <div className="flex flex-wrap gap-2">
          {PRESETS.map((p) => (
            <button
              key={p.id}
              style={{
                ...btnStyle,
                ...(tilt === p.tilt && ripple === p.ripple ? { borderColor: 'var(--color-accent)', color: 'var(--color-accent)' } : {}),
              }}
              onClick={() => {
                setTilt(p.tilt);
                setRipple(p.ripple);
              }}
            >
              {p.label}
            </button>
          ))}
        </div>
      </div>

      <div className={wide ? 'flex items-start gap-6' : 'flex flex-col gap-4'}>
        <div>
          <svg ref={torusRef} width={panelW} height={torusH} viewBox={`0 0 ${panelW} ${torusH}`} style={{ maxWidth: '100%', display: 'block' }} role="img" aria-label="Triangulated torus colored by height, showing the current stage of the extended filtration" />
          <div className="mt-1 text-xs" style={{ color: 'var(--color-text-secondary)' }}>
            {phase === 1 ? (
              <>Sublevel phase: K<sub>t</sub> = f⁻¹(−∞, t]. Faint triangles have not entered yet.</>
            ) : (
              <>Superlevel phase: the gray region K<sup>t</sup> = f⁻¹[t, ∞) is coned off, so the homology shown is that of the pair (K, K<sup>t</sup>).</>
            )}
          </div>
        </div>
        <div>
          <svg ref={diagramRef} width={diagS} height={diagS} viewBox={`0 0 ${diagS} ${diagS}`} style={{ maxWidth: '100%', display: 'block' }} role="img" aria-label="Extended persistence diagram" />
          <div className="mt-1 flex flex-wrap gap-x-3 gap-y-1 text-xs" style={{ color: 'var(--color-text-secondary)' }}>
            <span>● ordinary</span>
            <span>■ relative</span>
            <span>◆ extended</span>
            <span>
              color: <span style={{ color: dimensionTextColors[0] }}>H₀</span> <span style={{ color: dimensionTextColors[1] }}>H₁</span>{' '}
              <span style={{ color: dimensionTextColors[2] }}>H₂</span>
            </span>
            <span>hollow = not born yet · ringed = alive</span>
          </div>
        </div>
      </div>

      <div className="mt-4 flex flex-wrap items-center gap-3">
        <button
          style={{ ...btnStyle, borderColor: 'var(--color-accent)', color: 'var(--color-accent)', minWidth: '5.5rem' }}
          onClick={() => {
            if (sweep >= 2) setSweep(0);
            setPlaying((p) => !p || sweep >= 2);
          }}
          aria-label={playing ? 'Pause sweep' : 'Play sweep'}
        >
          {playing ? '❚❚ Pause' : '▶ Sweep'}
        </button>
        <input
          type="range"
          min={0}
          max={2}
          step={0.002}
          value={sweep}
          onChange={(e) => {
            setPlaying(false);
            setSweep(Number(e.target.value));
          }}
          aria-label="Position in the extended filtration: sublevel phase then superlevel phase"
          style={{ flex: '1 1 220px' }}
        />
        <span className="tabular-nums" style={{ color: 'var(--color-text)' }}>
          {phase === 1 ? 'H(K_t)' : 'H(K, Kᵗ)'}: β₀ = {betti[0]}, β₁ = {betti[1]}, β₂ = {betti[2]}
        </span>
      </div>
      <div className="mt-1 flex justify-between text-xs" style={{ color: 'var(--color-text-secondary)' }}>
        <span>← sublevel phase: t rises from {fMin.toFixed(2)}</span>
        <span>superlevel phase: t falls from {fMax.toFixed(2)} →</span>
      </div>

      <details className="mt-3">
        <summary className="cursor-pointer text-xs" style={{ color: 'var(--color-text-secondary)' }}>
          {pairs.length} pairs: {counts.map(([t, c]) => `${c} ${t}`).join(', ')}
        </summary>
        <table className="mt-2 text-xs tabular-nums" style={{ borderCollapse: 'collapse', color: 'var(--color-text)' }}>
          <thead>
            <tr style={{ color: 'var(--color-text-secondary)' }}>
              {['pair', 'birth', 'death', '|death − birth|'].map((h) => (
                <th key={h} className="px-3 py-1 text-left font-medium">
                  {h}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {tableRows.map((p, i) => (
              <tr key={i} style={{ borderTop: '1px solid var(--color-border)' }}>
                <td className="px-3 py-1" style={{ color: dimensionTextColors[p.dim] }}>
                  {TYPE_LABEL[p.type]}
                  {sub(p.dim)}
                </td>
                <td className="px-3 py-1">{p.birth.toFixed(3)}</td>
                <td className="px-3 py-1">{p.death.toFixed(3)}</td>
                <td className="px-3 py-1">{Math.abs(p.death - p.birth).toFixed(3)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </details>
    </div>
  );
}
