import { useEffect, useMemo, useState } from 'react';
import * as d3 from 'd3';
import { useD3 } from './shared/useD3';
import { useResizeObserver } from './shared/useResizeObserver';
import { dimensionColors, dimensionTextColors } from './shared/colorScales';
import { boundaryColumns, reduceWithTrace, type FilteredSimplex, type ReductionFrame } from './shared/persistent-homology';

/**
 * MatrixReductionAnimator — steps through the standard column reduction of a filtered
 * Z/2 boundary matrix. Each frame is one event: scanning a column, adding an earlier
 * column whose pivot collides with it (XOR), or settling the column as a creator
 * (zero) or destroyer (owns its low). The barcode below grows in lockstep: after
 * column j settles, the open bars are exactly the homology of the subcomplex K_j.
 */

interface Preset {
  id: string;
  name: string;
  blurb: string;
  simplices: FilteredSimplex[];
}

const ex4: FilteredSimplex[] = [
  { verts: [0], time: 0, label: 'v₀' },
  { verts: [1], time: 0, label: 'v₁' },
  { verts: [2], time: 0, label: 'v₂' },
  { verts: [0, 1], time: 1, label: 'v₀v₁' },
  { verts: [0, 2], time: 2, label: 'v₀v₂' },
  { verts: [1, 2], time: 3, label: 'v₁v₂' },
];

const PRESETS: Preset[] = [
  {
    id: 'ex4',
    name: 'Example 4: three points, 1-skeleton',
    blurb: 'The worked example above. Column v₁v₂ needs two additions before it vanishes, so the last edge creates an essential loop.',
    simplices: ex4,
  },
  {
    id: 'ex4-tri',
    name: 'Example 4 + the triangle (full Rips)',
    blurb: 'Adding the 2-simplex at ε = 3 kills the loop at the instant it is born: a zero-length H₁ bar on the diagonal.',
    simplices: [...ex4, { verts: [0, 1, 2], time: 3, label: 'v₀v₁v₂' }],
  },
  {
    id: 'square',
    name: 'Filled square with a diagonal',
    blurb: 'Two triangles fill a square in two stages. Column acd collides with abc; the sum is a nonzero cycle whose low drops to da, so the outer loop dies late.',
    simplices: [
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
    ],
  },
];

const btnStyle: React.CSSProperties = {
  padding: '0.3rem 0.75rem',
  border: '1px solid var(--color-border)',
  borderRadius: 4,
  background: 'transparent',
  color: 'var(--color-text)',
  cursor: 'pointer',
  fontSize: '0.85rem',
};

const sub = (k: number) => String(k).replace(/\d/g, (c) => '₀₁₂₃₄₅₆₇₈₉'[+c]);

interface BarState {
  dim: number;
  birth: number;
  death: number | null; // null = still open
  creator: number;
}

/** Bars implied by the frames up to and including `upTo`. */
function barsAt(frames: ReductionFrame[], upTo: number, simplices: FilteredSimplex[]): BarState[] {
  const bars = new Map<number, BarState>();
  for (let i = 0; i <= upTo; i++) {
    const ev = frames[i].event;
    if (ev.kind !== 'settle') continue;
    const s = simplices[ev.col];
    if (ev.low < 0) {
      bars.set(ev.col, { dim: s.verts.length - 1, birth: s.time, death: null, creator: ev.col });
    } else {
      const b = bars.get(ev.low);
      if (b) b.death = s.time;
    }
  }
  return [...bars.values()];
}

function narrate(frame: ReductionFrame, frames: ReductionFrame[], idx: number, simplices: FilteredSimplex[]): string {
  const ev = frame.event;
  const L = (i: number) => simplices[i].label;
  const dimOf = (i: number) => simplices[i].verts.length - 1;
  if (ev.kind === 'scan') {
    if (ev.low < 0) return `Column ${L(ev.col)} (t = ${simplices[ev.col].time}): ${dimOf(ev.col) === 0 ? 'a vertex has empty boundary' : 'the column is zero'}, so there is nothing to reduce.`;
    // Does an earlier settled column already own this pivot?
    const owner = frames
      .slice(0, idx)
      .find((f) => f.event.kind === 'settle' && f.event.low === ev.low);
    return owner
      ? `Column ${L(ev.col)} (t = ${simplices[ev.col].time}): its lowest 1 is in row ${L(ev.low)}, but column ${L(owner.event.col)} already owns that pivot. They collide, so we add.`
      : `Column ${L(ev.col)} (t = ${simplices[ev.col].time}): its lowest 1 is in row ${L(ev.low)}, and no earlier column owns that pivot.`;
  }
  if (ev.kind === 'add') {
    const flipped = ev.changedRows.map(L).join(', ');
    return `Add column ${L(ev.src)} to column ${L(ev.col)} over ℤ₂ (entrywise XOR): rows ${flipped} flip. ${
      ev.low < 0 ? 'The column is now zero.' : `The new low is row ${L(ev.low)}.`
    }`;
  }
  const s = simplices[ev.col];
  if (ev.low < 0) {
    return `${L(ev.col)} is a creator: its column reduced to zero, so its entry at t = ${s.time} gives birth to a new H${sub(dimOf(ev.col))} class.`;
  }
  const b = simplices[ev.low];
  const zero = b.time === s.time;
  return `${L(ev.col)} is a destroyer: low = ${L(ev.low)}, so it kills the H${sub(dimOf(ev.low))} class created by ${L(ev.low)}, giving the bar [${b.time}, ${s.time})${
    zero ? ', a zero-length bar that sits on the diagonal of the persistence diagram' : ''
  }.`;
}

export default function MatrixReductionAnimator() {
  const { ref: containerRef, width: containerWidth } = useResizeObserver<HTMLDivElement>();
  const [presetId, setPresetId] = useState('ex4');
  const [idx, setIdx] = useState(0);
  const [playing, setPlaying] = useState(false);

  const preset = PRESETS.find((p) => p.id === presetId)!;
  const { simplices } = preset;
  const { frames, result } = useMemo(() => reduceWithTrace(boundaryColumns(simplices)), [simplices]);
  const last = frames.length - 1;
  const frame = frames[Math.min(idx, last)];
  const done = idx >= last;

  useEffect(() => {
    if (!playing) return;
    if (idx >= last) {
      setPlaying(false);
      return;
    }
    const id = window.setTimeout(() => setIdx((i) => Math.min(i + 1, last)), frame.event.kind === 'add' ? 1400 : 900);
    return () => window.clearTimeout(id);
  }, [playing, idx, last, frame]);

  const n = simplices.length;
  const W = Math.max(280, containerWidth || 640);
  const labelW = 54;
  const cell = Math.max(18, Math.min(36, Math.floor((Math.min(W, 560) - labelW - 8) / n)));
  const headerH = 46;
  const footH = 40;
  const matW = labelW + n * cell + 8;
  const matH = headerH + n * cell + footH;

  // Which columns have settled, and with what low, as of this frame.
  const settled = useMemo(() => {
    const m = new Map<number, number>();
    for (let i = 0; i <= Math.min(idx, last); i++) {
      const ev = frames[i].event;
      if (ev.kind === 'settle') m.set(ev.col, ev.low);
    }
    return m;
  }, [frames, idx, last]);

  const matrixRef = useD3<SVGSVGElement>(
    (svg) => {
      svg.selectAll('*').remove();
      const ev = frame.event;
      const cols = frame.columns;
      const x0 = labelW;
      const y0 = headerH;
      const g = svg.append('g');

      // Column highlights.
      const shade = (j: number, color: string, op: number) =>
        g
          .append('rect')
          .attr('x', x0 + j * cell)
          .attr('y', 0)
          .attr('width', cell)
          .attr('height', headerH + n * cell + footH)
          .attr('rx', 3)
          .style('fill', color)
          .attr('opacity', op);
      shade(ev.col, 'var(--color-accent)', 0.14);
      if (ev.kind === 'add') shade(ev.src, 'var(--color-accent-secondary)', 0.18);

      // Column headers: label + time.
      simplices.forEach((s, j) => {
        const cx = x0 + j * cell + cell / 2;
        g.append('text')
          .attr('x', cx)
          .attr('y', 16)
          .attr('text-anchor', 'middle')
          .attr('font-size', s.label.length > 4 ? 9 : 11)
          .style('fill', dimensionTextColors[s.verts.length - 1])
          .style('font-weight', j === ev.col ? 700 : 500)
          .text(s.label);
        g.append('text')
          .attr('x', cx)
          .attr('y', 32)
          .attr('text-anchor', 'middle')
          .attr('font-size', 9)
          .style('fill', 'var(--color-text-secondary)')
          .text(`t=${s.time}`);
      });

      // Row labels.
      simplices.forEach((s, i) => {
        g.append('text')
          .attr('x', x0 - 6)
          .attr('y', y0 + i * cell + cell / 2 + 4)
          .attr('text-anchor', 'end')
          .attr('font-size', s.label.length > 4 ? 9 : 11)
          .style('fill', dimensionTextColors[s.verts.length - 1])
          .text(s.label);
      });

      // Grid.
      for (let i = 0; i <= n; i++) {
        g.append('line')
          .attr('x1', x0)
          .attr('x2', x0 + n * cell)
          .attr('y1', y0 + i * cell)
          .attr('y2', y0 + i * cell)
          .style('stroke', 'var(--color-border)')
          .attr('stroke-width', 0.6);
        g.append('line')
          .attr('x1', x0 + i * cell)
          .attr('x2', x0 + i * cell)
          .attr('y1', y0)
          .attr('y2', y0 + n * cell)
          .style('stroke', 'var(--color-border)')
          .attr('stroke-width', 0.6);
      }

      // Entries.
      const changed = new Set(ev.kind === 'add' ? ev.changedRows : []);
      cols.forEach((col, j) => {
        const set = new Set(col);
        for (let i = 0; i < n; i++) {
          const on = set.has(i);
          const flipped = j === ev.col && changed.has(i);
          if (!on && !flipped) continue;
          const cx = x0 + j * cell + cell / 2;
          const cy = y0 + i * cell + cell / 2;
          if (on) {
            g.append('rect')
              .attr('x', cx - cell * 0.32)
              .attr('y', cy - cell * 0.32)
              .attr('width', cell * 0.64)
              .attr('height', cell * 0.64)
              .attr('rx', 2)
              .style('fill', 'var(--color-text)')
              .attr('opacity', j === ev.col || (ev.kind === 'add' && j === ev.src) ? 0.9 : 0.55);
          }
          if (flipped) {
            g.append('rect')
              .attr('x', cx - cell * 0.42)
              .attr('y', cy - cell * 0.42)
              .attr('width', cell * 0.84)
              .attr('height', cell * 0.84)
              .attr('rx', 3)
              .attr('fill', 'none')
              .style('stroke', 'var(--color-accent-secondary)')
              .attr('stroke-width', 2)
              .attr('stroke-dasharray', '3 2');
          }
        }
      });

      // Pivot ring on the active column's low.
      const activeLow = ev.kind === 'scan' || ev.kind === 'add' || ev.kind === 'settle' ? ev.low : -1;
      if (activeLow >= 0) {
        g.append('circle')
          .attr('cx', x0 + ev.col * cell + cell / 2)
          .attr('cy', y0 + activeLow * cell + cell / 2)
          .attr('r', cell * 0.47)
          .attr('fill', 'none')
          .style('stroke', 'var(--color-accent)')
          .attr('stroke-width', 2.2);
      }

      // Footer: role of each settled column.
      g.append('text')
        .attr('x', x0 - 6)
        .attr('y', y0 + n * cell + 16)
        .attr('text-anchor', 'end')
        .attr('font-size', 9)
        .style('fill', 'var(--color-text-secondary)')
        .text('low');
      g.append('text')
        .attr('x', x0 - 6)
        .attr('y', y0 + n * cell + 32)
        .attr('text-anchor', 'end')
        .attr('font-size', 9)
        .style('fill', 'var(--color-text-secondary)')
        .text('role');
      settled.forEach((low, j) => {
        const cx = x0 + j * cell + cell / 2;
        g.append('text')
          .attr('x', cx)
          .attr('y', y0 + n * cell + 16)
          .attr('text-anchor', 'middle')
          .attr('font-size', 9)
          .style('fill', 'var(--color-text)')
          .text(low < 0 ? '—' : simplices[low].label);
        g.append('text')
          .attr('x', cx)
          .attr('y', y0 + n * cell + 32)
          .attr('text-anchor', 'middle')
          .attr('font-size', 10)
          .style('font-weight', 700)
          .style('fill', low < 0 ? dimensionTextColors[simplices[j].verts.length - 1] : 'var(--color-text-secondary)')
          .text(low < 0 ? '+' : '×');
      });
    },
    [frame, simplices, cell, n, settled],
  );

  // Barcode.
  const bars = useMemo(() => barsAt(frames, Math.min(idx, last), simplices), [frames, idx, last, simplices]);
  const tMax = Math.max(...simplices.map((s) => s.time));
  const bcW = Math.min(W, 560);
  const rowH = 16;
  const bcH = 44 + Math.max(1, bars.length) * rowH;
  const currentT = simplices[frame.event.col].time;

  const barcodeRef = useD3<SVGSVGElement>(
    (svg) => {
      svg.selectAll('*').remove();
      const left = 46;
      const right = 36;
      const x = d3.scaleLinear().domain([0, tMax + 1]).range([left, bcW - right]);
      const xInf = bcW - right + 18;
      const g = svg.append('g');
      g.append('g')
        .attr('transform', `translate(0, ${bcH - 24})`)
        .call(d3.axisBottom(x).ticks(Math.min(tMax + 1, 8)).tickFormat(d3.format('d')).tickSizeOuter(0))
        .call((a) => a.selectAll('text').attr('font-size', 10));
      g.append('text')
        .attr('x', xInf)
        .attr('y', bcH - 8)
        .attr('text-anchor', 'middle')
        .attr('font-size', 12)
        .style('fill', 'var(--color-text-secondary)')
        .text('∞');
      // Current filtration time.
      g.append('line')
        .attr('x1', x(currentT))
        .attr('x2', x(currentT))
        .attr('y1', 6)
        .attr('y2', bcH - 24)
        .style('stroke', 'var(--color-accent)')
        .attr('stroke-dasharray', '4 3')
        .attr('stroke-width', 1.2);

      const sorted = [...bars].sort((a, b) => a.dim - b.dim || a.birth - b.birth || a.creator - b.creator);
      sorted.forEach((b, i) => {
        const y = 12 + i * rowH;
        const color = dimensionColors[b.dim];
        g.append('text')
          .attr('x', left - 8)
          .attr('y', y + 4)
          .attr('text-anchor', 'end')
          .attr('font-size', 10)
          .style('fill', dimensionTextColors[b.dim])
          .text(`H${sub(b.dim)} ${simplices[b.creator].label}`);
        if (b.death !== null && b.death === b.birth) {
          g.append('circle').attr('cx', x(b.birth)).attr('cy', y).attr('r', 3.5).style('fill', color);
          g.append('text')
            .attr('x', x(b.birth) + 8)
            .attr('y', y + 4)
            .attr('font-size', 9)
            .style('fill', 'var(--color-text-secondary)')
            .text('zero length');
          return;
        }
        const open = b.death === null;
        const end = open ? (done ? xInf : x(currentT)) : x(b.death!);
        g.append('line')
          .attr('x1', x(b.birth))
          .attr('x2', end)
          .attr('y1', y)
          .attr('y2', y)
          .style('stroke', color)
          .attr('stroke-width', 6)
          .attr('stroke-linecap', 'round')
          .attr('opacity', open && !done ? 0.55 : 0.9);
        if (open && done) {
          g.append('path')
            .attr('d', `M${xInf - 2},${y - 5}L${xInf + 6},${y}L${xInf - 2},${y + 5}Z`)
            .style('fill', color);
        }
      });
      if (!bars.length) {
        g.append('text')
          .attr('x', left)
          .attr('y', 16)
          .attr('font-size', 11)
          .style('fill', 'var(--color-text-secondary)')
          .text('No classes yet.');
      }
    },
    [bars, bcW, bcH, tMax, currentT, done, simplices],
  );

  const essentials = result.essential.map((e) => simplices[e]);

  return (
    <div ref={containerRef} className="not-prose my-8 w-full" style={{ fontFamily: 'var(--font-sans)' }}>
      <div className="mb-3 flex flex-wrap items-center gap-2" style={{ fontSize: '0.85rem' }}>
        <label className="flex items-center gap-2" style={{ color: 'var(--color-text-secondary)' }}>
          Filtration
          <select
            value={presetId}
            onChange={(e) => {
              setPresetId(e.target.value);
              setIdx(0);
              setPlaying(false);
            }}
            style={{ ...btnStyle, padding: '0.3rem 0.5rem' }}
            aria-label="Choose a filtered complex"
          >
            {PRESETS.map((p) => (
              <option key={p.id} value={p.id}>
                {p.name}
              </option>
            ))}
          </select>
        </label>
      </div>
      <p className="mb-3 text-sm" style={{ color: 'var(--color-text-secondary)' }}>
        {preset.blurb}
      </p>

      <div className="flex justify-center overflow-x-auto">
        <svg
          ref={matrixRef}
          width={matW}
          height={matH}
          viewBox={`0 0 ${matW} ${matH}`}
          style={{ maxWidth: '100%', display: 'block' }}
          role="img"
          aria-label="Filtered boundary matrix during column reduction"
        />
      </div>

      <div className="mt-3 flex flex-wrap items-center justify-center gap-2" style={{ fontSize: '0.85rem' }}>
        <button style={btnStyle} onClick={() => { setPlaying(false); setIdx(0); }} aria-label="Reset to first step">
          ⟲ Reset
        </button>
        <button style={btnStyle} onClick={() => { setPlaying(false); setIdx((i) => Math.max(0, i - 1)); }} disabled={idx === 0} aria-label="Previous step">
          ◀ Back
        </button>
        <button
          style={{ ...btnStyle, borderColor: 'var(--color-accent)', color: 'var(--color-accent)', minWidth: '5.5rem' }}
          onClick={() => {
            if (done) setIdx(0);
            setPlaying((p) => !p || done);
          }}
          aria-label={playing ? 'Pause' : 'Play'}
        >
          {playing ? '❚❚ Pause' : '▶ Play'}
        </button>
        <button style={btnStyle} onClick={() => { setPlaying(false); setIdx((i) => Math.min(last, i + 1)); }} disabled={done} aria-label="Next step">
          Step ▶
        </button>
        <span className="tabular-nums" style={{ color: 'var(--color-text-secondary)' }}>
          {Math.min(idx, last) + 1} / {frames.length}
        </span>
      </div>

      <div
        className="mx-auto mt-3 rounded-md px-4 py-3 text-sm"
        style={{
          maxWidth: 560,
          minHeight: '4.2rem',
          background: 'var(--color-muted-bg)',
          border: '1px solid var(--color-muted-border)',
          color: 'var(--color-text)',
        }}
        aria-live="polite"
      >
        {narrate(frame, frames, Math.min(idx, last), simplices)}
        {done && (
          <div className="mt-2" style={{ color: 'var(--color-text-secondary)' }}>
            Reduction complete. Unpaired creators never die: {essentials.map((s) => `${s.label} (H${sub(s.verts.length - 1)}, [${s.time}, ∞))`).join(', ')}.
          </div>
        )}
      </div>

      <div className="mx-auto mt-4" style={{ maxWidth: 560 }}>
        <div className="mb-1 text-xs" style={{ color: 'var(--color-text-secondary)' }}>
          Barcode so far. Open bars are the homology of the subcomplex entered up to the dashed line.
        </div>
        <svg
          ref={barcodeRef}
          width={bcW}
          height={bcH}
          viewBox={`0 0 ${bcW} ${bcH}`}
          style={{ maxWidth: '100%', display: 'block' }}
          role="img"
          aria-label="Persistence barcode built up during reduction"
        />
      </div>
      <p className="mt-2 text-center text-xs" style={{ color: 'var(--color-text-secondary)' }}>
        <span style={{ color: 'var(--color-accent)' }}>○</span> current low ·{' '}
        <span style={{ color: 'var(--color-accent-secondary)' }}>⬚</span> entries flipped by the last addition ·{' '}
        <strong>+</strong> creator · <strong>×</strong> destroyer · labels colored by dimension (
        <span style={{ color: dimensionTextColors[0] }}>vertex</span>, <span style={{ color: dimensionTextColors[1] }}>edge</span>,{' '}
        <span style={{ color: dimensionTextColors[2] }}>triangle</span>)
      </p>
    </div>
  );
}
