import { useMemo, useState } from 'react';
import * as d3 from 'd3';
import { useD3 } from './shared/useD3';
import { useResizeObserver } from './shared/useResizeObserver';
import { dimensionColors } from './shared/colorScales';
import {
  barcode,
  diagramOf,
  mulberry32,
  sampleCloud,
  scaleSpaceFeature,
  scaleSpaceGram,
  svmPrecomputed,
  svmWitness,
  vietorisRips2,
  type CloudKind,
  type DiagramPoint,
} from './shared/persistent-homology';
import { symEigJacobi } from './shared/structural-risk-minimization';

/**
 * PersistenceKernelDemo — SVM classification of H₁ persistence diagrams with the persistence
 * scale-space kernel k_σ (statistical-tda Definition 5). Two classes of small Vietoris–Rips point
 * clouds are turned into diagrams; the kernel gives a Gram matrix, a soft-margin SVM is trained on
 * it (SMO, C = 10), and held-out diagrams are classified.
 *
 * Because k_σ is a double sum over diagram points, the SVM decision function is itself a sum over
 * the points of the new diagram: f(D) = Σ_{x∈D} w(x) + b with w(x) = Σ_i α_i y_i k_σ(D_i, {x}).
 * The left panel draws that witness function w on the birth–death plane, so σ's effect on what the
 * classifier "looks at" is visible directly. A toggle swaps in the feature map Φ_σ(D) of the selected
 * diagram (Gaussians minus their mirror images), whose L² inner products are the kernel values.
 */

const N_PTS = 22;
const N_TRAIN = 12; // per class
const N_TEST = 8; // per class
const C_SVM = 10;
const GRID = 96;

const TASKS: { id: string; label: string; kinds: [CloudKind, CloudKind]; names: [string, string]; note: string }[] = [
  {
    id: 'blob',
    label: 'Circle vs. blob',
    kinds: ['circle', 'blob'],
    names: ['circle', 'blob'],
    note: 'The pipeline from the code section, scaled down: a noisy circle leaves one point far from the diagonal; a Gaussian blob leaves only short-lived loops hugging it.',
  },
  {
    id: 'two',
    label: 'One loop vs. two loops',
    kinds: ['circle', 'two-circles'],
    names: ['one loop', 'two loops'],
    note: 'Two smaller circles give two mid-persistence points instead of one far one. Both classes have real loops, so the kernel has to tell them apart by where the points sit.',
  },
];

// Class colors (not homological dimensions: every diagram here is H₁).
const CLASS_COLORS = ['#C2410C', '#1D6FA5'];
const classText = CLASS_COLORS.map((c) => `color-mix(in srgb, ${c} 62%, var(--color-text))`);

const btn: React.CSSProperties = {
  padding: '0.25rem 0.65rem',
  borderWidth: 1,
  borderStyle: 'solid',
  borderColor: 'var(--color-border)',
  borderRadius: 4,
  background: 'transparent',
  color: 'var(--color-text)',
  cursor: 'pointer',
  fontSize: '0.8rem',
};
const activeBtn: React.CSSProperties = { borderColor: 'var(--color-accent)', color: 'var(--color-accent)', fontWeight: 600 };

interface Sample {
  cloud: { x: number; y: number }[];
  dgm: DiagramPoint[];
  label: 1 | -1;
  train: boolean;
}

export default function PersistenceKernelDemo() {
  const { ref: containerRef, width: containerWidth } = useResizeObserver<HTMLDivElement>();
  const [taskId, setTaskId] = useState('blob');
  const task = TASKS.find((t) => t.id === taskId)!;
  const [logSigma, setLogSigma] = useState(-2); // σ = 0.01
  const sigma = 10 ** logSigma;
  const [noiseDisplay, setNoiseDisplay] = useState(0.1);
  const [noise, setNoise] = useState(0.1);
  const [view, setView] = useState<'witness' | 'feature'>('witness');
  const [sel, setSel] = useState(0);

  // Point clouds and diagrams: depend only on the task and the (committed) noise level.
  const samples = useMemo<Sample[]>(() => {
    const rng = mulberry32(task.id === 'blob' ? 2015 : 2016);
    const make = (cls: 0 | 1, count: number, train: boolean): Sample[] =>
      Array.from({ length: count }, () => {
        const cloud = sampleCloud(task.kinds[cls], N_PTS, task.kinds[cls] === 'blob' ? 0 : noise, rng);
        return { cloud, dgm: diagramOf(barcode(vietorisRips2(cloud)), 1), label: cls === 0 ? 1 : -1, train };
      });
    return [...make(0, N_TRAIN, true), ...make(1, N_TRAIN, true), ...make(0, N_TEST, false), ...make(1, N_TEST, false)];
  }, [task, noise]);

  // Kernel, SVM, kernel PCA: cheap enough to follow the σ slider live.
  const fit = useMemo(() => {
    const n = samples.length;
    const nTr = 2 * N_TRAIN;
    const Kraw = scaleSpaceGram(
      samples.map((s) => s.dgm),
      sigma,
    );
    // One global rescaling (mean training self-similarity) is equivalent to rescaling C; it keeps
    // the same C meaningful across σ, where the 1/(8πσ) prefactor varies by two orders of magnitude.
    let scale = 0;
    for (let i = 0; i < nTr; i++) scale += Kraw[i][i];
    scale = scale / nTr || 1;
    const K = Kraw.map((row) => row.map((v) => v / scale));
    const yTr = samples.slice(0, nTr).map((s) => s.label);
    const model = svmPrecomputed(
      K.slice(0, nTr).map((row) => row.slice(0, nTr)),
      yTr,
      C_SVM,
    );
    const decision = samples.map((_, i) => {
      let acc = model.bias;
      for (let j = 0; j < nTr; j++) if (model.alpha[j] > 0) acc += model.alpha[j] * yTr[j] * K[j][i];
      return acc;
    });
    const correct = samples.map((s, i) => Math.sign(decision[i]) === s.label);
    const trainAcc = correct.slice(0, nTr).filter(Boolean).length;
    const testAcc = correct.slice(nTr).filter(Boolean).length;
    const nSV = model.alpha.filter((a) => a > 1e-9).length;

    // Cosine-normalized Gram for display (empty diagrams are the zero vector: similarity 0).
    const cos = K.map((row, i) => row.map((v, j) => (i === j ? (K[i][i] > 0 ? 1 : 0) : K[i][i] > 0 && K[j][j] > 0 ? v / Math.sqrt(K[i][i] * K[j][j]) : 0)));

    // Kernel PCA on all diagrams (unsupervised): double-center, top two eigenpairs.
    const rowMean = K.map((r) => d3.mean(r) ?? 0);
    const all = d3.mean(rowMean) ?? 0;
    const Kc = new Float64Array(n * n);
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) Kc[i * n + j] = K[i][j] - rowMean[i] - rowMean[j] + all;
    const { values, vectors } = symEigJacobi(Kc, n);
    const order = Array.from(values.keys()).sort((a, b) => values[b] - values[a]);
    const pcs = [0, 1].map((r) => {
      const c = order[r];
      const lam = Math.max(0, values[c]);
      const coords = samples.map((_, i) => Math.sqrt(lam) * vectors[i * n + c]);
      // Fix the sign so the first class sits on the positive side (stable orientation across σ).
      const m = d3.mean(coords.slice(0, N_TRAIN)) ?? 0;
      return { coords: m < 0 ? coords.map((v) => -v) : coords, lam };
    });
    const totalVar = values.reduce((a, v) => a + Math.max(0, v), 0) || 1;
    return { K, scale, model, yTr, decision, correct, trainAcc, testAcc, nSV, cos, pcs, varShare: [pcs[0].lam / totalVar, pcs[1].lam / totalVar] };
  }, [samples, sigma]);

  const selIdx = Math.min(sel, samples.length - 1);
  const selected = samples[selIdx];
  const nTr = 2 * N_TRAIN;

  const W = Math.max(280, containerWidth || 680);
  const wide = W >= 640;
  const planeS = wide ? Math.min(380, Math.floor(W * 0.56)) : Math.min(W, 380);
  const sideW = wide ? W - planeS - 24 : W;
  const thumbS = wide ? Math.min(170, sideW) : Math.min(170, W);
  const halfS = wide ? Math.floor((W - 24) / 2) : Math.min(W, 360);

  const dMax = useMemo(() => Math.max(1.9, d3.max(samples, (s) => d3.max(s.dgm, (p) => p.death) ?? 0) ?? 0) * 1.04, [samples]);

  // ---- Panel A: birth–death plane with witness function or feature map ----
  const planeRef = useD3<SVGSVGElement>(
    (svg) => {
      svg.selectAll('*').remove();
      const m = { top: 10, right: 10, bottom: 36, left: 42 };
      const x = d3.scaleLinear().domain([0, dMax]).range([m.left, planeS - m.right]);
      const y = d3.scaleLinear().domain([0, dMax]).range([planeS - m.bottom, m.top]);
      const g = svg.append('g');
      g.append('rect')
        .attr('x', m.left)
        .attr('y', m.top)
        .attr('width', planeS - m.left - m.right)
        .attr('height', planeS - m.top - m.bottom)
        .style('fill', 'var(--color-muted-bg)');

      // Heatmap over the region above the diagonal, painted into a canvas and embedded as one
      // smoothly-interpolated image (transparent where the value is ~0, so the theme shows through).
      const h = dMax / GRID;
      const trainD = samples.slice(0, nTr).map((s) => s.dgm);
      const vals = new Float64Array(GRID * GRID); // row r = death from the top, column c = birth
      for (let r = 0; r < GRID; r++)
        for (let c = 0; c < GRID; c++) {
          const b = (c + 0.5) * h;
          const d = dMax - (r + 0.5) * h;
          if (d <= b) continue;
          vals[r * GRID + c] = view === 'witness' ? svmWitness(trainD, fit.yTr, fit.model, sigma, b, d) / fit.scale : scaleSpaceFeature(selected.dgm, sigma, b, d);
        }
      let vmax = 0;
      for (const v of vals) vmax = Math.max(vmax, Math.abs(v));
      vmax = vmax || 1;
      const canvas = document.createElement('canvas');
      canvas.width = GRID;
      canvas.height = GRID;
      const ctx = canvas.getContext('2d');
      if (ctx) {
        const img = ctx.createImageData(GRID, GRID);
        const pos = d3.rgb(view === 'feature' ? dimensionColors[1] : CLASS_COLORS[0]);
        const neg = d3.rgb(CLASS_COLORS[1]);
        for (let k = 0; k < GRID * GRID; k++) {
          const v = vals[k];
          const col = v >= 0 ? pos : neg;
          img.data[4 * k] = col.r;
          img.data[4 * k + 1] = col.g;
          img.data[4 * k + 2] = col.b;
          img.data[4 * k + 3] = Math.round(255 * 0.85 * Math.sqrt(Math.abs(v) / vmax));
        }
        ctx.putImageData(img, 0, 0);
        g.append('image')
          .attr('href', canvas.toDataURL())
          .attr('x', x(0))
          .attr('y', y(dMax))
          .attr('width', x(dMax) - x(0))
          .attr('height', y(0) - y(dMax))
          .attr('preserveAspectRatio', 'none');
      }

      // Region below the diagonal is not part of the plane (death ≥ birth).
      g.append('path')
        .attr('d', `M${x(0)},${y(0)}L${x(dMax)},${y(0)}L${x(dMax)},${y(dMax)}Z`)
        .style('fill', 'var(--color-bg)')
        .attr('opacity', 0.55);
      g.append('line').attr('x1', x(0)).attr('y1', y(0)).attr('x2', x(dMax)).attr('y2', y(dMax)).style('stroke', 'var(--color-text-secondary)').attr('stroke-width', 1).attr('stroke-dasharray', '4 3');

      // Training diagrams, faint; selected diagram, emphasized.
      samples.slice(0, nTr).forEach((s, i) => {
        if (i === selIdx) return;
        s.dgm.forEach((p) =>
          g.append('circle').attr('cx', x(p.birth)).attr('cy', y(p.death)).attr('r', 2.4).attr('fill', CLASS_COLORS[s.label === 1 ? 0 : 1]).attr('opacity', 0.45),
        );
      });
      selected.dgm.forEach((p) => {
        g.append('circle')
          .attr('cx', x(p.birth))
          .attr('cy', y(p.death))
          .attr('r', 5.5)
          .attr('fill', CLASS_COLORS[selected.label === 1 ? 0 : 1])
          .style('stroke', 'var(--color-text)')
          .attr('stroke-width', 1.6);
        // The mirror point p̄ that the kernel subtracts.
        if (view === 'feature')
          g.append('circle').attr('cx', x(p.death)).attr('cy', y(p.birth)).attr('r', 4).attr('fill', 'none').style('stroke', 'var(--color-text-secondary)').attr('stroke-width', 1.2).attr('stroke-dasharray', '2 2');
      });

      g.append('g')
        .attr('transform', `translate(0, ${planeS - m.bottom})`)
        .call(d3.axisBottom(x).ticks(5).tickSizeOuter(0))
        .call((a) => a.selectAll('text').attr('font-size', 10));
      g.append('g')
        .attr('transform', `translate(${m.left}, 0)`)
        .call(d3.axisLeft(y).ticks(5).tickSizeOuter(0))
        .call((a) => a.selectAll('text').attr('font-size', 10));
      g.append('text').attr('x', (m.left + planeS - m.right) / 2).attr('y', planeS - 4).attr('text-anchor', 'middle').attr('font-size', 11).style('fill', 'var(--color-text)').text('birth');
      g.append('text')
        .attr('transform', `translate(11, ${(m.top + planeS - m.bottom) / 2}) rotate(-90)`)
        .attr('text-anchor', 'middle')
        .attr('font-size', 11)
        .style('fill', 'var(--color-text)')
        .text('death');
      g.append('text')
        .attr('x', m.left + 8)
        .attr('y', m.top + 14)
        .attr('font-size', 11)
        .attr('font-weight', 600)
        .style('fill', 'var(--color-text)')
        .text(view === 'witness' ? 'SVM witness w(x)' : `Feature map Φσ(D${selIdx + 1})`);
    },
    [samples, fit, sigma, view, selIdx, selected, planeS, dMax],
  );

  // ---- Selected point cloud ----
  const thumbRef = useD3<SVGSVGElement>(
    (svg) => {
      svg.selectAll('*').remove();
      const pad = 10;
      const ext = 1.9;
      const sc = d3.scaleLinear().domain([-ext, ext]).range([pad, thumbS - pad]);
      const sy = d3.scaleLinear().domain([-ext, ext]).range([thumbS - pad, pad]);
      svg.append('rect').attr('width', thumbS).attr('height', thumbS).attr('rx', 6).style('fill', 'var(--color-muted-bg)').style('stroke', 'var(--color-muted-border)');
      selected.cloud.forEach((p) =>
        svg
          .append('circle')
          .attr('cx', sc(Math.max(-ext, Math.min(ext, p.x))))
          .attr('cy', sy(Math.max(-ext, Math.min(ext, p.y))))
          .attr('r', 3.2)
          .attr('fill', CLASS_COLORS[selected.label === 1 ? 0 : 1]),
      );
    },
    [selected, thumbS],
  );

  // ---- Panel B: Gram matrix ----
  const gramRef = useD3<SVGSVGElement>(
    (svg) => {
      svg.selectAll('*').remove();
      const n = samples.length;
      const m = { top: 22, right: 6, bottom: 6, left: 22 };
      const cell = (halfS - m.left - m.right) / n;
      const g = svg.append('g');
      for (let i = 0; i < n; i++)
        for (let j = 0; j < n; j++) {
          const v = fit.cos[i][j];
          if (v <= 0.005) continue;
          g.append('rect')
            .attr('x', m.left + j * cell)
            .attr('y', m.top + i * cell)
            .attr('width', cell + 0.3)
            .attr('height', cell + 0.3)
            .style('fill', 'var(--color-text)')
            .attr('fill-opacity', 0.9 * v);
        }
      const side = n * cell;
      g.append('rect').attr('x', m.left).attr('y', m.top).attr('width', side).attr('height', side).attr('fill', 'none').style('stroke', 'var(--color-border)');
      // Block boundaries: train A | train B | test A | test B.
      [N_TRAIN, nTr, nTr + N_TEST].forEach((k) => {
        const strong = k === nTr;
        g.append('line').attr('x1', m.left + k * cell).attr('x2', m.left + k * cell).attr('y1', m.top).attr('y2', m.top + side).style('stroke', 'var(--color-text-secondary)').attr('stroke-width', strong ? 1.4 : 0.7);
        g.append('line').attr('y1', m.top + k * cell).attr('y2', m.top + k * cell).attr('x1', m.left).attr('x2', m.left + side).style('stroke', 'var(--color-text-secondary)').attr('stroke-width', strong ? 1.4 : 0.7);
      });
      // Class strips along the edges.
      samples.forEach((s, i) => {
        const col = CLASS_COLORS[s.label === 1 ? 0 : 1];
        g.append('rect').attr('x', m.left + i * cell).attr('y', m.top - 7).attr('width', cell + 0.3).attr('height', 5).attr('fill', col).attr('opacity', s.train ? 1 : 0.45);
        g.append('rect').attr('x', m.left - 7).attr('y', m.top + i * cell).attr('width', 5).attr('height', cell + 0.3).attr('fill', col).attr('opacity', s.train ? 1 : 0.45);
      });
      g.append('text').attr('x', m.left + (nTr * cell) / 2).attr('y', 11).attr('text-anchor', 'middle').attr('font-size', 10).style('fill', 'var(--color-text-secondary)').text('train');
      g.append('text').attr('x', m.left + ((nTr + n) * cell) / 2).attr('y', 11).attr('text-anchor', 'middle').attr('font-size', 10).style('fill', 'var(--color-text-secondary)').text('test');
      // Selection cross-hair.
      g.append('rect').attr('x', m.left).attr('y', m.top + selIdx * cell).attr('width', side).attr('height', cell).attr('fill', 'none').style('stroke', 'var(--color-accent)').attr('stroke-width', 1.5);
      g.append('rect').attr('x', m.left + selIdx * cell).attr('y', m.top).attr('width', cell).attr('height', side).attr('fill', 'none').style('stroke', 'var(--color-accent)').attr('stroke-width', 1.5);
      g.append('rect')
        .attr('x', m.left)
        .attr('y', m.top)
        .attr('width', side)
        .attr('height', side)
        .attr('fill', 'transparent')
        .style('cursor', 'pointer')
        .on('click', (ev: MouseEvent) => {
          const [, py] = d3.pointer(ev, svg.node());
          const i = Math.floor((py - m.top) / cell);
          if (i >= 0 && i < n) setSel(i);
        });
    },
    [samples, fit, selIdx, halfS],
  );

  // ---- Panel C: kernel PCA embedding ----
  const pcaRef = useD3<SVGSVGElement>(
    (svg) => {
      svg.selectAll('*').remove();
      const m = { top: 10, right: 10, bottom: 26, left: 20 };
      const [p1, p2] = fit.pcs.map((p) => p.coords);
      const ext = (arr: number[]) => {
        const [lo, hi] = d3.extent(arr) as [number, number];
        const pad = (hi - lo || 1) * 0.12;
        return [lo - pad, hi + pad] as [number, number];
      };
      const x = d3.scaleLinear().domain(ext(p1)).range([m.left, halfS - m.right]);
      const y = d3.scaleLinear().domain(ext(p2)).range([halfS - m.bottom, m.top]);
      const g = svg.append('g');
      g.append('rect').attr('x', m.left).attr('y', m.top).attr('width', halfS - m.left - m.right).attr('height', halfS - m.top - m.bottom).style('fill', 'var(--color-muted-bg)');
      samples.forEach((s, i) => {
        const col = CLASS_COLORS[s.label === 1 ? 0 : 1];
        const cx = x(p1[i]);
        const cy = y(p2[i]);
        const sv = s.train && fit.model.alpha[i] > 1e-9;
        if (sv) g.append('circle').attr('cx', cx).attr('cy', cy).attr('r', 9).attr('fill', 'none').style('stroke', 'var(--color-text-secondary)').attr('stroke-width', 1);
        const mark = s.train
          ? g.append('circle').attr('cx', cx).attr('cy', cy).attr('r', 5).attr('fill', col)
          : g.append('circle').attr('cx', cx).attr('cy', cy).attr('r', 4.5).style('fill', 'var(--color-bg)').attr('stroke', col).attr('stroke-width', 2);
        mark.style('cursor', 'pointer').on('click', () => setSel(i));
        if (!fit.correct[i])
          g.append('path')
            .attr('d', `M${cx - 4},${cy - 4}L${cx + 4},${cy + 4}M${cx - 4},${cy + 4}L${cx + 4},${cy - 4}`)
            .style('stroke', 'var(--color-text)')
            .attr('stroke-width', 1.6)
            .style('pointer-events', 'none');
        if (i === selIdx) g.append('circle').attr('cx', cx).attr('cy', cy).attr('r', 12).attr('fill', 'none').style('stroke', 'var(--color-accent)').attr('stroke-width', 2).style('pointer-events', 'none');
      });
      g.append('text')
        .attr('x', (m.left + halfS - m.right) / 2)
        .attr('y', halfS - 10)
        .attr('text-anchor', 'middle')
        .attr('font-size', 11)
        .style('fill', 'var(--color-text)')
        .text(`kernel PC 1 (${(100 * fit.varShare[0]).toFixed(0)}% of variance)`);
      g.append('text')
        .attr('transform', `translate(13, ${(m.top + halfS - m.bottom) / 2}) rotate(-90)`)
        .attr('text-anchor', 'middle')
        .attr('font-size', 11)
        .style('fill', 'var(--color-text)')
        .text(`kernel PC 2 (${(100 * fit.varShare[1]).toFixed(0)}%)`);
    },
    [samples, fit, selIdx, halfS],
  );

  const f = fit.decision[selIdx];
  const pred = f >= 0 ? 0 : 1;
  const trueCls = selected.label === 1 ? 0 : 1;
  const nTest = 2 * N_TEST;
  const persist = selected.dgm.map((p) => p.death - p.birth).sort((a, b) => b - a);

  const commitNoise = () => setNoise(noiseDisplay);

  return (
    <div ref={containerRef} className="not-prose my-8 w-full" style={{ fontFamily: 'var(--font-sans)', fontSize: '0.85rem' }}>
      <div className="mb-2 flex flex-wrap items-center gap-2">
        <span style={{ color: 'var(--color-text-secondary)' }}>Task</span>
        {TASKS.map((t) => (
          <button
            key={t.id}
            style={{ ...btn, ...(t.id === taskId ? activeBtn : {}) }}
            onClick={() => {
              setTaskId(t.id);
              setSel(0);
            }}
          >
            {t.label}
          </button>
        ))}
        <span className="ml-2" style={{ color: 'var(--color-text-secondary)' }}>
          Background
        </span>
        <button style={{ ...btn, ...(view === 'witness' ? activeBtn : {}) }} onClick={() => setView('witness')}>
          SVM witness
        </button>
        <button style={{ ...btn, ...(view === 'feature' ? activeBtn : {}) }} onClick={() => setView('feature')}>
          Feature map of selected
        </button>
      </div>
      <p className="mb-3 text-xs" style={{ color: 'var(--color-text-secondary)' }}>
        {task.note}
      </p>

      <div className="mb-3 grid gap-x-6 gap-y-2" style={{ gridTemplateColumns: wide ? '1fr 1fr' : '1fr' }}>
        <label className="flex flex-col">
          <span className="tabular-nums">
            Scale σ = <strong>{sigma < 0.01 ? sigma.toFixed(4) : sigma.toFixed(3)}</strong>{' '}
            <span style={{ color: 'var(--color-text-secondary)' }}>(kernel width 2√σ ≈ {(2 * Math.sqrt(sigma)).toFixed(2)})</span>
          </span>
          <input type="range" min={-3.3} max={-0.7} step={0.02} value={logSigma} onChange={(e) => setLogSigma(Number(e.target.value))} aria-label="Kernel scale sigma (log scale)" />
        </label>
        <label className="flex flex-col">
          <span className="tabular-nums">
            Circle noise = <strong>{noiseDisplay.toFixed(2)}</strong> <span style={{ color: 'var(--color-text-secondary)' }}>(resamples on release)</span>
          </span>
          <input
            type="range"
            min={0}
            max={0.3}
            step={0.01}
            value={noiseDisplay}
            onChange={(e) => setNoiseDisplay(Number(e.target.value))}
            onMouseUp={commitNoise}
            onTouchEnd={commitNoise}
            onKeyUp={commitNoise}
            aria-label="Noise standard deviation of the circle samples"
          />
        </label>
      </div>

      <div className={wide ? 'flex items-start gap-6' : 'flex flex-col gap-4'}>
        <svg
          ref={planeRef}
          width={planeS}
          height={planeS}
          viewBox={`0 0 ${planeS} ${planeS}`}
          style={{ maxWidth: '100%', display: 'block' }}
          role="img"
          aria-label={view === 'witness' ? 'SVM witness function on the birth–death plane' : 'Scale-space feature map of the selected diagram'}
        />
        <div style={{ flex: 1, minWidth: 0 }}>
          <div className="mb-1 flex items-center gap-2">
            <button style={btn} onClick={() => setSel((selIdx + samples.length - 1) % samples.length)} aria-label="Previous diagram">
              ‹
            </button>
            <span className="tabular-nums">
              <strong>D{selIdx + 1}</strong> · {selected.train ? 'train' : 'test'} ·{' '}
              <strong style={{ color: classText[trueCls] }}>{task.names[trueCls]}</strong>
            </span>
            <button style={btn} onClick={() => setSel((selIdx + 1) % samples.length)} aria-label="Next diagram">
              ›
            </button>
          </div>
          <svg ref={thumbRef} width={thumbS} height={thumbS} viewBox={`0 0 ${thumbS} ${thumbS}`} style={{ maxWidth: '100%', display: 'block' }} role="img" aria-label="Point cloud of the selected sample" />
          <p className="mt-2 text-xs tabular-nums" style={{ color: 'var(--color-text-secondary)' }}>
            {selected.dgm.length} H₁ point{selected.dgm.length === 1 ? '' : 's'}
            {persist.length > 0 && `; persistence ${persist.slice(0, 3).map((v) => v.toFixed(2)).join(', ')}${persist.length > 3 ? ', …' : ''}`}
          </p>
          <p className="mt-1 tabular-nums">
            f(D{selIdx + 1}) = Σ w(x) + b = <strong>{f.toFixed(2)}</strong> →{' '}
            <strong style={{ color: classText[pred] }}>{task.names[pred]}</strong> {pred === trueCls ? '✓' : '✗'}
          </p>
          <p className="mt-2 tabular-nums">
            Train {fit.trainAcc}/{nTr} · <strong>Test {fit.testAcc}/{nTest}</strong> · {fit.nSV} support vectors
          </p>
          <p className="mt-1 text-xs" style={{ color: 'var(--color-text-secondary)' }}>
            <span style={{ color: classText[0], fontWeight: 600 }}>■ {task.names[0]}</span> &nbsp;
            <span style={{ color: classText[1], fontWeight: 600 }}>■ {task.names[1]}</span> &nbsp; filled = train, hollow = test, ring = support vector, × = misclassified
          </p>
        </div>
      </div>

      <div className={wide ? 'mt-4 flex items-start gap-6' : 'mt-4 flex flex-col gap-4'}>
        <div>
          <p className="mb-1 text-xs" style={{ color: 'var(--color-text-secondary)' }}>
            Gram matrix, cosine-normalized k(Dᵢ, Dⱼ)/√(k(Dᵢ, Dᵢ) k(Dⱼ, Dⱼ)) — click a row
          </p>
          <svg ref={gramRef} width={halfS} height={halfS} viewBox={`0 0 ${halfS} ${halfS}`} style={{ maxWidth: '100%', display: 'block' }} role="img" aria-label="Gram matrix of the persistence scale-space kernel" />
        </div>
        <div>
          <p className="mb-1 text-xs" style={{ color: 'var(--color-text-secondary)' }}>
            Kernel PCA embedding of all {samples.length} diagrams — click a point
          </p>
          <svg ref={pcaRef} width={halfS} height={halfS} viewBox={`0 0 ${halfS} ${halfS}`} style={{ maxWidth: '100%', display: 'block' }} role="img" aria-label="Kernel principal component embedding of the diagrams" />
        </div>
      </div>
      <p className="mt-2 text-xs" style={{ color: 'var(--color-text-secondary)' }}>
        Because k<sub>σ</sub> sums over pairs of points, the trained SVM scores a new diagram by adding up one function over its points: f(D) = Σ<sub>x∈D</sub> w(x) + b with w(x) = Σᵢ αᵢyᵢ k<sub>σ</sub>(Dᵢ, {'{x}'}). Orange regions of
        the witness push a diagram toward “{task.names[0]}”, blue toward “{task.names[1]}”; it fades to zero at the diagonal, so short-lived features barely vote. Small σ makes w spiky (each support
        vector&apos;s points become islands, and many diagrams become support vectors); large σ smears it until position stops mattering.
      </p>
    </div>
  );
}
