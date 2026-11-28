import { useState, useMemo } from 'react';
import SimplicialComplex from './SimplicialComplex';
import PersistenceDiagram from './PersistenceDiagram';
import type { Point2D, PersistenceInterval } from './shared/types';

/**
 * Compute the persistence intervals (H0 and H1) of the Vietoris–Rips filtration
 * of a point set by the standard Z/2 boundary-matrix reduction.
 *
 * Filtration: vertices enter at 0, an edge enters at its length, and a triangle
 * enters at its longest edge (the same "pairwise distance <= epsilon" rule the
 * SimplicialComplex panel draws). Simplices are ordered by (filtration value,
 * dimension), and each column is reduced left to right: while its lowest nonzero
 * row is already the pivot of an earlier column, add that column (mod 2). A
 * reduced column j with pivot i gives the interval [f(i), f(j)) in dimension
 * dim(i); unpaired vertices and edges give essential (infinite) classes.
 * Zero-length intervals (a triangle entering with its own longest edge) are dropped.
 */
function computePersistence(points: Point2D[]): PersistenceInterval[] {
  const n = points.length;
  const dist = (i: number, j: number) => {
    const dx = points[i].x - points[j].x;
    const dy = points[i].y - points[j].y;
    return Math.sqrt(dx * dx + dy * dy);
  };

  type Simplex = { vertices: number[]; dim: number; value: number };
  const simplices: Simplex[] = [];
  for (let i = 0; i < n; i++) simplices.push({ vertices: [i], dim: 0, value: 0 });
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      simplices.push({ vertices: [i, j], dim: 1, value: dist(i, j) });
    }
  }
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      for (let k = j + 1; k < n; k++) {
        simplices.push({
          vertices: [i, j, k],
          dim: 2,
          value: Math.max(dist(i, j), dist(i, k), dist(j, k)),
        });
      }
    }
  }
  simplices.sort((a, b) => a.value - b.value || a.dim - b.dim);

  const indexOf = new Map<string, number>();
  simplices.forEach((s, t) => indexOf.set(s.vertices.join(','), t));

  // Boundary columns as sorted (ascending) lists of row indices.
  const columns: number[][] = simplices.map((s) => {
    if (s.dim === 0) return [];
    const faces = s.vertices.map((_, drop) =>
      indexOf.get(s.vertices.filter((_, m) => m !== drop).join(','))!,
    );
    return faces.sort((a, b) => a - b);
  });

  // Symmetric difference of two sorted index lists (addition mod 2).
  const addMod2 = (a: number[], b: number[]): number[] => {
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
  };

  const pivotOwner = new Map<number, number>(); // lowest row -> column that owns it
  const paired = new Set<number>();
  const intervals: PersistenceInterval[] = [];

  for (let j = 0; j < columns.length; j++) {
    let col = columns[j];
    while (col.length > 0 && pivotOwner.has(col[col.length - 1])) {
      col = addMod2(col, columns[pivotOwner.get(col[col.length - 1])!]);
    }
    columns[j] = col;
    if (col.length === 0) continue;
    const low = col[col.length - 1];
    pivotOwner.set(low, j);
    paired.add(low);
    paired.add(j);
    const birth = simplices[low].value;
    const death = simplices[j].value;
    if (death > birth) {
      intervals.push({ birth, death, dimension: simplices[low].dim });
    }
  }

  // Unpaired vertices and edges are essential classes (in a 2-skeleton, only H0
  // and H1 are tracked; an unpaired triangle would be an H2 class, ignored here).
  simplices.forEach((s, t) => {
    if (!paired.has(t) && s.dim <= 1) {
      intervals.push({ birth: s.value, death: Infinity, dimension: s.dim });
    }
  });

  return intervals;
}

// Generate a noisy circle
const defaultPoints: Point2D[] = Array.from({ length: 15 }, (_, i) => {
  const angle = (2 * Math.PI * i) / 15;
  const r = 1 + (Math.sin(i * 7) * 0.15); // deterministic "noise"
  return { x: r * Math.cos(angle), y: r * Math.sin(angle), id: `p${i}` };
});

export default function LinkedVizDemo() {
  const [epsilon, setEpsilon] = useState(0.3);
  const intervals = useMemo(() => computePersistence(defaultPoints), []);

  return (
    <div className="space-y-8">
      <SimplicialComplex
        points={defaultPoints}
        epsilon={epsilon}
        maxEpsilon={3}
        onEpsilonChange={setEpsilon}
      />
      <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
        <div>
          <h3 className="mb-2 text-sm font-medium" style={{ fontFamily: 'var(--font-sans)' }}>
            Persistence Diagram
          </h3>
          <PersistenceDiagram intervals={intervals} currentEpsilon={epsilon} mode="diagram" />
        </div>
        <div>
          <h3 className="mb-2 text-sm font-medium" style={{ fontFamily: 'var(--font-sans)' }}>
            Persistence Barcode
          </h3>
          <PersistenceDiagram intervals={intervals} currentEpsilon={epsilon} mode="barcode" />
        </div>
      </div>
    </div>
  );
}
