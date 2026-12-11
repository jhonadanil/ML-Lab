// Algoritmos de ML escritos desde cero (sin librerías) para poder enseñarlos paso a paso.
import { mulberry } from "./util.js";

export const mean = (a) => a.reduce((s, v) => s + v, 0) / a.length;
export const std = (a) => { const m = mean(a); return Math.sqrt(mean(a.map((v) => (v - m) ** 2))) || 1; };

export function split(n, testFrac, seed) {
  const r = mulberry(seed), idx = Array.from({ length: n }, (_, i) => i);
  for (let i = n - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [idx[i], idx[j]] = [idx[j], idx[i]]; }
  const cut = Math.round(n * (1 - testFrac));
  return { train: idx.slice(0, cut), test: idx.slice(cut) };
}

/* ---------- Regresión polinómica ---------- */
// Modelo sobre x estandarizado: y = b + w1·x + w2·x² + ... (ambos ejes en z-score)
export const polyPredict = (m, x) => { let s = m.b, p = 1; for (const w of m.w) { p *= x; s += w * p; } return s; };

export function mse(m, xs, ys) { let s = 0; for (let i = 0; i < xs.length; i++) s += (polyPredict(m, xs[i]) - ys[i]) ** 2; return s / xs.length; }

export function gdStep(m, xs, ys, lr, lambda) {
  const n = xs.length, gw = m.w.map(() => 0); let gb = 0;
  for (let i = 0; i < n; i++) {
    const e = polyPredict(m, xs[i]) - ys[i]; let p = 1;
    gb += e;
    for (let k = 0; k < gw.length; k++) { p *= xs[i]; gw[k] += e * p; }
  }
  m.b -= (lr * 2 * gb) / n;
  for (let k = 0; k < gw.length; k++) m.w[k] -= lr * ((2 * gw[k]) / n + 2 * lambda * m.w[k]);
}

/** Mínimos cuadrados con ridge: resuelve (ΦᵀΦ + nλI)θ = Φᵀy con eliminación gaussiana. */
export function exactFit(xs, ys, deg, lambda) {
  const d = deg + 1, n = xs.length;
  const A = Array.from({ length: d }, () => new Array(d + 1).fill(0));
  for (let i = 0; i < n; i++) {
    const phi = [1]; for (let k = 1; k < d; k++) phi.push(phi[k - 1] * xs[i]);
    for (let r = 0; r < d; r++) { for (let c = 0; c < d; c++) A[r][c] += phi[r] * phi[c]; A[r][d] += phi[r] * ys[i]; }
  }
  for (let r = 1; r < d; r++) A[r][r] += n * lambda;
  for (let r = 0; r < d; r++) A[r][r] += 1e-9;
  for (let c = 0; c < d; c++) {
    let p = c; for (let r = c + 1; r < d; r++) if (Math.abs(A[r][c]) > Math.abs(A[p][c])) p = r;
    [A[c], A[p]] = [A[p], A[c]];
    for (let r = c + 1; r < d; r++) { const f = A[r][c] / A[c][c]; for (let k = c; k <= d; k++) A[r][k] -= f * A[c][k]; }
  }
  const t = new Array(d).fill(0);
  for (let r = d - 1; r >= 0; r--) { let s = A[r][d]; for (let c = r + 1; c < d; c++) s -= A[r][c] * t[c]; t[r] = s / A[r][r]; }
  return { b: t[0], w: t.slice(1) };
}

/* ---------- Regresión logística (2 variables) ---------- */
export const sigmoid = (z) => 1 / (1 + Math.exp(-z));
export const logitProb = (m, x, y) => sigmoid(m.b + m.w[0] * x + m.w[1] * y);

export function logitStep(m, P, ys, lr) {
  const n = P.length; let g0 = 0, g1 = 0, gb = 0, loss = 0;
  for (let i = 0; i < n; i++) {
    const p = logitProb(m, P[i][0], P[i][1]), e = p - ys[i];
    g0 += e * P[i][0]; g1 += e * P[i][1]; gb += e;
    loss -= ys[i] ? Math.log(p + 1e-9) : Math.log(1 - p + 1e-9);
  }
  m.w[0] -= (lr * g0) / n; m.w[1] -= (lr * g1) / n; m.b -= (lr * gb) / n;
  return loss / n;
}

/* ---------- K vecinos ---------- */
export function knnProb(P, ys, x, y, k) {
  const d = P.map((p, i) => [(p[0] - x) ** 2 + (p[1] - y) ** 2, i]).sort((a, b) => a[0] - b[0]).slice(0, k);
  return d.reduce((s, [, i]) => s + ys[i], 0) / k;
}

export function confusion(probs, ys, thr = 0.5) {
  let tp = 0, fp = 0, tn = 0, fn = 0;
  probs.forEach((p, i) => { const pred = p >= thr ? 1 : 0; if (pred && ys[i]) tp++; else if (pred) fp++; else if (ys[i]) fn++; else tn++; });
  return { tp, fp, tn, fn, acc: (tp + tn) / probs.length, prec: tp / (tp + fp || 1), rec: tp / (tp + fn || 1) };
}

/* ---------- K-means ---------- */
export function initCenters(P, k, seed) {
  const r = mulberry(seed), used = new Set(), c = [];
  while (c.length < k) { const i = Math.floor(r() * P.length); if (!used.has(i)) { used.add(i); c.push([...P[i]]); } }
  return c;
}
export const assign = (P, C) => P.map((p) => { let b = 0, bd = Infinity; C.forEach((c, j) => { const d = (p[0] - c[0]) ** 2 + (p[1] - c[1]) ** 2; if (d < bd) { bd = d; b = j; } }); return b; });
export const updateCenters = (P, L, C) => C.map((c, j) => { let sx = 0, sy = 0, n = 0; P.forEach((p, i) => { if (L[i] === j) { sx += p[0]; sy += p[1]; n++; } }); return n ? [sx / n, sy / n] : c; });
export const inertia = (P, L, C) => P.reduce((s, p, i) => s + (p[0] - C[L[i]][0]) ** 2 + (p[1] - C[L[i]][1]) ** 2, 0);
export function kmeans(P, k, seed) {
  let C = initCenters(P, k, seed), L = assign(P, C);
  for (let it = 0; it < 60; it++) { const N = updateCenters(P, L, C), L2 = assign(P, N); const same = L2.every((v, i) => v === L[i]); C = N; L = L2; if (same) break; }
  return { C, L, inertia: inertia(P, L, C) };
}

/* ---------- Anomalías: gaussiana multivariante (2D) ---------- */
export function gaussFit(P) {
  const mx = mean(P.map((p) => p[0])), my = mean(P.map((p) => p[1]));
  let sxx = 0, syy = 0, sxy = 0;
  for (const p of P) { sxx += (p[0] - mx) ** 2; syy += (p[1] - my) ** 2; sxy += (p[0] - mx) * (p[1] - my); }
  const n = P.length; sxx /= n; syy /= n; sxy /= n;
  const det = sxx * syy - sxy * sxy || 1e-9;
  return { mx, my, sxx, syy, sxy, det };
}
/** Distancia de Mahalanobis al cuadrado. */
export const mahal2 = (g, x, y) => { const dx = x - g.mx, dy = y - g.my; return (g.syy * dx * dx - 2 * g.sxy * dx * dy + g.sxx * dy * dy) / g.det; };
/** Puntos de la elipse mahal2 = t. */
export function ellipse(g, t, n = 90) {
  const tr = g.sxx + g.syy, disc = Math.sqrt(Math.max(0, (tr / 2) ** 2 - g.det));
  const l1 = tr / 2 + disc, l2 = Math.max(tr / 2 - disc, 1e-12);
  const th = 0.5 * Math.atan2(2 * g.sxy, g.sxx - g.syy);
  return Array.from({ length: n + 1 }, (_, i) => {
    const a = (i / n) * 2 * Math.PI, u = Math.sqrt(t * l1) * Math.cos(a), v = Math.sqrt(t * l2) * Math.sin(a);
    return [g.mx + u * Math.cos(th) - v * Math.sin(th), g.my + u * Math.sin(th) + v * Math.cos(th)];
  });
}

/* ---------- Árbol de decisión (CART, impureza de Gini) ---------- */
const gini = (n1, n) => (n ? 2 * (n1 / n) * (1 - n1 / n) : 0);
export function fitTree(P, ys, maxDepth, minLeaf = 2, idx = P.map((_, i) => i), depth = 0) {
  const n = idx.length, n1 = idx.reduce((s, i) => s + ys[i], 0);
  const leaf = { leaf: true, p: n1 / n, n };
  if (depth >= maxDepth || n < minLeaf * 2 || n1 === 0 || n1 === n) return leaf;
  let best = null;
  for (let f = 0; f < 2; f++) {
    const s = [...idx].sort((a, b) => P[a][f] - P[b][f]);
    let l1 = 0;
    for (let k = 0; k < n - 1; k++) {
      l1 += ys[s[k]];
      if (P[s[k]][f] === P[s[k + 1]][f] || k + 1 < minLeaf || n - k - 1 < minLeaf) continue;
      const nl = k + 1, g = (nl * gini(l1, nl) + (n - nl) * gini(n1 - l1, n - nl)) / n;
      if (!best || g < best.g) best = { g, f, t: (P[s[k]][f] + P[s[k + 1]][f]) / 2 };
    }
  }
  if (!best || best.g >= gini(n1, n) - 1e-9) return leaf;
  const L = idx.filter((i) => P[i][best.f] <= best.t), R = idx.filter((i) => P[i][best.f] > best.t);
  return { f: best.f, t: best.t, l: fitTree(P, ys, maxDepth, minLeaf, L, depth + 1), r: fitTree(P, ys, maxDepth, minLeaf, R, depth + 1), n };
}
export const treeProb = (node, x, y) => { while (!node.leaf) node = (node.f ? y : x) <= node.t ? node.l : node.r; return node.p; };
export const treeLeaves = (node) => (node.leaf ? 1 : treeLeaves(node.l) + treeLeaves(node.r));
