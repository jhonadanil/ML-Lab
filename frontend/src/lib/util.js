export const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

/** Mapa de color divergente (azul - blanco - rojo) para pesos; v en [-1, 1]. */
export function diverging(v) {
  const t = Math.max(-1, Math.min(1, v));
  if (t >= 0) return [255, Math.round(255 * (1 - t * 0.8)), Math.round(255 * (1 - t * 0.85))];
  return [Math.round(255 * (1 + t * 0.85)), Math.round(255 * (1 + t * 0.55)), 255];
}

/** Marco de un gráfico de dispersión con ejes. Devuelve funciones para pasar de datos a píxeles. */
export function frame(ctx, w, h, { xr, yr, xl = "", yl = "", pad = [44, 14, 34, 14] }) {
  const [L, T, B, Rr] = [pad[0], pad[1], pad[2], pad[3]];
  const sub = css("--sub"), surf = css("--surface");
  const X = (v) => L + ((v - xr[0]) / (xr[1] - xr[0])) * (w - L - Rr);
  const Y = (v) => h - B - ((v - yr[0]) / (yr[1] - yr[0])) * (h - T - B);
  ctx.font = "11px 'Geist Variable', system-ui"; ctx.fillStyle = sub; ctx.strokeStyle = surf; ctx.lineWidth = 1;
  const ticks = (a, b, n = 5) => { const s = (b - a) / n, mag = 10 ** Math.floor(Math.log10(s)), st = [1, 2, 5, 10].map((k) => k * mag).find((k) => k >= s); const out = []; for (let v = Math.ceil(a / st) * st; v <= b; v += st) out.push(v); return out; };
  const fmt = (v) => (Math.abs(v) >= 1000 ? v.toFixed(0) : +v.toPrecision(3)).toString();
  ctx.textAlign = "center";
  for (const v of ticks(...xr)) { ctx.beginPath(); ctx.moveTo(X(v), T); ctx.lineTo(X(v), h - B); ctx.stroke(); ctx.fillText(fmt(v), X(v), h - B + 14); }
  ctx.textAlign = "right";
  for (const v of ticks(...yr)) { ctx.beginPath(); ctx.moveTo(L, Y(v)); ctx.lineTo(w - Rr, Y(v)); ctx.stroke(); ctx.fillText(fmt(v), L - 6, Y(v) + 4); }
  ctx.textAlign = "center"; ctx.fillText(xl, (L + w - Rr) / 2, h - 4);
  ctx.save(); ctx.translate(11, (T + h - B) / 2); ctx.rotate(-Math.PI / 2); ctx.fillText(yl, 0, 0); ctx.restore();
  return { X, Y, inv: (px, py) => [xr[0] + ((px - L) / (w - L - Rr)) * (xr[1] - xr[0]), yr[0] + ((h - B - py) / (h - T - B)) * (yr[1] - yr[0])], box: [L, T, w - Rr, h - B] };
}

export const range = (arr, padFrac = 0.06) => {
  let a = Infinity, b = -Infinity;
  for (const v of arr) { if (v < a) a = v; if (v > b) b = v; }
  const p = (b - a) * padFrac || 1;
  return [a - p, b + p];
};

export function mulberry(seed = 1) {
  let s = seed >>> 0;
  return () => { s = (s + 0x6d2b79f5) >>> 0; let t = s; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}
