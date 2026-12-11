import { useEffect, useMemo, useState } from "react";
import Cv from "../lib/Cv.jsx";
import { css, frame, range } from "../lib/util.js";
import { Slider, Select } from "../lib/ui.jsx";
import { gaussFit, mahal2, ellipse } from "../lib/ml.js";

const NAMES = { V10: "V10", V12: "V12", V14: "V14", V17: "V17" };

export default function Anomalias({ theme }) {
  const [data, setData] = useState(null);
  const [fx, setFx] = useState("V14");
  const [fy, setFy] = useState("V17");
  const [pct, setPct] = useState(2);
  const [reveal, setReveal] = useState(true);

  useEffect(() => { fetch("./data/fraud.json").then((r) => r.json()).then(setData); }, []);

  const d = useMemo(() => {
    if (!data) return null;
    const xi = data.cols.indexOf(fx), yi = data.cols.indexOf(fy), li = data.cols.indexOf("Class");
    const P = data.rows.map((r) => [r[xi], r[yi]]), lab = data.rows.map((r) => r[li]);
    // Ajuste robusto: primero con todo, luego solo con el 95 % más central (los outliers no deben deformar la campana).
    const g0 = gaussFit(P), d0 = P.map((p) => mahal2(g0, p[0], p[1]));
    const cut = [...d0].sort((a, b) => a - b)[Math.floor(P.length * 0.95)];
    const g = gaussFit(P.filter((_, i) => d0[i] <= cut)), dist = P.map((p) => mahal2(g, p[0], p[1]));
    const sorted = [...dist].sort((a, b) => a - b);
    return { P, lab, g, dist, sorted };
  }, [data, fx, fy]);

  const t = d ? d.sorted[Math.min(d.sorted.length - 1, Math.floor(d.sorted.length * (1 - pct / 100)))] : 0;
  const stats = useMemo(() => {
    if (!d) return null;
    let tp = 0, fp = 0, fn = 0;
    d.dist.forEach((v, i) => { const flag = v > t; if (flag && d.lab[i]) tp++; else if (flag) fp++; else if (d.lab[i]) fn++; });
    return { tp, fp, fn, flagged: tp + fp, prec: tp / (tp + fp || 1), rec: tp / (tp + fn || 1), total: d.lab.reduce((a, b) => a + b, 0) };
  }, [d, t]);

  const draw = (ctx, w, h) => {
    ctx.clearRect(0, 0, w, h);
    if (!d) return;
    const red = css("--red"), blue = css("--blue"), sub = css("--overlay"), accent = css("--accent");
    const f = frame(ctx, w, h, { xr: range(d.P.map((p) => p[0])), yr: range(d.P.map((p) => p[1])), xl: fx, yl: fy });
    ctx.save(); ctx.beginPath(); ctx.rect(f.box[0], f.box[1], f.box[2] - f.box[0], f.box[3] - f.box[1]); ctx.clip();
    ctx.setLineDash([]); ctx.strokeStyle = accent; ctx.lineWidth = 2.5; ctx.beginPath();
    ellipse(d.g, t).forEach(([x, y], i) => (i ? ctx.lineTo(f.X(x), f.Y(y)) : ctx.moveTo(f.X(x), f.Y(y)))); ctx.stroke();
    ctx.fillStyle = accent; ctx.globalAlpha = 0.07; ctx.fill(); ctx.globalAlpha = 1;
    d.P.forEach((p, i) => {
      const flag = d.dist[i] > t;
      ctx.beginPath(); ctx.arc(f.X(p[0]), f.Y(p[1]), flag ? 4.5 : 2.6, 0, 7);
      ctx.fillStyle = flag ? red : sub; ctx.globalAlpha = flag ? 0.95 : 0.45; ctx.fill(); ctx.globalAlpha = 1;
      if (reveal && d.lab[i]) { ctx.beginPath(); ctx.arc(f.X(p[0]), f.Y(p[1]), 8, 0, 7); ctx.strokeStyle = blue; ctx.lineWidth = 2; ctx.stroke(); }
    });
    ctx.restore();
  };

  return (
    <>
      <h1>Detección de anomalías</h1>
      <p className="lead">
        Encontrar lo raro sin que nadie lo haya etiquetado. Aquí ajustamos una campana de Gauss a las transacciones con tarjeta y marcamos como sospechoso lo que cae lejos del centro. Después comparamos con los fraudes reales.
      </p>
      <div className="grid" style={{ gridTemplateColumns: "minmax(280px, 330px) 1fr", alignItems: "start" }}>
        <div className="grid">
          <div className="card">
            <h2>Datos · {d ? d.P.length : "…"} transacciones</h2>
            <Select label="Eje X" value={fx} set={setFx} options={Object.entries(NAMES)} />
            <Select label="Eje Y" value={fy} set={setFy} options={Object.entries(NAMES)} />
            <label className="row" style={{ fontSize: 13, marginTop: 8 }}><input type="checkbox" checked={reveal} onChange={(e) => setReveal(e.target.checked)} /> Revelar fraudes reales (aro azul)</label>
          </div>
          <div className="card">
            <h2>Detector</h2>
            <Slider label="Marcar el… %" value={pct} set={setPct} min={0.1} max={15} step={0.1} fmt={(v) => v.toFixed(1)} />
            <p className="note" style={{ marginTop: 2 }}>Se marcan como anómalas las transacciones más alejadas del centro (distancia de Mahalanobis): las que quedan fuera de la elipse. La campana se ajusta sin el 5 % más extremo para que los fraudes no la deformen.</p>
          </div>
          {stats && (
            <div className="card">
              <h2>Resultado</h2>
              <p className="stat">Marcadas: <b>{stats.flagged}</b> · fraudes reales: <b>{stats.total}</b><br />
                Fraudes cazados: <b>{stats.tp}</b> de {stats.total} (sensibilidad <b>{(stats.rec * 100).toFixed(0)} %</b>)<br />
                Falsas alarmas: <b>{stats.fp}</b> (precisión <b>{(stats.prec * 100).toFixed(0)} %</b>)</p>
              <p className="note">Hay un equilibrio: una elipse pequeña caza más fraudes pero genera más falsas alarmas. Los datos están muy desbalanceados (~2,4 % de fraude), por eso el «acierto» global engaña: decir siempre «normal» acertaría un 97,6 %.</p>
            </div>
          )}
        </div>
        <div className="card">
          <h2>Normal vs sospechoso</h2>
          <Cv w={640} h={520} draw={draw} deps={[d, t, reveal, theme]} />
          <div className="legend" style={{ marginTop: 6 }}>
            <span><i style={{ background: "var(--overlay)" }} />dentro de la elipse (normal)</span>
            <span><i style={{ background: "var(--red)" }} />marcada como anómala</span>
            <span><i style={{ background: "none", border: "2px solid var(--blue)" }} />fraude real</span>
          </div>
        </div>
      </div>
    </>
  );
}
