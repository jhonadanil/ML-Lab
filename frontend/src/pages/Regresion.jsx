import { useEffect, useMemo, useRef, useState } from "react";
import Cv from "../lib/Cv.jsx";
import { css, frame, range } from "../lib/util.js";
import { Slider, Select } from "../lib/ui.jsx";
import useLoop from "../lib/useLoop.js";
import { mean, std, split, gdStep, exactFit, mse, polyPredict } from "../lib/ml.js";

const NAMES = { CRIM: "Criminalidad", NOX: "Contaminación (NOX)", RM: "Habitaciones por vivienda", AGE: "Antigüedad (%)", DIS: "Distancia a empleo", TAX: "Impuesto", PTRATIO: "Alumnos por profesor", LSTAT: "% población de bajos ingresos" };

export default function Regresion({ theme }) {
  const [data, setData] = useState(null);
  const [feat, setFeat] = useState("RM");
  const [deg, setDeg] = useState(1);
  const [lr, setLr] = useState(0.05);
  const [lambda, setLambda] = useState(0);
  const [resid, setResid] = useState(false);
  const [running, setRunning] = useState(false);
  const [tick, setTick] = useState(0);
  const [probe, setProbe] = useState(null);
  const model = useRef({ b: 0, w: [0] });
  const hist = useRef({ tr: [], te: [] });

  useEffect(() => { fetch("./data/boston.json").then((r) => r.json()).then(setData); }, []);

  const d = useMemo(() => {
    if (!data) return null;
    const fi = data.cols.indexOf(feat), yi = data.cols.length - 1;
    const x = data.rows.map((r) => r[fi]), y = data.rows.map((r) => r[yi]);
    const sx = { m: mean(x), s: std(x) }, sy = { m: mean(y), s: std(y) };
    const z = x.map((v) => (v - sx.m) / sx.s), zy = y.map((v) => (v - sy.m) / sy.s);
    const sp = split(x.length, 0.3, 4);
    return { x, y, z, zy, sx, sy, tr: sp.train, te: sp.test, trZ: sp.train.map((i) => z[i]), trY: sp.train.map((i) => zy[i]), teZ: sp.test.map((i) => z[i]), teY: sp.test.map((i) => zy[i]) };
  }, [data, feat]);

  const reset = () => { model.current = { b: 0, w: Array(deg).fill(0) }; hist.current = { tr: [], te: [] }; setRunning(false); setTick((t) => t + 1); };
  useEffect(() => { reset(); }, [feat, deg, lambda, data]);

  const record = () => { hist.current.tr.push(mse(model.current, d.trZ, d.trY)); hist.current.te.push(mse(model.current, d.teZ, d.teY)); };
  const step = (n) => { for (let i = 0; i < n; i++) { gdStep(model.current, d.trZ, d.trY, lr, lambda); record(); } setTick((t) => t + 1); };
  useLoop(running && !!d, () => step(3));
  const solve = () => { model.current = exactFit(d.trZ, d.trY, deg, lambda); record(); setRunning(false); setTick((t) => t + 1); };

  const m = model.current;
  const diverged = d && !Number.isFinite(mse(m, d.trZ, d.trY));
  const trE = d && !diverged ? mse(m, d.trZ, d.trY) * d.sy.s ** 2 : NaN;
  const teE = d && !diverged ? mse(m, d.teZ, d.teY) * d.sy.s ** 2 : NaN;
  const r2 = d && !diverged ? 1 - mse(m, d.teZ, d.teY) : NaN; // y está en z-score: R² = 1 - MSE/Var
  const toY = (z) => z * d.sy.s + d.sy.m;

  const drawMain = (ctx, w, h) => {
    ctx.clearRect(0, 0, w, h);
    if (!d) return;
    const blue = css("--blue"), red = css("--red"), accent = css("--accent"), base = css("--base"), sub = css("--sub");
    const f = frame(ctx, w, h, { xr: range(d.x), yr: [0, 52], xl: NAMES[feat], yl: "Precio mediano ($ miles)" });
    const pred = (x) => toY(polyPredict(m, (x - d.sx.m) / d.sx.s));
    if (resid && !diverged) { ctx.strokeStyle = red; ctx.globalAlpha = 0.45; d.tr.forEach((i) => { ctx.beginPath(); ctx.moveTo(f.X(d.x[i]), f.Y(d.y[i])); ctx.lineTo(f.X(d.x[i]), f.Y(Math.max(0, Math.min(52, pred(d.x[i]))))); ctx.stroke(); }); ctx.globalAlpha = 1; }
    d.tr.forEach((i) => { ctx.beginPath(); ctx.arc(f.X(d.x[i]), f.Y(d.y[i]), 3.2, 0, 7); ctx.fillStyle = blue; ctx.globalAlpha = 0.75; ctx.fill(); ctx.globalAlpha = 1; });
    d.te.forEach((i) => { ctx.beginPath(); ctx.arc(f.X(d.x[i]), f.Y(d.y[i]), 3.4, 0, 7); ctx.fillStyle = base; ctx.fill(); ctx.strokeStyle = red; ctx.lineWidth = 1.5; ctx.stroke(); });
    if (!diverged) {
      ctx.save(); ctx.beginPath(); ctx.rect(...f.box.slice(0, 2), f.box[2] - f.box[0], f.box[3] - f.box[1]); ctx.clip();
      ctx.strokeStyle = accent; ctx.lineWidth = 3; ctx.beginPath();
      const [a, b] = range(d.x);
      for (let k = 0; k <= 120; k++) { const x = a + ((b - a) * k) / 120, y = pred(x); k ? ctx.lineTo(f.X(x), f.Y(y)) : ctx.moveTo(f.X(x), f.Y(y)); }
      ctx.stroke(); ctx.restore();
      if (probe !== null) {
        const y = pred(probe); ctx.setLineDash([4, 4]); ctx.strokeStyle = sub; ctx.lineWidth = 1;
        ctx.beginPath(); ctx.moveTo(f.X(probe), f.box[3]); ctx.lineTo(f.X(probe), f.Y(y)); ctx.lineTo(f.box[0], f.Y(y)); ctx.stroke(); ctx.setLineDash([]);
        ctx.beginPath(); ctx.arc(f.X(probe), f.Y(y), 6, 0, 7); ctx.fillStyle = accent; ctx.fill();
        ctx.fillStyle = css("--text"); ctx.font = "bold 12px 'Geist Variable', system-ui"; ctx.textAlign = "left"; ctx.fillText(`${NAMES[feat].split(" ")[0]} ${probe.toFixed(2)} → $${y.toFixed(1)}k`, Math.min(f.X(probe) + 10, w - 170), Math.max(f.Y(y) - 10, 20));
      }
    } else { ctx.fillStyle = red; ctx.font = "13px 'Geist Variable', system-ui"; ctx.textAlign = "center"; ctx.fillText("El entrenamiento ha divergido: baja la tasa de aprendizaje", w / 2, h / 2); }
  };

  const drawLoss = (ctx, w, h) => {
    ctx.clearRect(0, 0, w, h);
    const { tr, te } = hist.current;
    const sub = css("--sub"), blue = css("--blue"), red = css("--red");
    ctx.strokeStyle = css("--surface"); ctx.strokeRect(0.5, 0.5, w - 1, h - 1);
    ctx.fillStyle = sub; ctx.font = "11px 'Geist Variable', system-ui"; ctx.textAlign = "left";
    if (tr.length < 2) { ctx.fillText("Pulsa «Entrenar» para ver el error bajar", 12, h / 2); return; }
    const cap = Math.min(2, Math.max(...tr.slice(0, 5), 0.5));
    const line = (a, c) => { ctx.strokeStyle = c; ctx.lineWidth = 2; ctx.beginPath(); a.forEach((v, i) => { const x = 4 + (i / (a.length - 1)) * (w - 8), y = h - 6 - (Math.min(v, cap) / cap) * (h - 14); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); }); ctx.stroke(); };
    line(tr, blue); line(te, red);
    ctx.fillStyle = blue; ctx.fillText("error entrenamiento", 8, 14); ctx.fillStyle = red; ctx.fillText("test", 126, 14);
  };

  const onMove = (e) => {
    if (!d) return;
    const r = e.currentTarget.getBoundingClientRect(), px = e.clientX - r.left;
    const [a, b] = range(d.x), L = 44, Rr = 14;
    const x = a + ((px - L) / (r.width - L - Rr)) * (b - a);
    setProbe(Math.max(a, Math.min(b, x)));
  };

  const eq = d && !diverged ? `precio ≈ ${m.b.toFixed(2)}${m.w.map((w, k) => ` ${w >= 0 ? "+" : "−"} ${Math.abs(w).toFixed(2)}·x${k ? (k === 1 ? "²" : "³⁴⁵⁶"[k - 2] ?? "^" + (k + 1)) : ""}`).join("")}` : "";
  const e = hist.current.tr.length;

  return (
    <>
      <h1>Regresión</h1>
      <p className="lead">
        Predecir un número: aquí, el precio de una vivienda de Boston. El modelo busca la curva que más se acerca a los puntos. Entrénalo con descenso del gradiente y comprueba qué pasa cuando le das demasiada (o muy poca) flexibilidad.
      </p>
      <div className="grid" style={{ gridTemplateColumns: "minmax(280px, 330px) 1fr", alignItems: "start" }}>
        <div className="grid">
          <div className="card">
            <h2>Datos</h2>
            <Select label="Variable" value={feat} set={setFeat} options={Object.entries(NAMES)} />
            <p className="note" style={{ marginTop: 4 }}>506 viviendas: 70 % para entrenar (●) y 30 % para evaluar (○).</p>
          </div>
          <div className="card">
            <h2>Modelo</h2>
            <Slider label="Grado" value={deg} set={setDeg} min={1} max={6} />
            <Slider label="Regularización" value={lambda} set={setLambda} min={0} max={0.5} step={0.005} fmt={(v) => v.toFixed(3)} />
            <Slider label="Aprendizaje" value={lr} set={setLr} min={0.001} max={0.3} step={0.001} fmt={(v) => v.toFixed(3)} />
            <label className="row" style={{ fontSize: 13, margin: "8px 0" }}><input type="checkbox" checked={resid} onChange={(ev) => setResid(ev.target.checked)} /> Mostrar errores (residuos)</label>
            <div className="row">
              <button className="btn" onClick={() => setRunning((r) => !r)}>{running ? "Pausar" : "Entrenar"}</button>
              <button className="btn ghost" disabled={running} onClick={() => step(1)}>+1 paso</button>
              <button className="btn ghost" onClick={reset}>Reiniciar</button>
            </div>
            <div className="row" style={{ marginTop: 8 }}><button className="btn ghost" onClick={solve}>Solución exacta</button></div>
            <p className="stat" style={{ marginTop: 12 }}>
              Paso <b>{e}</b><br />
              Error medio (en $k²): entreno <b>{trE.toFixed(1)}</b> · test <b>{teE.toFixed(1)}</b><br />
              R² en test: <b>{r2.toFixed(2)}</b>
            </p>
          </div>
        </div>
        <div className="grid">
          <div className="card">
            <h2>Ajuste <span className="stat" style={{ textTransform: "none", letterSpacing: 0 }}>· mueve el ratón para predecir</span></h2>
            <Cv w={640} h={400} draw={drawMain} deps={[tick, d, resid, probe, theme]} onPointerMove={onMove} onPointerLeave={() => setProbe(null)} style={{ cursor: "crosshair" }} />
            <p className="stat" style={{ marginTop: 8 }}>{eq}</p>
          </div>
          <div className="card"><h2>Error durante el entrenamiento</h2><Cv w={640} h={130} draw={drawLoss} deps={[tick, theme]} />
            <p className="note">Con grado alto y sin regularización el error de entreno baja pero el de test sube: <b>sobreajuste</b>. Con grado 1 el modelo se queda corto: <b>subajuste</b>. Sube la regularización para domar las curvas locas.</p></div>
        </div>
      </div>
    </>
  );
}
