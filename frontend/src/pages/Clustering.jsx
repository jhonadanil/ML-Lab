import { useEffect, useMemo, useRef, useState } from "react";
import Cv from "../lib/Cv.jsx";
import { css, frame, range } from "../lib/util.js";
import { Slider, Select } from "../lib/ui.jsx";
import useLoop from "../lib/useLoop.js";
import { mean, std, initCenters, assign, updateCenters, inertia, kmeans } from "../lib/ml.js";

const NAMES = { Age: "Edad", "Annual Income (k$)": "Ingresos anuales (k$)", "Spending Score (1-100)": "Puntuación de gasto (1-100)" };
const COLORS = ["--blue", "--red", "--green", "--peach", "--accent", "--sub", "--overlay", "--text"];

export default function Clustering({ theme }) {
  const [data, setData] = useState(null);
  const [fx, setFx] = useState("Annual Income (k$)");
  const [fy, setFy] = useState("Spending Score (1-100)");
  const [k, setK] = useState(5);
  const [seed, setSeed] = useState(3);
  const [running, setRunning] = useState(false);
  const [st, setSt] = useState({ C: [], L: null, phase: "init", iter: 0, trail: [] });

  useEffect(() => { fetch("./data/mall.json").then((r) => r.json()).then(setData); }, []);

  const d = useMemo(() => {
    if (!data) return null;
    const xi = data.cols.indexOf(fx), yi = data.cols.indexOf(fy);
    const x = data.rows.map((r) => r[xi]), y = data.rows.map((r) => r[yi]);
    const sx = { m: mean(x), s: std(x) }, sy = { m: mean(y), s: std(y) };
    const P = x.map((v, i) => [(v - sx.m) / sx.s, (y[i] - sy.m) / sy.s]);
    const elbow = Array.from({ length: 8 }, (_, i) => Math.min(...[1, 2, 3, 4, 5].map((s) => kmeans(P, i + 1, s).inertia)));
    return { x, y, sx, sy, P, elbow };
  }, [data, fx, fy]);

  const restart = (s = seed) => { if (!d) return; const C = initCenters(d.P, k, s); setSt({ C, L: null, phase: "init", iter: 0, trail: [C.map((c) => [...c])] }); setRunning(false); };
  useEffect(() => { restart(); }, [d, k, seed]);

  // Cada paso alterna: asignar puntos → mover centroides
  const step = () => setSt((s) => {
    if (!d) return s;
    if (s.phase === "init" || s.phase === "update") return { ...s, L: assign(d.P, s.C), phase: "assign" };
    const C = updateCenters(d.P, s.L, s.C);
    const moved = C.some((c, j) => Math.hypot(c[0] - s.C[j][0], c[1] - s.C[j][1]) > 1e-6);
    return { ...s, C, phase: moved ? "update" : "done", iter: s.iter + 1, trail: [...s.trail, C.map((c) => [...c])] };
  });
  const slow = useRef(0);
  useLoop(running && st.phase !== "done", () => { if (++slow.current >= 25) { slow.current = 0; step(); } });
  useEffect(() => { if (st.phase === "done") setRunning(false); }, [st.phase]);

  const solve = () => { const r = kmeans(d.P, k, seed); setSt({ C: r.C, L: r.L, phase: "done", iter: -1, trail: [r.C] }); setRunning(false); };
  const inert = d && st.L ? inertia(d.P, st.L, st.C) : null;
  const PHASE = { init: "Centroides al azar", assign: "Cada punto elige su centroide más cercano", update: "Cada centroide se mueve al centro de su grupo", done: "Convergido: ya nada cambia" };

  const drawMain = (ctx, w, h) => {
    ctx.clearRect(0, 0, w, h);
    if (!d) return;
    const xr = range(d.x), yr = range(d.y), col = (j) => css(COLORS[j % COLORS.length]);
    const f = frame(ctx, w, h, { xr, yr, xl: NAMES[fx], yl: NAMES[fy] });
    const un = (c) => [c[0] * d.sx.s + d.sx.m, c[1] * d.sy.s + d.sy.m];
    d.P.forEach((p, i) => { ctx.beginPath(); ctx.arc(f.X(d.x[i]), f.Y(d.y[i]), 3.6, 0, 7); ctx.fillStyle = st.L ? col(st.L[i]) : css("--overlay"); ctx.globalAlpha = 0.8; ctx.fill(); ctx.globalAlpha = 1; });
    st.C.forEach((_, j) => {
      ctx.strokeStyle = col(j); ctx.lineWidth = 1.5; ctx.setLineDash([3, 3]); ctx.beginPath();
      st.trail.forEach((t, i) => { const [x, y] = un(t[j]); i ? ctx.lineTo(f.X(x), f.Y(y)) : ctx.moveTo(f.X(x), f.Y(y)); }); ctx.stroke(); ctx.setLineDash([]);
      const [x, y] = un(st.C[j]);
      ctx.beginPath(); ctx.arc(f.X(x), f.Y(y), 9, 0, 7); ctx.fillStyle = col(j); ctx.fill(); ctx.lineWidth = 3; ctx.strokeStyle = css("--text"); ctx.stroke();
    });
  };

  const drawElbow = (ctx, w, h) => {
    ctx.clearRect(0, 0, w, h);
    if (!d) return;
    const f = frame(ctx, w, h, { xr: [0.5, 8.5], yr: [0, d.elbow[0] * 1.05], xl: "k (nº de grupos)", yl: "Inercia", pad: [48, 10, 34, 10] });
    ctx.strokeStyle = css("--accent"); ctx.lineWidth = 2; ctx.beginPath();
    d.elbow.forEach((v, i) => (i ? ctx.lineTo(f.X(i + 1), f.Y(v)) : ctx.moveTo(f.X(1), f.Y(v)))); ctx.stroke();
    d.elbow.forEach((v, i) => { ctx.beginPath(); ctx.arc(f.X(i + 1), f.Y(v), i + 1 === k ? 6 : 3.5, 0, 7); ctx.fillStyle = i + 1 === k ? css("--red") : css("--accent"); ctx.fill(); });
  };

  return (
    <>
      <h1>Clustering</h1>
      <p className="lead">
        Encontrar grupos sin que nadie diga cuáles son. K-means reparte los clientes de un centro comercial en k grupos repitiendo dos pasos: asignar cada punto al centroide más cercano y mover cada centroide al centro de su grupo.
      </p>
      <div className="grid" style={{ gridTemplateColumns: "minmax(280px, 330px) 1fr", alignItems: "start" }}>
        <div className="grid">
          <div className="card">
            <h2>Datos · 200 clientes</h2>
            <Select label="Eje X" value={fx} set={setFx} options={Object.entries(NAMES)} />
            <Select label="Eje Y" value={fy} set={setFy} options={Object.entries(NAMES)} />
          </div>
          <div className="card">
            <h2>K-means</h2>
            <Slider label="Grupos (k)" value={k} set={setK} min={1} max={8} />
            <div className="row" style={{ marginTop: 10 }}>
              <button className="btn" disabled={st.phase === "done"} onClick={() => setRunning((r) => !r)}>{running ? "Pausar" : "Auto"}</button>
              <button className="btn ghost" disabled={running || st.phase === "done"} onClick={step}>Paso</button>
              <button className="btn ghost" onClick={() => setSeed((s) => s + 1)}>Otros centroides</button>
            </div>
            <div className="row" style={{ marginTop: 8 }}><button className="btn ghost" onClick={solve}>Resolver</button></div>
            <p className="stat" style={{ marginTop: 12 }}>
              Iteración <b>{Math.max(st.iter, 0)}</b><br /><b style={{ color: "var(--accent)" }}>{PHASE[st.phase]}</b>
              {inert !== null && <><br />Inercia: <b>{inert.toFixed(1)}</b></>}
            </p>
            <p className="note">Prueba «Otros centroides»: según dónde empiecen, K-means puede acabar en agrupaciones distintas.</p>
          </div>
        </div>
        <div className="grid">
          <div className="card"><h2>Grupos</h2><Cv w={640} h={420} draw={drawMain} deps={[st, d, theme]} /></div>
          <div className="card"><h2>Método del codo: ¿cuántos grupos?</h2>
            <Cv w={640} h={200} draw={drawElbow} deps={[d, k, theme]} />
            <p className="note">La inercia (distancia total de los puntos a su centroide) siempre baja al añadir grupos. Se elige la k donde la curva deja de bajar tan rápido: el «codo». Con ingresos vs gasto suele estar en k = 5.</p></div>
        </div>
      </div>
    </>
  );
}
