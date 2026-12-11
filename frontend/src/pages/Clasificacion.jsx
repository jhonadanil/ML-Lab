import { useEffect, useMemo, useRef, useState } from "react";
import Cv from "../lib/Cv.jsx";
import { css, frame, range } from "../lib/util.js";
import { Slider, Select } from "../lib/ui.jsx";
import useLoop from "../lib/useLoop.js";
import { mean, std, split, logitStep, logitProb, knnProb, confusion, fitTree, treeProb, treeLeaves } from "../lib/ml.js";

const NAMES = { radius_mean: "Radio medio", texture_mean: "Textura media", smoothness_mean: "Suavidad media", compactness_mean: "Compacidad media", concavity_mean: "Concavidad media", area_mean: "Área media" };

export default function Clasificacion({ theme }) {
  const [data, setData] = useState(null);
  const [fx, setFx] = useState("radius_mean");
  const [fy, setFy] = useState("concavity_mean");
  const [algo, setAlgo] = useState("logistic");
  const [k, setK] = useState(7);
  const [depth, setDepth] = useState(3);
  const [lr, setLr] = useState(0.5);
  const [thr, setThr] = useState(0.5);
  const [running, setRunning] = useState(false);
  const [tick, setTick] = useState(0);
  const [probe, setProbe] = useState(null);
  const model = useRef({ w: [0, 0], b: 0 });
  const hist = useRef([]);

  useEffect(() => { fetch("./data/cancer.json").then((r) => r.json()).then(setData); }, []);

  const d = useMemo(() => {
    if (!data) return null;
    const xi = data.cols.indexOf(fx), yi = data.cols.indexOf(fy), li = data.cols.length;
    const x = data.rows.map((r) => r[xi]), y = data.rows.map((r) => r[yi]), lab = data.rows.map((r) => r[li]);
    const sx = { m: mean(x), s: std(x) }, sy = { m: mean(y), s: std(y) };
    const P = x.map((v, i) => [(v - sx.m) / sx.s, (y[i] - sy.m) / sy.s]);
    const sp = split(x.length, 0.3, 9);
    return { x, y, lab, sx, sy, P, tr: sp.train, te: sp.test, Ptr: sp.train.map((i) => P[i]), ytr: sp.train.map((i) => lab[i]), Pte: sp.test.map((i) => P[i]), yte: sp.test.map((i) => lab[i]) };
  }, [data, fx, fy]);

  const tree = useMemo(() => (d ? fitTree(d.Ptr, d.ytr, depth) : null), [d, depth]);

  const reset = () => { model.current = { w: [0, 0], b: 0 }; hist.current = []; setRunning(false); setTick((t) => t + 1); };
  useEffect(() => { reset(); }, [fx, fy, algo, data]);

  const step = (n) => { for (let i = 0; i < n; i++) hist.current.push(logitStep(model.current, d.Ptr, d.ytr, lr)); setTick((t) => t + 1); };
  useLoop(running && !!d && algo === "logistic", () => step(2));

  const prob = (px, py) => (algo === "logistic" ? logitProb(model.current, px, py) : algo === "tree" ? treeProb(tree, px, py) : knnProb(d.Ptr, d.ytr, px, py, k));
  const stats = d ? confusion(d.Pte.map((p) => prob(p[0], p[1])), d.yte, thr) : null;
  const trained = algo !== "logistic" || hist.current.length > 0;

  const drawMain = (ctx, w, h) => {
    ctx.clearRect(0, 0, w, h);
    if (!d) return;
    const blue = css("--blue"), red = css("--red"), base = css("--base"), text = css("--text");
    const xr = range(d.x), yr = range(d.y);
    const f = frame(ctx, w, h, { xr, yr, xl: NAMES[fx], yl: NAMES[fy] });
    if (trained) {
      const N = 56, im = new ImageData(N, N), rgb = (hx) => [1, 3, 5].map((i) => parseInt(hx.slice(i, i + 2), 16));
      const A = rgb(blue), B = rgb(red);
      for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) {
        const vx = xr[0] + ((i + 0.5) / N) * (xr[1] - xr[0]), vy = yr[1] - ((j + 0.5) / N) * (yr[1] - yr[0]);
        const p = prob((vx - d.sx.m) / d.sx.s, (vy - d.sy.m) / d.sy.s);
        const c = A.map((a, q) => a + (B[q] - a) * (p >= thr ? 1 : 0));
        im.data.set([c[0], c[1], c[2], Math.round(255 * (0.06 + Math.abs(p - thr) * 0.3))], (j * N + i) * 4);
      }
      const off = document.createElement("canvas"); off.width = off.height = N; off.getContext("2d").putImageData(im, 0, 0);
      ctx.imageSmoothingEnabled = algo !== "tree"; ctx.drawImage(off, f.box[0], f.box[1], f.box[2] - f.box[0], f.box[3] - f.box[1]);
    }
    const dot = (i, hollow) => { ctx.beginPath(); ctx.arc(f.X(d.x[i]), f.Y(d.y[i]), hollow ? 3.6 : 3.2, 0, 7); const c = d.lab[i] ? red : blue; if (hollow) { ctx.fillStyle = base; ctx.fill(); ctx.strokeStyle = c; ctx.lineWidth = 1.6; ctx.stroke(); } else { ctx.fillStyle = c; ctx.globalAlpha = 0.8; ctx.fill(); ctx.globalAlpha = 1; } };
    d.tr.forEach((i) => dot(i, false)); d.te.forEach((i) => dot(i, true));
    if (probe) {
      const p = prob((probe[0] - d.sx.m) / d.sx.s, (probe[1] - d.sy.m) / d.sy.s);
      ctx.beginPath(); ctx.arc(f.X(probe[0]), f.Y(probe[1]), 8, 0, 7); ctx.fillStyle = p >= thr ? red : blue; ctx.fill(); ctx.lineWidth = 3; ctx.strokeStyle = text; ctx.stroke();
      ctx.fillStyle = text; ctx.font = "bold 12px 'Geist Variable', system-ui"; ctx.textAlign = "left";
      ctx.fillText(`${p >= thr ? "Maligno" : "Benigno"} · ${(p * 100).toFixed(0)} % maligno`, Math.min(f.X(probe[0]) + 12, w - 160), Math.max(f.Y(probe[1]) - 12, 18));
    }
  };

  const drawLoss = (ctx, w, h) => {
    ctx.clearRect(0, 0, w, h); const a = hist.current;
    ctx.strokeStyle = css("--surface"); ctx.strokeRect(0.5, 0.5, w - 1, h - 1);
    ctx.fillStyle = css("--sub"); ctx.font = "11px 'Geist Variable', system-ui";
    if (algo !== "logistic") { ctx.fillText(algo === "knn" ? "KNN no se entrena: guarda los datos y vota." : "El árbol se construye de golpe, cortando donde más separa.", 10, h / 2 + 4); return; }
    if (a.length < 2) { ctx.fillText("Pulsa «Entrenar» para ver la pérdida bajar", 10, h / 2 + 4); return; }
    const cap = Math.max(a[0], 0.1); ctx.strokeStyle = css("--accent"); ctx.lineWidth = 2; ctx.beginPath();
    a.forEach((v, i) => { const x = 4 + (i / (a.length - 1)) * (w - 8), y = h - 6 - (Math.min(v, cap) / cap) * (h - 14); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); }); ctx.stroke();
  };

  const onClick = (e) => {
    if (!d) return;
    const r = e.currentTarget.getBoundingClientRect(), L = 44, T = 14, B = 34, Rr = 14;
    const px = e.clientX - r.left, py = e.clientY - r.top, xr = range(d.x), yr = range(d.y);
    setProbe([xr[0] + ((px - L) / (r.width - L - Rr)) * (xr[1] - xr[0]), yr[0] + ((r.height - B - py) / (r.height - T - B)) * (yr[1] - yr[0])]);
  };

  return (
    <>
      <h1>Clasificación</h1>
      <p className="lead">
        Decidir entre categorías: ¿un tumor es benigno o maligno según sus medidas? Elige dos variables y un algoritmo, y mira cómo reparte el plano en dos zonas. Haz clic en el gráfico para «diagnosticar» un caso nuevo.
      </p>
      <div className="grid" style={{ gridTemplateColumns: "minmax(280px, 330px) 1fr", alignItems: "start" }}>
        <div className="grid">
          <div className="card">
            <h2>Datos</h2>
            <Select label="Eje X" value={fx} set={setFx} options={Object.entries(NAMES)} />
            <Select label="Eje Y" value={fy} set={setFy} options={Object.entries(NAMES)} />
          </div>
          <div className="card">
            <h2>Algoritmo</h2>
            <Select label="Modelo" value={algo} set={setAlgo} options={[["logistic", "Regresión logística"], ["knn", "K vecinos (KNN)"], ["tree", "Árbol de decisión"]]} />
            {algo === "knn"
              ? <Slider label="K vecinos" value={k} set={setK} min={1} max={51} step={2} />
              : algo === "tree"
              ? <Slider label="Profundidad" value={depth} set={setDepth} min={1} max={12} />
              : <Slider label="Aprendizaje" value={lr} set={setLr} min={0.01} max={2} step={0.01} fmt={(v) => v.toFixed(2)} />}
            <Slider label="Umbral «maligno»" value={thr} set={setThr} min={0.05} max={0.95} step={0.05} fmt={(v) => v.toFixed(2)} />
            {algo === "logistic" && (
              <div className="row" style={{ marginTop: 10 }}>
                <button className="btn" onClick={() => setRunning((r) => !r)}>{running ? "Pausar" : "Entrenar"}</button>
                <button className="btn ghost" disabled={running} onClick={() => step(1)}>+1 paso</button>
                <button className="btn ghost" onClick={reset}>Reiniciar</button>
              </div>
            )}
            {algo === "logistic" && <p className="stat" style={{ marginTop: 10 }}>Paso <b>{hist.current.length}</b></p>}
            {algo === "tree" && <p className="stat" style={{ marginTop: 10 }}>Hojas: <b>{treeLeaves(tree)}</b></p>}
          </div>
          {stats && trained && (
            <div className="card">
              <h2>Resultados en test ({d.yte.length} casos)</h2>
              <table style={{ borderCollapse: "collapse", fontSize: 13, textAlign: "center", margin: "0 auto 8px" }}>
                <tbody>
                  <tr><td></td><td className="stat">pred. benigno</td><td className="stat">pred. maligno</td></tr>
                  <tr><td className="stat">real benigno</td><td style={{ padding: 8, background: "color-mix(in srgb, var(--green) 25%, transparent)" }}><b>{stats.tn}</b></td><td style={{ padding: 8, background: "color-mix(in srgb, var(--red) 18%, transparent)" }}>{stats.fp}</td></tr>
                  <tr><td className="stat">real maligno</td><td style={{ padding: 8, background: "color-mix(in srgb, var(--red) 18%, transparent)" }}>{stats.fn}</td><td style={{ padding: 8, background: "color-mix(in srgb, var(--green) 25%, transparent)" }}><b>{stats.tp}</b></td></tr>
                </tbody>
              </table>
              <p className="stat">Acierto <b>{(stats.acc * 100).toFixed(1)} %</b> · precisión <b>{(stats.prec * 100).toFixed(0)} %</b> · sensibilidad <b>{(stats.rec * 100).toFixed(0)} %</b></p>
              <p className="note">Bajar el umbral detecta más tumores malignos (más sensibilidad) a costa de falsas alarmas.</p>
            </div>
          )}
        </div>
        <div className="grid">
          <div className="card">
            <h2>Frontera de decisión</h2>
            <Cv w={640} h={460} draw={drawMain} deps={[tick, d, algo, k, depth, thr, probe, theme]} onClick={onClick} style={{ cursor: "crosshair" }} />
            <div className="legend" style={{ marginTop: 6 }}>
              <span><i style={{ background: "var(--blue)" }} />benigno</span><span><i style={{ background: "var(--red)" }} />maligno</span>
              <span>● entrenamiento</span><span>○ test</span>
            </div>
            {algo === "tree" && <p className="note">Cada corte divide el plano con una línea horizontal o vertical. Con poca profundidad el árbol se queda corto; con mucha memoriza los datos (rectángulos diminutos alrededor de puntos sueltos).</p>}
            {algo === "knn" && <p className="note">K=1 memoriza cada punto (frontera irregular, sobreajuste). K muy grande suaviza tanto que pierde detalle.</p>}
          </div>
          <div className="card"><h2>Pérdida (entropía cruzada)</h2><Cv w={640} h={110} draw={drawLoss} deps={[tick, algo, theme]} /></div>
        </div>
      </div>
    </>
  );
}
