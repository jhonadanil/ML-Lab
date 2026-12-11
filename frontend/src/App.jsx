import { useEffect, useState } from "react";
import Regresion from "./pages/Regresion.jsx";
import Clasificacion from "./pages/Clasificacion.jsx";
import Clustering from "./pages/Clustering.jsx";
import Anomalias from "./pages/Anomalias.jsx";

const PAGES = [
  { id: "regresion", label: "Regresión", desc: "Predice el precio de una vivienda: ajusta la curva, entrénala paso a paso y descubre el sobreajuste.", C: Regresion },
  { id: "clasificacion", label: "Clasificación", desc: "¿Tumor benigno o maligno? Regresión logística y KNN con su frontera de decisión y su matriz de confusión.", C: Clasificacion },
  { id: "clustering", label: "Clustering", desc: "K-means paso a paso: mira cómo se mueven los centroides y elige k con el método del codo.", C: Clustering },
  { id: "anomalias", label: "Anomalías", desc: "Detecta transacciones fraudulentas ajustando una gaussiana y moviendo el umbral.", C: Anomalias },
];

const fromHash = () => PAGES.find((p) => p.id === location.hash.slice(1))?.id ?? "home";

export default function App() {
  const [page, setPage] = useState(fromHash());
  const [theme, setTheme] = useState(document.documentElement.dataset.theme);

  useEffect(() => {
    const on = () => { setPage(fromHash()); window.scrollTo(0, 0); };
    addEventListener("hashchange", on);
    return () => removeEventListener("hashchange", on);
  }, []);

  const toggle = () => {
    const next = theme === "light" ? "dark" : "light";
    document.documentElement.dataset.theme = next;
    try { localStorage.setItem("theme", next); } catch { /* sin almacenamiento */ }
    setTheme(next);
  };
  const go = (id) => { location.hash = id === "home" ? "" : id; };
  const Current = PAGES.find((p) => p.id === page)?.C;

  return (
    <>
      <header className="top">
        <span className="brand" style={{ cursor: "pointer" }} onClick={() => go("home")}>ML <b>Lab</b></span>
        <nav>
          {PAGES.map((p) => <button key={p.id} className={page === p.id ? "on" : ""} onClick={() => go(p.id)}>{p.label}</button>)}
        </nav>
        <button className="icon" onClick={toggle} aria-label="Cambiar tema">{theme === "light" ? "Oscuro" : "Claro"}</button>
      </header>
      <main>
        {Current ? <Current theme={theme} /> : (
          <>
            <h1>ML Lab</h1>
            <p className="lead">Machine learning clásico, explicado de forma visual e interactiva. Cada modelo se entrena en tu navegador sobre datos reales: mueve los parámetros y mira qué cambia.</p>
            <div className="grid cols">
              {PAGES.map((p) => (
                <button key={p.id} className="card link" onClick={() => go(p.id)}>
                  <h3>{p.label}</h3>
                  <p>{p.desc}</p>
                </button>
              ))}
            </div>
          </>
        )}
      </main>
    </>
  );
}
