import { useState } from "react";

const FIELDS = [
  { key: "habitaciones", label: "Nº habitaciones", min: 2, max: 10, step: 0.1, placeholder: "3.5 - 8.8" },
  { key: "bajosRecursos", label: "Prop. bajos recursos (%)", min: 0, max: 50, step: 0.1, placeholder: "1.7 - 38" },
  { key: "distanciaEmpleo", label: "Dist. centro empleo", min: 0.5, max: 15, step: 0.1, placeholder: "1.1 - 12.1" },
  { key: "contaminacion", label: "Contaminación", min: 0, max: 1, step: 0.01, placeholder: "0.39 - 0.87" },
  { key: "criminalidad", label: "Criminalidad", min: 0, max: 100, step: 0.01, placeholder: "0.01 - 89" },
];

const EJEMPLO = { habitaciones: 6.5, bajosRecursos: 12, distanciaEmpleo: 4, contaminacion: 0.55, criminalidad: 0.5 };

const emptyForm = () => Object.fromEntries(FIELDS.map((f) => [f.key, ""]));

export default function App() {
  const [formData, setFormData] = useState(emptyForm());
  const [prediccion, setPrediccion] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [fieldErrors, setFieldErrors] = useState({});
  const [dark, setDark] = useState(false);

  const t = dark ? themeDark : themeLight;

  const handleChange = (e) => {
    setFormData({ ...formData, [e.target.name]: e.target.value });
    if (fieldErrors[e.target.name]) setFieldErrors({ ...fieldErrors, [e.target.name]: "" });
  };

  const validate = () => {
    const errs = {};
    for (const f of FIELDS) {
      const v = parseFloat(formData[f.key]);
      if (formData[f.key] === "" || isNaN(v)) errs[f.key] = "Requerido";
      else if (v < f.min) errs[f.key] = `Mín ${f.min}`;
      else if (v > f.max) errs[f.key] = `Máx ${f.max}`;
    }
    setFieldErrors(errs);
    return Object.keys(errs).length === 0;
  };

  const predecir = async (e) => {
    e.preventDefault();
    if (!validate()) return;
    setLoading(true);
    setError("");
    setPrediccion(null);
    try {
      const res = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(Object.fromEntries(FIELDS.map((f) => [f.key, parseFloat(formData[f.key])]))),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Error en la predicción");
      setPrediccion(data.prediccion);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const reset = () => {
    setFormData(emptyForm());
    setPrediccion(null);
    setError("");
    setFieldErrors({});
  };

  const cargarEjemplo = () => {
    setFormData({ ...EJEMPLO });
    setPrediccion(null);
    setError("");
    setFieldErrors({});
  };

  return (
    <div style={{ ...t.page, ...styles.page }}>
      <button onClick={() => setDark(!dark)} style={styles.themeToggle}>
        {dark ? "☀️" : "🌙"}
      </button>
      <div style={{ ...t.card, ...styles.card }}>
        <h1 style={{ ...t.title, ...styles.title }}>Predicción de Viviendas</h1>
        <p style={{ ...t.desc, ...styles.desc }}>
          Introduce las características de la zona para estimar el valor de la vivienda mediante el modelo de Machine Learning.
        </p>
        <form onSubmit={predecir}>
          <div style={styles.grid}>
            {FIELDS.map((f) => (
              <div key={f.key}>
                <label style={{ ...t.label, ...styles.label }}>{f.label}</label>
                <input
                  type="number"
                  step={f.step}
                  min={f.min}
                  max={f.max}
                  name={f.key}
                  value={formData[f.key]}
                  onChange={handleChange}
                  placeholder={f.placeholder}
                  style={{
                    ...t.input,
                    ...styles.input,
                    outline: fieldErrors[f.key] ? "2px solid #dc2626" : undefined,
                  }}
                  required
                />
                {fieldErrors[f.key] && <p style={styles.fieldError}>{fieldErrors[f.key]}</p>}
              </div>
            ))}
          </div>
          <button type="submit" style={styles.button} disabled={loading}>
            {loading ? "Analizando..." : "Predecir Precio"}
          </button>
          <div style={styles.btnRow}>
            <button type="button" onClick={cargarEjemplo} style={styles.secondaryBtn}>Cargar ejemplo</button>
            <button type="button" onClick={reset} style={styles.secondaryBtn}>Limpiar</button>
          </div>
        </form>
        {error && <p style={styles.error}>{error}</p>}
        {prediccion !== null && (
          <div style={{ ...t.resultCard, ...styles.resultCard }}>
            <p style={styles.resultLabel}>Precio estimado</p>
            <h2 style={styles.resultValue}>{Number(prediccion).toFixed(2)}</h2>
            <p style={styles.resultUnit}>miles de dólares</p>
          </div>
        )}
      </div>
    </div>
  );
}

const themeLight = {
  page: { background: "linear-gradient(135deg, #eef2ff 0%, #f8fafc 50%, #e0f2fe 100%)" },
  card: { background: "#fff" },
  title: { color: "#1e293b" },
  desc: { color: "#64748b" },
  label: { color: "#334155" },
  input: { background: "#fff", borderColor: "#cbd5e1", color: "#1e293b" },
  resultCard: { background: "#f8fafc", border: "1px solid #e2e8f0" },
};

const themeDark = {
  page: { background: "linear-gradient(135deg, #0f172a 0%, #1e293b 50%, #0f172a 100%)" },
  card: { background: "#1e293b" },
  title: { color: "#f1f5f9" },
  desc: { color: "#94a3b8" },
  label: { color: "#cbd5e1" },
  input: { background: "#334155", borderColor: "#475569", color: "#f1f5f9" },
  resultCard: { background: "#0f172a", border: "1px solid #334155" },
};

const styles = {
  page: {
    minHeight: "100vh", display: "flex", justifyContent: "center", alignItems: "center",
    padding: "30px", fontFamily: "Arial, sans-serif", position: "relative",
  },
  themeToggle: {
    position: "absolute", top: "20px", right: "20px", background: "none", border: "none",
    fontSize: "24px", cursor: "pointer", zIndex: 10,
  },
  card: {
    width: "100%", maxWidth: "700px", borderRadius: "24px", padding: "40px",
    boxShadow: "0 15px 40px rgba(0,0,0,0.08)",
  },
  title: { textAlign: "center", marginBottom: "10px" },
  desc: { textAlign: "center", marginBottom: "30px", lineHeight: "1.5" },
  grid: {
    display: "grid", gridTemplateColumns: "1fr 1fr", gap: "18px", marginBottom: "25px",
  },
  label: { display: "block", marginBottom: "6px", fontWeight: "600" },
  input: {
    width: "100%", padding: "12px", borderRadius: "10px", fontSize: "15px",
    border: "1px solid", boxSizing: "border-box",
  },
  fieldError: { color: "#dc2626", fontSize: "12px", marginTop: "4px", marginBottom: 0 },
  button: {
    width: "100%", padding: "14px", border: "none", borderRadius: "12px",
    background: "#2563eb", color: "#fff", fontSize: "16px", fontWeight: "bold",
    cursor: "pointer", marginTop: "10px",
  },
  btnRow: { display: "flex", gap: "10px", marginTop: "10px" },
  secondaryBtn: {
    flex: 1, padding: "10px", border: "1px solid #cbd5e1", borderRadius: "10px",
    background: "transparent", color: "#64748b", fontSize: "14px", cursor: "pointer",
  },
  resultCard: {
    marginTop: "30px", textAlign: "center", borderRadius: "18px", padding: "25px",
  },
  resultLabel: {
    color: "#64748b", marginBottom: "10px", fontSize: "14px",
    textTransform: "uppercase", letterSpacing: "1px",
  },
  resultValue: { fontSize: "56px", margin: "0", color: "#2563eb" },
  resultUnit: { color: "#64748b", marginTop: "10px" },
  error: { marginTop: "20px", color: "#dc2626", textAlign: "center", fontWeight: "bold" },
};
