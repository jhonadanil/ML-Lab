// Convierte los CSV de Data-Science-Template en JSON pequeños para la web.
// Uso: node scripts/prep-data.mjs <ruta a Data-Science-Template>
import fs from "node:fs";
import path from "node:path";

const root = process.argv[2];
if (!root) { console.error("Indica la ruta a Data-Science-Template"); process.exit(1); }
const out = path.resolve("public/data");
fs.mkdirSync(out, { recursive: true });

function csv(rel) {
  const [head, ...lines] = fs.readFileSync(path.join(root, rel), "utf8").trim().split(/\r?\n/);
  const cols = head.split(",");
  return { cols, rows: lines.map((l) => l.split(",")) };
}
const pick = (t, names, round = 4) => {
  const idx = names.map((n) => t.cols.indexOf(n));
  if (idx.includes(-1)) throw new Error("Falta columna en " + names);
  return t.rows.map((r) => idx.map((i) => +(+r[i]).toFixed(round)));
};
const save = (name, obj) => fs.writeFileSync(path.join(out, name), JSON.stringify(obj));

// A. Regresión · Boston Housing
{
  const t = csv("A.- Regression/data/boston.csv");
  const cols = ["CRIM", "NOX", "RM", "AGE", "DIS", "TAX", "PTRATIO", "LSTAT", "MEDV"];
  save("boston.json", { cols, rows: pick(t, cols) });
}
// B. Clasificación · Breast Cancer (1 = maligno)
{
  const t = csv("B.- Clasificacion/data/breast-cancer.csv");
  const cols = ["radius_mean", "texture_mean", "smoothness_mean", "compactness_mean", "concavity_mean", "area_mean"];
  const X = pick(t, cols, 5), d = t.cols.indexOf("diagnosis");
  save("cancer.json", { cols, rows: X.map((r, i) => [...r, t.rows[i][d] === "M" ? 1 : 0]) });
}
// C. Clustering · Mall Customers
{
  const t = csv("C.- Clustering/data/Mall_Customers.csv");
  const cols = ["Age", "Annual Income (k$)", "Spending Score (1-100)"];
  save("mall.json", { cols, rows: pick(t, cols) });
}
// D. Anomalías · Credit card (muestra)
{
  const t = csv("D.- Deteccion-de-anomalias/data/creditcard_sample.csv");
  const cols = ["V10", "V12", "V14", "V17", "Amount", "Class"];
  const rows = pick(t, cols, 3);
  save("fraud.json", { cols, rows });
  console.log("fraude:", rows.filter((r) => r[5] === 1).length, "de", rows.length);
}
for (const f of fs.readdirSync(out)) console.log(f, (fs.statSync(path.join(out, f)).size / 1024).toFixed(0) + " KB");
