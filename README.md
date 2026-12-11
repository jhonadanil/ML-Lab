# ML Lab

Machine learning clásico, explicado de forma **visual e interactiva**. Cada modelo se entrena en tu navegador sobre datos reales (los de [Data-Science-Template](https://github.com/jhonadanil/Data-Science-Template)): mueve los parámetros y mira qué cambia. Sin servidor: todo corre en el cliente.

| Página | Qué enseña |
| --- | --- |
| **Regresión** | Precio de viviendas (Boston). Descenso del gradiente paso a paso, grado del polinomio, regularización, subajuste vs sobreajuste, predicción al pasar el ratón. |
| **Clasificación** | Tumor benigno/maligno. Regresión logística (entrenada en vivo), KNN y árbol de decisión, frontera de decisión, umbral, matriz de confusión, diagnóstico de un caso nuevo con un clic. |
| **Clustering** | Clientes de un centro comercial. K-means paso a paso (asignar → mover), trayectoria de centroides, método del codo. |
| **Anomalías** | Fraude con tarjeta. Gaussiana + distancia de Mahalanobis, umbral ajustable, precisión vs sensibilidad con datos desbalanceados. |

Los algoritmos están escritos desde cero en `frontend/src/lib/ml.js` (sin librerías de ML) para poder verlos funcionar.

## Desarrollo

```bash
cd frontend
npm install
npm run dev      # http://localhost:5173
npm run build    # genera frontend/dist (base relativa, válido para GitHub Pages)
```

Los datos de `frontend/public/data` se generan con `npm run prep:data -- <ruta a Data-Science-Template>`.

## Estructura

```text
ML-Lab/
└── frontend/        # web (React + Vite), todo en el navegador
    ├── public/data/ # datasets en JSON
    └── src/{lib,pages}
```
