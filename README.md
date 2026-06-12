# web-predict

Aplicación web para predecir precios de viviendas con un modelo de regresión ya entrenado.

## Estructura

```text
web-predict/
├── backend/            # API FastAPI autocontenida
│   ├── app/
│   │   ├── config.py
│   │   └── main.py
│   ├── models/
│   │   ├── model.joblib
│   │   └── scaler.joblib
│   └── requirements.txt
└── frontend/           # Interfaz React + Vite
```

## Backend

```bash
cd web-predict/backend
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

Endpoints:

- `GET /api/health`
- `POST /api/predict`

## Frontend

```bash
cd web-predict/frontend
npm install
npm run dev
```

## Para correr el proyecto

```bash
# Terminal 1 - Backend
cd backend && source .venv/bin/activate && uvicorn app.main:app --reload --port 8000

# Terminal 2 - Frontend
cd frontend && npm run dev
```

Vite redirige las llamadas `/api` a `http://localhost:8000`.

## Nota sobre ML-DL-LAB

`ML-DL-LAB` queda como laboratorio independiente de entrenamiento y experimentación. Este proyecto usa una copia local de `model.joblib` y `scaler.joblib` dentro de `web-predict/backend/models`.
