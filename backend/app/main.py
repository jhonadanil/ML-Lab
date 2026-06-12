from functools import lru_cache

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.config import MODEL_PATH, SCALER_PATH, SELECTED_FEATURES


app = FastAPI(title="Web Predict API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class HouseFeatures(BaseModel):
    habitaciones: float = Field(..., ge=2, le=10, description="Número medio de habitaciones")
    bajosRecursos: float = Field(..., ge=0, le=50, description="Porcentaje de población de bajos recursos")
    distanciaEmpleo: float = Field(..., ge=0.5, le=15, description="Distancia a centros de empleo")
    contaminacion: float = Field(..., ge=0, le=1, description="Concentración de óxidos nítricos")
    criminalidad: float = Field(..., ge=0, le=100, description="Tasa de criminalidad")


@lru_cache
def load_artifacts():
    if not MODEL_PATH.exists():
        raise RuntimeError(f"No se encontró el modelo en {MODEL_PATH}")
    if not SCALER_PATH.exists():
        raise RuntimeError(f"No se encontró el scaler en {SCALER_PATH}")

    return joblib.load(MODEL_PATH), joblib.load(SCALER_PATH)


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.post("/api/predict")
def predict(features: HouseFeatures):
    try:
        model, scaler = load_artifacts()

        row = {
            "Nº habitaciones": features.habitaciones,
            "Prop. bajos recursos": -features.bajosRecursos,
            "Dis. centro empleo": features.distanciaEmpleo,
            "Contaminación": features.contaminacion,
            "Criminalidad": features.criminalidad,
        }

        df = pd.DataFrame([row], columns=SELECTED_FEATURES)
        scaled_features = scaler.transform(df)
        prediction = model.predict(scaled_features)[0]

        return {"prediccion": round(float(prediction), 2)}
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail="No se pudo generar la predicción") from exc

