from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from core import get_available_models, predict_features

ROOT = Path(__file__).resolve().parent
app = FastAPI(title="CDC Classifier API")


class PredictionRequest(BaseModel):
    model: str
    seed: int
    values: dict


@app.get("/api/models")
def models():
    result = get_available_models()

    if not result["models"]:
        raise HTTPException(status_code=404, detail="No complete CDC models were found.")

    return result


@app.post("/api/predict")
def predict(data: PredictionRequest):
    try:
        result = predict_features(data.model, data.seed, data.values)
        return {"result": result, "status": "Inference completed"}
    except (ValueError, RuntimeError, FileNotFoundError) as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


app.mount("/", StaticFiles(directory=ROOT, html=True), name="static")


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=5000)
