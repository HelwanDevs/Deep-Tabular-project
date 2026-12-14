from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from core import predict

ROOT = Path(__file__).resolve().parent
app = FastAPI(title="CDC Classifier API")


class PredictionRequest(BaseModel):
    seed: int
    values: dict


@app.post("/api/predict")
def predict_result(data: PredictionRequest):
    try:
        result = predict( data.seed, data.values)
        return {"result": result, "status": "Inference completed"}
    except (ValueError, RuntimeError, FileNotFoundError) as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


app.mount("/", StaticFiles(directory=ROOT, html=True), name="static")


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=5000)
