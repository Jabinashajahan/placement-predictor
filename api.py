from pathlib import Path
from typing import Literal

import joblib
from fastapi import FastAPI
from pydantic import BaseModel, Field


MODEL_PATH = Path(__file__).parent / "placement_model.joblib"


class StudentFeatures(BaseModel):
    CGPA: float = Field(ge=0, le=10)
    Internships: int = Field(ge=0)
    Projects: int = Field(ge=0)
    Workshops_Certifications: int = Field(ge=0, alias="Workshops/Certifications")
    AptitudeTestScore: float = Field(ge=0, le=100)
    SoftSkillsRating: float = Field(ge=0, le=5)
    ExtracurricularActivities: Literal["Yes", "No"]
    PlacementTraining: Literal["Yes", "No"]
    SSC_Marks: float = Field(ge=0, le=100)
    HSC_Marks: float = Field(ge=0, le=100)


class PredictionResponse(BaseModel):
    placement_probability: float = Field(..., description="Probability of being placed (0-1).")
    predicted_label: Literal["Placed", "NotPlaced"]


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found at {MODEL_PATH}. Run train_model.py first."
        )
    return joblib.load(MODEL_PATH)


pipe = load_model()
app = FastAPI(title="Placement Probability Predictor API")


@app.get("/")
def root():
    """Root endpoint exposing basic API and model metadata."""
    model = getattr(pipe, "named_steps", {}).get("model", None)
    model_name = model.__class__.__name__ if model is not None else "Unknown"
    try:
        mtime = MODEL_PATH.stat().st_mtime
    except FileNotFoundError:
        mtime = None

    return {
        "message": "Placement Probability Predictor API. Use POST /predict.",
        "model": {"type": model_name, "path": str(MODEL_PATH), "last_modified_timestamp": mtime},
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(features: StudentFeatures):
    # Convert input to the DataFrame structure expected by the pipeline
    data = {
        "CGPA": [features.CGPA],
        "Internships": [features.Internships],
        "Projects": [features.Projects],
        "Workshops/Certifications": [features.Workshops_Certifications],
        "AptitudeTestScore": [features.AptitudeTestScore],
        "SoftSkillsRating": [features.SoftSkillsRating],
        "ExtracurricularActivities": [features.ExtracurricularActivities],
        "PlacementTraining": [features.PlacementTraining],
        "SSC_Marks": [features.SSC_Marks],
        "HSC_Marks": [features.HSC_Marks],
    }

    proba = pipe.predict_proba(data)[0, 1]
    label = "Placed" if proba >= 0.5 else "NotPlaced"

    return PredictionResponse(placement_probability=float(proba), predicted_label=label)


# To run the API locally:
#   uvicorn api:app --reload

