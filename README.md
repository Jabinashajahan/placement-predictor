# Placement Probability Predictor

ML project that predicts the likelihood that a student will be placed based on academic performance and activity/skill signals. The project includes a dataset builder, ML training pipeline, prediction API, and visualization dashboard.

## 1. Project Structure

- `placementdata.csv` – raw dataset of students and placement status.
- `data_builder.py` – loads and cleans the dataset, returns features and target.
- `train_model.py` – trains a preprocessing + RandomForest pipeline and saves `placement_model.joblib`.
- `api.py` – FastAPI service exposing a `/predict` endpoint for placement probability.
- `dashboard.py` – Streamlit dashboard for data exploration and interactive predictions.
- `requirements.txt` – Python dependencies.

## 2. Setup

From `c:\di`:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Make sure `placementdata.csv` is present in the same folder.

## 3. Train the Model

```bash
python train_model.py
```

This will:

- Split the data into train/test.
- Train a RandomForestClassifier pipeline.
- Print classification metrics and ROC-AUC.
- Save the trained pipeline as `placement_model.joblib`.

## 4. Run the Prediction API

```bash
uvicorn api:app --reload
```

Then send a POST request to `http://127.0.0.1:8000/predict` with JSON:

```json
{
  "CGPA": 8.0,
  "Internships": 1,
  "Projects": 2,
  "Workshops/Certifications": 1,
  "AptitudeTestScore": 80,
  "SoftSkillsRating": 4.2,
  "ExtracurricularActivities": "Yes",
  "PlacementTraining": "Yes",
  "SSC_Marks": 78,
  "HSC_Marks": 82
}
```

The API responds with:

- `placement_probability` – value in \[0, 1\].
- `predicted_label` – `"Placed"` or `"NotPlaced"`.

## 5. Run the Dashboard

```bash
streamlit run dashboard.py
```

Dashboard features:

- **Overview**: dataset preview, placement distribution, CGPA vs placement density.
- **Feature Importance**: ranked importance of features as learned by the RandomForest model.
- **Predict for a Student**: sliders and inputs to simulate a student's profile and view predicted placement probability.

## 6. Possible Extensions

- Add cross-validation and hyperparameter tuning.
- Log experiments and metrics (e.g., MLflow, Weights & Biases).
- Add fairness analysis across demographic groups if such features exist.
- Use SHAP for more detailed, per-student explanations of predictions.

