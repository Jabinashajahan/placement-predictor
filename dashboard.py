from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, roc_curve

from data_builder import build_dataset
from train_model import MODEL_PATH


st.set_page_config(page_title="Placement Probability Dashboard", layout="wide")


@st.cache_data
def get_data():
    X, y = build_dataset()
    df = X.copy()
    df["PlacementStatus"] = y.map({0: "NotPlaced", 1: "Placed"})
    return df


@st.cache_resource
def get_model():
    if not Path(MODEL_PATH).exists():
        return None
    return joblib.load(MODEL_PATH)


def get_feature_importance_df(model):
    """Return feature importances as a DataFrame, if available."""
    if model is None:
        return None

    preprocess = getattr(model, "named_steps", {}).get("preprocess")
    clf = getattr(model, "named_steps", {}).get("model")
    if preprocess is None or clf is None or not hasattr(clf, "feature_importances_"):
        return None

    # These must match train_model.py
    numeric_features = [
        "CGPA",
        "Internships",
        "Projects",
        "Workshops/Certifications",
        "AptitudeTestScore",
        "SoftSkillsRating",
        "SSC_Marks",
        "HSC_Marks",
    ]
    categorical_features = ["ExtracurricularActivities", "PlacementTraining"]

    cat_transformer = preprocess.named_transformers_.get("cat")
    if cat_transformer is not None and hasattr(cat_transformer, "get_feature_names_out"):
        cat_feature_names = list(cat_transformer.get_feature_names_out(categorical_features))
    else:
        cat_feature_names = categorical_features

    feature_names = numeric_features + cat_feature_names
    importances = clf.feature_importances_

    # In case of any mismatch, trim to the shortest length
    n = min(len(feature_names), len(importances))
    feature_names = feature_names[:n]
    importances = importances[:n]

    df_imp = pd.DataFrame({"feature": feature_names, "importance": importances})
    df_imp = df_imp.sort_values("importance", ascending=False)
    return df_imp


def main():
    st.title("Placement Probability Predictor")

    df = get_data()
    model = get_model()

    tab_overview, tab_predict, tab_explain = st.tabs(
        ["Overview", "Predict for a Student", "Feature Importance"]
    )

    with tab_overview:
        st.subheader("Dataset Summary")
        st.write(df.head())

        col1, col2 = st.columns(2)
        with col1:
            st.write("Placement distribution")
            fig, ax = plt.subplots()
            sns.countplot(data=df, x="PlacementStatus", ax=ax)
            st.pyplot(fig)

        with col2:
            st.write("CGPA vs Placement")
            fig, ax = plt.subplots()
            sns.kdeplot(
                data=df,
                x="CGPA",
                hue="PlacementStatus",
                fill=True,
                common_norm=False,
                alpha=0.5,
                ax=ax,
            )
            st.pyplot(fig)

        st.subheader("Model Evaluation (on full dataset)")
        if model is None:
            st.warning("Model not found. Run train_model.py to train and save the model.")
        else:
            # Use the full dataset for quick visual evaluation
            X = df.drop(columns=["PlacementStatus"])
            y_true = df["PlacementStatus"].map({"NotPlaced": 0, "Placed": 1})
            y_proba = model.predict_proba(X)[:, 1]
            y_pred = (y_proba >= 0.5).astype(int)

            cm = confusion_matrix(y_true, y_pred)
            fpr, tpr, _ = roc_curve(y_true, y_proba)

            col_cm, col_roc = st.columns(2)
            with col_cm:
                st.write("Confusion Matrix")
                fig, ax = plt.subplots()
                disp = ConfusionMatrixDisplay(
                    confusion_matrix=cm, display_labels=["NotPlaced", "Placed"]
                )
                disp.plot(ax=ax, colorbar=False)
                ax.set_title("Confusion Matrix")
                st.pyplot(fig)

            with col_roc:
                st.write("ROC Curve")
                fig, ax = plt.subplots()
                ax.plot(fpr, tpr, label="Model")
                ax.plot([0, 1], [0, 1], "k--", label="Random")
                ax.set_xlabel("False Positive Rate")
                ax.set_ylabel("True Positive Rate")
                ax.set_title("ROC Curve")
                ax.legend(loc="lower right")
                st.pyplot(fig)

    with tab_explain:
        st.subheader("Model Feature Importance")

        imp_df = get_feature_importance_df(model)
        if imp_df is None:
            st.warning(
                "Feature importances are not available. Make sure the model is a tree-based "
                "model (e.g., RandomForest) trained via train_model.py."
            )
        else:
            st.write(imp_df)

            fig, ax = plt.subplots(figsize=(8, 4))
            sns.barplot(data=imp_df, x="importance", y="feature", ax=ax)
            ax.set_title("Feature Importance (Random Forest)")
            st.pyplot(fig)

    with tab_predict:
        st.subheader("Interactive Prediction")

        if model is None:
            st.warning("Model not found. Run train_model.py to train and save the model.")
            return

        col1, col2 = st.columns(2)

        with col1:
            cgpa = st.slider("CGPA", 0.0, 10.0, 7.5, 0.1)
            internships = st.number_input("Internships", min_value=0, max_value=10, value=1)
            projects = st.number_input("Projects", min_value=0, max_value=10, value=2)
            workshops = st.number_input(
                "Workshops / Certifications", min_value=0, max_value=10, value=1
            )
            aptitude = st.slider("Aptitude Test Score", 0, 100, 75, 1)

        with col2:
            softskills = st.slider("Soft Skills Rating", 0.0, 5.0, 4.0, 0.1)
            extracurricular = st.selectbox("Extracurricular Activities", ["Yes", "No"])
            training = st.selectbox("Placement Training", ["Yes", "No"])
            ssc = st.slider("SSC Marks (%)", 0, 100, 70, 1)
            hsc = st.slider("HSC Marks (%)", 0, 100, 75, 1)

        if st.button("Predict Placement Probability"):
            data = {
                "CGPA": [cgpa],
                "Internships": [internships],
                "Projects": [projects],
                "Workshops/Certifications": [workshops],
                "AptitudeTestScore": [aptitude],
                "SoftSkillsRating": [softskills],
                "ExtracurricularActivities": [extracurricular],
                "PlacementTraining": [training],
                "SSC_Marks": [ssc],
                "HSC_Marks": [hsc],
            }
            proba = model.predict_proba(pd.DataFrame(data))[0, 1]
            label = "Placed" if proba >= 0.5 else "NotPlaced"

            st.metric(
                "Placement Probability",
                f"{proba:.2%}",
                help="Predicted probability that the student will be placed.",
            )
            st.write(f"Predicted label: **{label}**")


if __name__ == "__main__":
    main()

