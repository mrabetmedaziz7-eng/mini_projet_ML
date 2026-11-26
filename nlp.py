"""Chargement du classifieur textuel sérialisé et prédiction de sentiment."""

from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib

from preprocess import clean_text

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
MODEL_PATH = MODELS_DIR / "model.pkl"
VECTORIZER_PATH = MODELS_DIR / "vectorizer.pkl"


@lru_cache(maxsize=1)
def load_artifacts(
    model_path: Path = MODEL_PATH,
    vectorizer_path: Path = VECTORIZER_PATH,
) -> tuple[Any, Any]:
    """Charge une seule fois le modèle et le vectoriseur TF-IDF depuis le disque."""
    if not model_path.exists() or not vectorizer_path.exists():
        raise FileNotFoundError(
            f"Artefacts introuvables ({model_path}, {vectorizer_path}). "
            "Exécutez d'abord 'python train.py'."
        )
    model = joblib.load(model_path)
    vectorizer = joblib.load(vectorizer_path)
    return model, vectorizer


def predict_sentiment(text: str) -> tuple[str, float]:
    """Prédit le sentiment ('positif', 'negatif', 'neutre') et la confiance associée."""
    cleaned = clean_text(text)
    if not cleaned:
        raise ValueError("Le texte ne contient aucun mot exploitable après nettoyage.")
    model, vectorizer = load_artifacts()
    features = vectorizer.transform([cleaned])
    probabilities = model.predict_proba(features)[0]
    best_idx = int(probabilities.argmax())
    label = str(model.classes_[best_idx])
    confidence = round(float(probabilities[best_idx]), 4)
    return label, confidence
