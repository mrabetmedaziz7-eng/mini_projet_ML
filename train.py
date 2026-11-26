"""Script d'entraînement, d'évaluation comparative et de persistance du classifieur texte (Étape 1)."""

import argparse
from pathlib import Path
import re

import joblib
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from preprocess import clean_text

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "dataset_sentiment_ecommerce"
MODELS_DIR = BASE_DIR / "models"
LABELS = ["positif", "negatif", "neutre"]


def build_pipeline_components() -> tuple[TfidfVectorizer, LogisticRegression]:
    """Construit le vectoriseur TF-IDF et le classifieur Régression Logistique retenu."""
    vectorizer = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(2, 4),
        sublinear_tf=True,
    )
    model = LogisticRegression(
        C=5.0,
        max_iter=1000,
        random_state=42,
    )
    return vectorizer, model


def build_candidate_pipelines() -> dict[str, Pipeline]:
    """Construit les modèles candidats (Régression Logistique vs SVM) pour comparaison."""
    return {
        "LogisticRegression (C=5.0)": Pipeline([
            ("vec", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True)),
            ("clf", LogisticRegression(C=5.0, max_iter=1000, random_state=42)),
        ]),
        "SVM Linéaire calibré (C=1.0)": Pipeline([
            ("vec", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True)),
            ("clf", CalibratedClassifierCV(LinearSVC(C=1.0, random_state=42), cv=4)),
        ]),
    }


def word_error_rate(reference: str, hypothesis: str) -> float:
    """Calcule le WER normalisé (minuscules, sans ponctuation, € -> euros)."""
    def _normalize_words(text: str) -> list[str]:
        norm = text.lower().replace("€", " euros ")
        norm = re.sub(r"[^a-zàâäéèêëïîôöùûüç0-9\s]", " ", norm)
        return norm.split()

    ref_words = _normalize_words(reference)
    hyp_words = _normalize_words(hypothesis)
    if not ref_words:
        return 0.0 if not hyp_words else 1.0

    dp = [[0] * (len(hyp_words) + 1) for _ in range(len(ref_words) + 1)]
    for i in range(len(ref_words) + 1):
        dp[i][0] = i
    for j in range(len(hyp_words) + 1):
        dp[0][j] = j

    for i in range(1, len(ref_words) + 1):
        for j in range(1, len(hyp_words) + 1):
            cost = 0 if ref_words[i - 1] == hyp_words[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    return dp[len(ref_words)][len(hyp_words)] / len(ref_words)


def evaluate_text_model(texts: list[str], labels: list[str]) -> None:
    """Évalue le modèle sur un split stratifié puis compare Régression Logistique vs SVM en CV sans fuite."""
    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.25, stratify=labels, random_state=42
    )
    vec_split, clf_split = build_pipeline_components()
    split_pipe = Pipeline([("vec", vec_split), ("clf", clf_split)])
    split_pipe.fit(X_train, y_train)
    y_pred_split = split_pipe.predict(X_test)

    print("=== Évaluation sur jeu de test (split stratifié 75% / 25%) ===")
    print(f"Accuracy : {accuracy_score(y_test, y_pred_split):.2%}")
    print(f"Macro-F1 : {f1_score(y_test, y_pred_split, labels=LABELS, average='macro', zero_division=0):.3f}")
    print("Matrice de confusion (positif, negatif, neutre) :")
    print(confusion_matrix(y_test, y_pred_split, labels=LABELS))
    print("\nRapport de classification :")
    print(classification_report(y_test, y_pred_split, labels=LABELS, zero_division=0))

    skf = StratifiedKFold(n_splits=4, shuffle=True, random_state=42)
    print("=== Comparaison en validation croisée stratifiée 4-fold (Pipeline sans fuite) ===")
    candidates = build_candidate_pipelines()
    best_preds: list[str] | None = None
    for name, pipe in candidates.items():
        y_pred_cv = cross_val_predict(pipe, texts, labels, cv=skf)
        acc = accuracy_score(labels, y_pred_cv)
        mf1 = f1_score(labels, y_pred_cv, labels=LABELS, average="macro", zero_division=0)
        print(f"- {name:32s} | Accuracy = {acc:.2%} | Macro-F1 = {mf1:.3f}")
        if best_preds is None:
            best_preds = y_pred_cv

    assert best_preds is not None
    print("\nMatrice de confusion CV — modèle retenu (positif, negatif, neutre) :")
    print(confusion_matrix(labels, best_preds, labels=LABELS))
    print("\nRapport de classification CV — modèle retenu :")
    print(classification_report(labels, best_preds, labels=LABELS, zero_division=0))


def evaluate_multimodal_cascade() -> None:
    """Évalue la cascade complète sur les images (OCR) et les audios (ASR + WER + propagation)."""
    from asr import predict_from_audio
    from nlp import predict_sentiment
    from ocr import predict_from_image

    df_img = pd.read_csv(DATA_DIR / "images.csv", encoding="utf-8")
    try:
        img_preds = []
        img_ref_preds = []
        img_propagated = 0
        for _, row in df_img.iterrows():
            ref_pred, _ = predict_sentiment(str(row["texte_attendu_ocr"]))
            img_ref_preds.append(ref_pred)
            _, pred, _ = predict_from_image(DATA_DIR / "images" / str(row["fichier"]))
            img_preds.append(pred)
            if ref_pred == row["sentiment_ref"] and pred != row["sentiment_ref"]:
                img_propagated += 1

        print("\n=== Évaluation cascade Image (OCR pytesseract -> Modèle texte) ===")
        print(f"Accuracy texte référence ({len(df_img)}) : {accuracy_score(df_img['sentiment_ref'], img_ref_preds):.2%}")
        print(
            f"Accuracy cascade OCR ({len(df_img)})     : {accuracy_score(df_img['sentiment_ref'], img_preds):.2%} "
            f"| Macro-F1 : {f1_score(df_img['sentiment_ref'], img_preds, labels=LABELS, average='macro', zero_division=0):.3f}"
        )
        print(f"Erreurs propagées par l'OCR     : {img_propagated}/{len(df_img)}")
        print(confusion_matrix(df_img["sentiment_ref"], img_preds, labels=LABELS))
        print(classification_report(df_img["sentiment_ref"], img_preds, labels=LABELS, zero_division=0))
    except RuntimeError as exc:
        print(f"\n[AVERTISSEMENT] Évaluation Image ignorée : {exc}")

    df_aud = pd.read_csv(DATA_DIR / "audios.csv", encoding="utf-8")
    aud_preds = []
    aud_ref_preds = []
    wers = []
    aud_propagated = 0
    for _, row in df_aud.iterrows():
        fichier = str(row["fichier"])
        audio_path = DATA_DIR / "audios" / fichier
        if not audio_path.exists():
            audio_path = DATA_DIR / "audios" / fichier.replace(".wav", ".mp3")
        ref_text = str(row["transcription_reference"])
        ref_pred, _ = predict_sentiment(ref_text)
        aud_ref_preds.append(ref_pred)

        hyp_text, pred, _ = predict_from_audio(audio_path)
        aud_preds.append(pred)
        wers.append(word_error_rate(ref_text, hyp_text))
        if ref_pred == row["sentiment_ref"] and pred != row["sentiment_ref"]:
            aud_propagated += 1

    print("\n=== Évaluation cascade Audio (ASR Whisper -> Modèle texte) ===")
    print(f"WER moyen Whisper               : {sum(wers) / len(wers):.3f}")
    print(f"Accuracy texte référence ({len(df_aud)}) : {accuracy_score(df_aud['sentiment_ref'], aud_ref_preds):.2%}")
    print(
        f"Accuracy cascade ASR ({len(df_aud)})     : {accuracy_score(df_aud['sentiment_ref'], aud_preds):.2%} "
        f"| Macro-F1 : {f1_score(df_aud['sentiment_ref'], aud_preds, labels=LABELS, average='macro', zero_division=0):.3f}"
    )
    print(f"Erreurs propagées par l'ASR     : {aud_propagated}/{len(df_aud)}")
    print(confusion_matrix(df_aud["sentiment_ref"], aud_preds, labels=LABELS))
    print(classification_report(df_aud["sentiment_ref"], aud_preds, labels=LABELS, zero_division=0))


def train_and_save(eval_multimodal: bool = False) -> None:
    """Charge textes.csv, évalue et sauvegarde model.pkl et vectorizer.pkl."""
    df_text = pd.read_csv(DATA_DIR / "textes.csv", encoding="utf-8")
    cleaned_texts = [clean_text(t) for t in df_text["texte"].astype(str)]
    labels = df_text["sentiment_ref"].astype(str).tolist()

    evaluate_text_model(cleaned_texts, labels)

    vectorizer, model = build_pipeline_components()
    X_vec = vectorizer.fit_transform(cleaned_texts)
    model.fit(X_vec, labels)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODELS_DIR / "model.pkl")
    joblib.dump(vectorizer, MODELS_DIR / "vectorizer.pkl")
    print(f"Artefacts sauvegardés dans : {MODELS_DIR}")

    if eval_multimodal:
        evaluate_multimodal_cascade()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Entraînement du classifieur de sentiment.")
    parser.add_argument(
        "--eval-multimodal",
        action="store_true",
        help="Évalue également les pipelines OCR (images/) et ASR (audios/).",
    )
    args = parser.parse_args()
    train_and_save(eval_multimodal=args.eval_multimodal)
