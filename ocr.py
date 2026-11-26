"""Module de traitement d'images (OCR via pytesseract et Pillow) en cascade avec le modèle texte."""

from io import BytesIO
import os
from pathlib import Path
import shutil

from PIL import Image, UnidentifiedImageError
import pytesseract

from nlp import predict_sentiment


def _configure_tesseract() -> str:
    """Localise et configure l'exécutable Tesseract OCR et son dossier tessdata."""
    candidates = [
        os.environ.get("TESSERACT_CMD", ""),
        shutil.which("tesseract") or "",
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        os.path.join(
            os.environ.get("LOCALAPPDATA", ""),
            "Programs",
            "Tesseract-OCR",
            "tesseract.exe",
        ),
    ]
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            pytesseract.pytesseract.tesseract_cmd = candidate
            tessdata_dir = Path(candidate).parent / "tessdata"
            if tessdata_dir.is_dir() and "TESSDATA_PREFIX" not in os.environ:
                os.environ["TESSDATA_PREFIX"] = str(tessdata_dir)
            return candidate
    raise RuntimeError(
        "Tesseract OCR introuvable. Installez Tesseract et ajoutez-le au PATH "
        "ou définissez la variable d'environnement TESSERACT_CMD."
    )


def _select_ocr_language() -> str:
    """Utilise le pack français 'fra' s'il est installé, sinon 'eng'."""
    try:
        langs = set(pytesseract.get_languages(config=""))
        if "fra" in langs:
            return "fra"
    except Exception:
        pass
    return "eng"


def _open_verified_image(image_source: str | Path | bytes) -> Image.Image:
    """Ouvre et vérifie qu'une image est valide avant l'OCR."""
    try:
        if isinstance(image_source, (str, Path)):
            with Image.open(image_source) as probe:
                probe.verify()
            img = Image.open(image_source)
        else:
            with Image.open(BytesIO(image_source)) as probe:
                probe.verify()
            img = Image.open(BytesIO(image_source))
        return img.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError(f"Fichier image invalide ou corrompu : {exc}") from exc


def extract_text_from_image(image_source: str | Path | bytes) -> str:
    """Extrait le texte brut d'une image via pytesseract."""
    _configure_tesseract()
    img = _open_verified_image(image_source)
    lang = _select_ocr_language()
    extracted = pytesseract.image_to_string(img, lang=lang).strip()
    if not extracted:
        raise ValueError("Aucun texte exploitable n'a pu être extrait de l'image.")
    return extracted


def predict_from_image(image_source: str | Path | bytes) -> tuple[str, str, float]:
    """Exécute la cascade OCR -> classifieur texte sur une image."""
    texte_extrait = extract_text_from_image(image_source)
    sentiment, confiance = predict_sentiment(texte_extrait)
    return texte_extrait, sentiment, confiance
