"""Schémas Pydantic pour la validation des requêtes, fichiers entrants et réponses JSON."""

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

MAX_IMAGE_SIZE_BYTES = 10 * 1024 * 1024  # 10 Mo
MAX_AUDIO_SIZE_BYTES = 25 * 1024 * 1024  # 25 Mo

ALLOWED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tiff", ".tif"}
ALLOWED_IMAGE_MIME_TYPES = {
    "image/png",
    "image/jpeg",
    "image/jpg",
    "image/bmp",
    "image/x-ms-bmp",
    "image/webp",
    "image/tiff",
}

ALLOWED_AUDIO_EXTENSIONS = {".wav", ".mp3", ".ogg", ".flac", ".m4a"}
ALLOWED_AUDIO_MIME_TYPES = {
    "audio/wav",
    "audio/x-wav",
    "audio/wave",
    "audio/vnd.wave",
    "audio/mpeg",
    "audio/mp3",
    "audio/ogg",
    "audio/flac",
    "audio/x-flac",
    "audio/mp4",
    "audio/x-m4a",
}


class TextPredictRequest(BaseModel):
    """Charge utile JSON attendue pour la prédiction de sentiment sur un texte."""

    texte: str = Field(..., description="Texte de l'avis client à analyser.")

    @field_validator("texte")
    @classmethod
    def validate_texte_non_vide(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Le champ 'texte' ne peut pas être vide.")
        if len(cleaned) > 10_000:
            raise ValueError("Le texte dépasse la taille maximale autorisée (10 000 caractères).")
        return cleaned


class FileUploadValidation(BaseModel):
    """Validation Pydantic stricte des métadonnées d'un fichier entrant (image ou audio)."""

    modality: Literal["image", "audio"]
    filename: str = Field(..., min_length=1)
    content_type: str | None = None
    size_bytes: int = Field(..., gt=0, description="Taille du fichier en octets (doit être > 0).")

    @model_validator(mode="after")
    def validate_format_mime_and_size(self) -> "FileUploadValidation":
        ext = Path(self.filename).suffix.lower()
        mime = (self.content_type or "").split(";")[0].strip().lower()

        if self.modality == "image":
            if ext not in ALLOWED_IMAGE_EXTENSIONS:
                raise ValueError(
                    f"Extension image non supportée '{ext}'. Formats autorisés : {sorted(ALLOWED_IMAGE_EXTENSIONS)}."
                )
            if mime and mime not in ALLOWED_IMAGE_MIME_TYPES:
                raise ValueError(
                    f"Type MIME image invalide '{mime}'. Types autorisés : {sorted(ALLOWED_IMAGE_MIME_TYPES)}."
                )
            if self.size_bytes > MAX_IMAGE_SIZE_BYTES:
                raise ValueError(
                    f"Fichier image trop volumineux ({self.size_bytes} octets). Limite : {MAX_IMAGE_SIZE_BYTES} octets."
                )
        else:
            if ext not in ALLOWED_AUDIO_EXTENSIONS:
                raise ValueError(
                    f"Extension audio non supportée '{ext}'. Formats autorisés : {sorted(ALLOWED_AUDIO_EXTENSIONS)}."
                )
            if mime and mime not in ALLOWED_AUDIO_MIME_TYPES:
                raise ValueError(
                    f"Type MIME audio invalide '{mime}'. Types autorisés : {sorted(ALLOWED_AUDIO_MIME_TYPES)}."
                )
            if self.size_bytes > MAX_AUDIO_SIZE_BYTES:
                raise ValueError(
                    f"Fichier audio trop volumineux ({self.size_bytes} octets). Limite : {MAX_AUDIO_SIZE_BYTES} octets."
                )
        return self


class PredictionResponse(BaseModel):
    """Réponse JSON unifiée retournée par tous les endpoints de prédiction."""

    source: Literal["texte", "image", "audio"]
    texte_extrait: str
    sentiment_predit: Literal["positif", "negatif", "neutre"]
    confiance: float = Field(..., ge=0.0, le=1.0)


class HealthResponse(BaseModel):
    """État de santé de l'API et disponibilité des briques d'inférence."""

    status: Literal["ok", "degraded"]
    model_loaded: bool
    ocr_available: bool
    whisper_model: str
