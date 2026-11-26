"""Application API REST FastAPI pour le Classifieur de Sentiment Multi-source."""

from contextlib import asynccontextmanager
import logging
import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError

from asr import predict_from_audio
from nlp import load_artifacts, predict_sentiment
from ocr import _configure_tesseract, predict_from_image
from schemas import (
    ALLOWED_AUDIO_EXTENSIONS,
    ALLOWED_AUDIO_MIME_TYPES,
    ALLOWED_IMAGE_EXTENSIONS,
    ALLOWED_IMAGE_MIME_TYPES,
    MAX_AUDIO_SIZE_BYTES,
    MAX_IMAGE_SIZE_BYTES,
    FileUploadValidation,
    HealthResponse,
    PredictionResponse,
    TextPredictRequest,
)

logger = logging.getLogger("sentiment_api")

BASE_DIR = Path(__file__).resolve().parent
WEB_DIR = BASE_DIR / "web"


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Précharge les artefacts scikit-learn au démarrage de l'API."""
    try:
        load_artifacts()
    except FileNotFoundError as exc:
        logger.warning("Artefacts NLP indisponibles au démarrage : %s", exc)
    yield


app = FastAPI(
    title="Classifieur de Sentiment Multi-source",
    description=(
        "API REST d'analyse de sentiment e-commerce en cascade "
        "(Texte, Image via OCR pytesseract, Audio via transcription Whisper)."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

if WEB_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


def _raise_422(exc: Exception) -> None:
    """Convertit les erreurs de validation Pydantic ou métier en HTTP 422."""
    if isinstance(exc, ValidationError):
        detail = [
            {"loc": list(err.get("loc", ())), "msg": err.get("msg", ""), "type": err.get("type", "")}
            for err in exc.errors()
        ]
        raise HTTPException(status_code=422, detail=detail) from exc
    raise HTTPException(status_code=422, detail=str(exc)) from exc


def _raise_503(service_label: str, exc: Exception) -> None:
    """Journalise l'erreur interne et renvoie une erreur 503 générique au client."""
    logger.exception("Panne du service %s : %s", service_label, exc)
    raise HTTPException(
        status_code=503,
        detail=f"Service {service_label} temporairement indisponible.",
    ) from exc


async def _read_upload_with_limit(file: UploadFile, max_bytes: int, modality: str) -> bytes:
    """Lit un fichier entrant par blocs en rejetant immédiatement les fichiers trop volumineux."""
    if file.size is not None and file.size > max_bytes:
        raise HTTPException(
            status_code=422,
            detail=f"Fichier {modality} trop volumineux ({file.size} octets). Limite : {max_bytes} octets.",
        )
    chunks: list[bytes] = []
    total = 0
    while chunk := await file.read(1024 * 1024):
        total += len(chunk)
        if total > max_bytes:
            raise HTTPException(
                status_code=422,
                detail=f"Fichier {modality} trop volumineux (> {max_bytes} octets).",
            )
        chunks.append(chunk)
    return b"".join(chunks)


def _detect_file_modality(filename: str, content_type: str | None) -> str:
    """Détecte automatiquement si un fichier uploadé est une image ou un audio."""
    ext = Path(filename).suffix.lower()
    mime = (content_type or "").split(";")[0].strip().lower()

    if ext in ALLOWED_IMAGE_EXTENSIONS or mime in ALLOWED_IMAGE_MIME_TYPES or mime.startswith("image/"):
        return "image"
    if ext in ALLOWED_AUDIO_EXTENSIONS or mime in ALLOWED_AUDIO_MIME_TYPES or mime.startswith("audio/"):
        return "audio"
    raise HTTPException(
        status_code=422,
        detail=(
            f"Type de fichier non reconnu (extension='{ext}', MIME='{mime}'). "
            "Formats acceptés : image (.png, .jpg, ...) ou audio (.wav, .mp3, ...)."
        ),
    )


async def _handle_image_upload(file: UploadFile) -> PredictionResponse:
    """Valide et traite un fichier image via la cascade OCR -> modèle texte."""
    content = await _read_upload_with_limit(file, MAX_IMAGE_SIZE_BYTES, "image")
    try:
        FileUploadValidation(
            modality="image",
            filename=file.filename or "",
            content_type=file.content_type,
            size_bytes=len(content),
        )
    except ValidationError as exc:
        _raise_422(exc)

    try:
        texte_extrait, sentiment, confiance = predict_from_image(content)
    except ValueError as exc:
        _raise_422(exc)
    except Exception as exc:
        _raise_503("OCR / classification", exc)

    return PredictionResponse(
        source="image",
        texte_extrait=texte_extrait,
        sentiment_predit=sentiment,
        confiance=confiance,
    )


async def _handle_audio_upload(file: UploadFile) -> PredictionResponse:
    """Valide et traite un fichier audio via la cascade ASR -> modèle texte."""
    content = await _read_upload_with_limit(file, MAX_AUDIO_SIZE_BYTES, "audio")
    try:
        FileUploadValidation(
            modality="audio",
            filename=file.filename or "",
            content_type=file.content_type,
            size_bytes=len(content),
        )
    except ValidationError as exc:
        _raise_422(exc)

    try:
        texte_extrait, sentiment, confiance = predict_from_audio(
            content, filename=file.filename
        )
    except ValueError as exc:
        _raise_422(exc)
    except Exception as exc:
        _raise_503("ASR / classification", exc)

    return PredictionResponse(
        source="audio",
        texte_extrait=texte_extrait,
        sentiment_predit=sentiment,
        confiance=confiance,
    )


@app.get("/", include_in_schema=False)
def serve_web_app() -> FileResponse:
    """Sert la mini-application web de test statique HTML/JS."""
    index_path = WEB_DIR / "index.html"
    if not index_path.is_file():
        raise HTTPException(status_code=404, detail="Interface web introuvable.")
    return FileResponse(index_path)


@app.get("/health", response_model=HealthResponse, summary="État de santé de l'API")
def health() -> HealthResponse:
    """Vérifie le chargement des modèles NLP et la disponibilité de Tesseract OCR."""
    model_loaded = True
    try:
        load_artifacts()
    except Exception:
        model_loaded = False

    ocr_available = True
    try:
        _configure_tesseract()
    except Exception:
        ocr_available = False

    status = "ok" if (model_loaded and ocr_available) else "degraded"
    return HealthResponse(
        status=status,
        model_loaded=model_loaded,
        ocr_available=ocr_available,
        whisper_model=os.environ.get("WHISPER_MODEL", "base"),
    )


@app.post("/predict/text", response_model=PredictionResponse, summary="Prédiction depuis un texte")
def predict_text(payload: TextPredictRequest) -> PredictionResponse:
    """Prédit le sentiment d'un avis client fourni sous forme de texte JSON."""
    try:
        sentiment, confiance = predict_sentiment(payload.texte)
    except ValueError as exc:
        _raise_422(exc)
    except Exception as exc:
        _raise_503("classification texte", exc)
    return PredictionResponse(
        source="texte",
        texte_extrait=payload.texte,
        sentiment_predit=sentiment,
        confiance=confiance,
    )


@app.post("/predict/image", response_model=PredictionResponse, summary="Prédiction depuis une image (OCR)")
async def predict_image(file: UploadFile = File(...)) -> PredictionResponse:
    """Extrait le texte d'une image via pytesseract puis prédit le sentiment."""
    return await _handle_image_upload(file)


@app.post("/predict/audio", response_model=PredictionResponse, summary="Prédiction depuis un audio (ASR)")
async def predict_audio(file: UploadFile = File(...)) -> PredictionResponse:
    """Transcrit un fichier audio (.wav, .mp3, ...) puis prédit le sentiment."""
    return await _handle_audio_upload(file)


@app.post(
    "/predict",
    response_model=PredictionResponse,
    summary="Prédiction avec détection automatique du type",
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {
                "application/json": {
                    "schema": {"$ref": "#/components/schemas/TextPredictRequest"}
                },
                "multipart/form-data": {
                    "schema": {
                        "type": "object",
                        "properties": {
                            "texte": {"type": "string"},
                            "file": {"type": "string", "format": "binary"},
                        },
                    }
                },
            },
        }
    },
)
async def predict_auto(request: Request) -> PredictionResponse:
    """Détecte automatiquement la modalité (texte, image ou audio) et retourne la prédiction unifiée."""
    content_type = request.headers.get("content-type", "").lower()

    if "application/json" in content_type:
        try:
            body: Any = await request.json()
            payload = TextPredictRequest.model_validate(body)
        except Exception as exc:
            _raise_422(exc)
        return predict_text(payload)

    if "multipart/form-data" in content_type or "application/x-www-form-urlencoded" in content_type:
        form = await request.form()
        uploaded = form.get("file")
        if uploaded is not None and hasattr(uploaded, "read"):
            modality = _detect_file_modality(
                getattr(uploaded, "filename", "") or "",
                getattr(uploaded, "content_type", None),
            )
            if modality == "image":
                return await _handle_image_upload(uploaded)
            return await _handle_audio_upload(uploaded)

        texte_val = form.get("texte")
        if texte_val is not None:
            try:
                payload = TextPredictRequest(texte=str(texte_val))
            except ValidationError as exc:
                _raise_422(exc)
            return predict_text(payload)

        raise HTTPException(
            status_code=422,
            detail="Fournissez un champ 'texte' ou un fichier ('file') image/audio.",
        )

    raise HTTPException(
        status_code=422,
        detail="Content-Type non supporté. Utilisez application/json ou multipart/form-data.",
    )
