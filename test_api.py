"""Tests unitaires et d'intégration automatisés pour l'API et les modules multimodaux."""

from pathlib import Path
import subprocess

from fastapi.testclient import TestClient
import httpx
import imageio_ffmpeg
from PIL import Image
from pydantic import ValidationError
import pytest

from asr import transcribe_audio
from main import app
from nlp import predict_sentiment
from ocr import extract_text_from_image
from preprocess import clean_text
from schemas import FileUploadValidation, TextPredictRequest

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "dataset_sentiment_ecommerce"
VALID_SENTIMENTS = {"positif", "negatif", "neutre"}


@pytest.fixture(scope="module")
def client() -> TestClient:
    """Client de test FastAPI/httpx avec exécution du cycle de vie lifespan."""
    with TestClient(app) as test_client:
        assert isinstance(test_client, httpx.Client)
        yield test_client


@pytest.fixture(scope="module")
def sample_wav_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Convertit A01.mp3 en fichier .wav réel pour tester le format WAV de l'Étape 2."""
    out_dir = tmp_path_factory.mktemp("audio_wav")
    wav_path = out_dir / "A01.wav"
    mp3_path = DATA_DIR / "audios" / "A01.mp3"
    cmd = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-y",
        "-i", str(mp3_path),
        "-ar", "16000",
        "-ac", "1",
        str(wav_path),
    ]
    subprocess.run(cmd, capture_output=True, check=True)
    return wav_path


def _assert_unified_response(data: dict, expected_source: str) -> None:
    """Vérifie la structure JSON unifiée définie dans l'architecture."""
    assert set(data.keys()) == {"source", "texte_extrait", "sentiment_predit", "confiance"}
    assert data["source"] == expected_source
    assert isinstance(data["texte_extrait"], str) and len(data["texte_extrait"].strip()) > 0
    assert data["sentiment_predit"] in VALID_SENTIMENTS
    assert isinstance(data["confiance"], float)
    assert 0.0 <= data["confiance"] <= 1.0


# --- Tests unitaires des modules ---


def test_clean_text_removes_stopwords_and_keeps_negations() -> None:
    cleaned = clean_text("Le produit NE fonctionne PAS du tout !")
    assert "le" not in cleaned.split()
    assert "ne" in cleaned.split()
    assert "pas" in cleaned.split()


def test_predict_sentiment_unit() -> None:
    sentiment, confiance = predict_sentiment("Excellente qualité, livraison très rapide, je recommande !")
    assert sentiment == "positif"
    assert 0.0 <= confiance <= 1.0


def test_ocr_module_on_dataset_image() -> None:
    texte = extract_text_from_image(DATA_DIR / "images" / "I01.png")
    assert "livraison" in texte.lower() or "produit" in texte.lower()


def test_asr_module_on_dataset_wav(sample_wav_path: Path) -> None:
    texte = transcribe_audio(sample_wav_path)
    assert "commande" in texte.lower() or "produit" in texte.lower()


def test_pydantic_validation_schemas() -> None:
    with pytest.raises(ValidationError):
        TextPredictRequest(texte="   ")

    with pytest.raises(ValidationError):
        FileUploadValidation(
            modality="image",
            filename="virus.exe",
            content_type="application/octet-stream",
            size_bytes=128,
        )

    with pytest.raises(ValidationError):
        FileUploadValidation(
            modality="audio",
            filename="vide.wav",
            content_type="audio/wav",
            size_bytes=0,
        )


# --- Tests d'intégration : 200 OK ---


def test_web_and_docs_available(client: TestClient) -> None:
    assert client.get("/").status_code == 200
    assert client.get("/docs").status_code == 200


def test_health_endpoint(client: TestClient) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] in {"ok", "degraded"}
    assert isinstance(data["model_loaded"], bool)
    assert isinstance(data["ocr_available"], bool)
    assert isinstance(data["whisper_model"], str) and len(data["whisper_model"]) > 0


def test_predict_text_200(client: TestClient) -> None:
    resp = client.post(
        "/predict/text",
        json={"texte": "Article reçu cassé, service client injoignable. Très déçu."},
    )
    assert resp.status_code == 200
    data = resp.json()
    _assert_unified_response(data, "texte")
    assert data["sentiment_predit"] == "negatif"


def test_predict_image_200(client: TestClient) -> None:
    img_path = DATA_DIR / "images" / "I02.png"
    with img_path.open("rb") as f:
        resp = client.post(
            "/predict/image",
            files={"file": ("I02.png", f, "image/png")},
        )
    assert resp.status_code == 200
    data = resp.json()
    _assert_unified_response(data, "image")
    assert data["sentiment_predit"] == "negatif"


def test_predict_audio_wav_and_mp3_200(client: TestClient, sample_wav_path: Path) -> None:
    with sample_wav_path.open("rb") as f:
        resp_wav = client.post(
            "/predict/audio",
            files={"file": ("A01.wav", f, "audio/wav")},
        )
    assert resp_wav.status_code == 200
    data_wav = resp_wav.json()
    _assert_unified_response(data_wav, "audio")
    assert data_wav["sentiment_predit"] == "positif"

    mp3_path = DATA_DIR / "audios" / "A06.mp3"
    with mp3_path.open("rb") as f:
        resp_mp3 = client.post(
            "/predict/audio",
            files={"file": ("A06.mp3", f, "audio/mpeg")},
        )
    assert resp_mp3.status_code == 200
    data_mp3 = resp_mp3.json()
    _assert_unified_response(data_mp3, "audio")
    assert data_mp3["sentiment_predit"] == "neutre"


def test_predict_auto_detection_200(client: TestClient, sample_wav_path: Path) -> None:
    # 1. Texte JSON
    r_text = client.post("/predict", json={"texte": "Superbe qualité, je recommande !"})
    assert r_text.status_code == 200
    _assert_unified_response(r_text.json(), "texte")

    # 2. Texte multipart/form-data
    r_form = client.post("/predict", data={"texte": "Colis livré ce matin, conforme."})
    assert r_form.status_code == 200
    _assert_unified_response(r_form.json(), "texte")

    # 3. Image automatique
    with (DATA_DIR / "images" / "I01.png").open("rb") as f:
        r_img = client.post("/predict", files={"file": ("I01.png", f, "image/png")})
    assert r_img.status_code == 200
    _assert_unified_response(r_img.json(), "image")

    # 4. Audio automatique
    with sample_wav_path.open("rb") as f:
        r_aud = client.post("/predict", files={"file": ("A01.wav", f, "audio/wav")})
    assert r_aud.status_code == 200
    _assert_unified_response(r_aud.json(), "audio")


# --- Tests d'intégration : 422 Unprocessable Entity ---


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"texte": ""},
        {"texte": "   "},
        {"text": "mauvais nom de champ"},
        {"texte": 12345},
    ],
)
def test_predict_text_invalid_422(client: TestClient, payload: dict) -> None:
    resp = client.post("/predict/text", json=payload)
    assert resp.status_code == 422


def test_predict_image_invalid_422(client: TestClient, tmp_path: Path) -> None:
    # 1. Mauvaise extension et MIME
    r_ext = client.post(
        "/predict/image",
        files={"file": ("note.txt", b"bonjour", "text/plain")},
    )
    assert r_ext.status_code == 422

    # 2. Extension .png mais contenu corrompu
    r_corrupt = client.post(
        "/predict/image",
        files={"file": ("fake.png", b"pas une image png", "image/png")},
    )
    assert r_corrupt.status_code == 422

    # 3. Fichier vide (0 octet)
    r_empty = client.post(
        "/predict/image",
        files={"file": ("vide.png", b"", "image/png")},
    )
    assert r_empty.status_code == 422

    # 4. Image blanche sans aucun texte détectable
    blank_path = tmp_path / "blank.png"
    Image.new("RGB", (100, 50), color=(255, 255, 255)).save(blank_path)
    with blank_path.open("rb") as f:
        r_blank = client.post(
            "/predict/image",
            files={"file": ("blank.png", f, "image/png")},
        )
    assert r_blank.status_code == 422

    # 5. Aucun fichier fourni
    assert client.post("/predict/image").status_code == 422


def test_predict_audio_invalid_422(client: TestClient) -> None:
    # 1. Mauvaise extension / MIME
    r_ext = client.post(
        "/predict/audio",
        files={"file": ("avis.txt", b"bonjour", "text/plain")},
    )
    assert r_ext.status_code == 422

    # 2. Extension .wav mais contenu corrompu
    r_corrupt = client.post(
        "/predict/audio",
        files={"file": ("fake.wav", b"not-a-wav-stream", "audio/wav")},
    )
    assert r_corrupt.status_code == 422

    # 3. Fichier vide
    r_empty = client.post(
        "/predict/audio",
        files={"file": ("vide.wav", b"", "audio/wav")},
    )
    assert r_empty.status_code == 422

    # 4. Aucun fichier fourni
    assert client.post("/predict/audio").status_code == 422


def test_predict_auto_invalid_422(client: TestClient) -> None:
    assert client.post("/predict", json={}).status_code == 422
    assert client.post("/predict", json={"texte": "  "}).status_code == 422
    assert (
        client.post(
            "/predict",
            files={"file": ("document.pdf", b"%PDF-1.4", "application/pdf")},
        ).status_code
        == 422
    )
    assert client.post("/predict", content=b"brut", headers={"Content-Type": "text/plain"}).status_code == 422


def test_predict_503_when_backend_unavailable(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    def _boom_ocr(_content: bytes):
        raise RuntimeError("Tesseract OCR indisponible")

    def _boom_asr(_content: bytes, filename: str | None = None):
        raise RuntimeError("Whisper indisponible")

    monkeypatch.setattr("main.predict_from_image", _boom_ocr)
    r_img = client.post(
        "/predict/image",
        files={"file": ("test.png", b"\x89PNG\r\n\x1a\nfake", "image/png")},
    )
    assert r_img.status_code == 503
    assert "indisponible" in r_img.json()["detail"].lower()
    assert "Tesseract" not in r_img.json()["detail"]

    monkeypatch.setattr("main.predict_from_audio", _boom_asr)
    r_aud = client.post(
        "/predict/audio",
        files={"file": ("test.wav", b"RIFF0000WAVE", "audio/wav")},
    )
    assert r_aud.status_code == 503
    assert "indisponible" in r_aud.json()["detail"].lower()
    assert "Whisper" not in r_aud.json()["detail"]
