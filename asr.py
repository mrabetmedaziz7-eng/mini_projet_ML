"""Module de transcription audio (ASR via openai-whisper) en cascade avec le modèle texte."""

from functools import lru_cache
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import imageio_ffmpeg
import numpy as np

from nlp import predict_sentiment

SAMPLE_RATE = 16_000


def _get_ffmpeg_executable() -> str:
    """Retourne le chemin vers ffmpeg (via imageio-ffmpeg ou PATH système)."""
    system_ffmpeg = shutil.which("ffmpeg")
    if system_ffmpeg:
        return system_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


@lru_cache(maxsize=1)
def _load_whisper_model(model_name: str = "base"):
    """Charge une seule fois le modèle Whisper en mémoire (import paresseux de PyTorch/Whisper)."""
    import whisper

    return whisper.load_model(model_name)


def _decode_audio_to_pcm(audio_path: Path) -> np.ndarray:
    """Décode un fichier audio (.wav, .mp3, etc.) en PCM mono 16 kHz float32."""
    cmd = [
        _get_ffmpeg_executable(),
        "-nostdin",
        "-threads", "0",
        "-i", str(audio_path),
        "-f", "s16le",
        "-ac", "1",
        "-acodec", "pcm_s16le",
        "-ar", str(SAMPLE_RATE),
        "-",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, check=True)
    except subprocess.CalledProcessError as exc:
        raise ValueError("Fichier audio invalide, corrompu ou format non décodable.") from exc

    if not proc.stdout:
        raise ValueError("Le fichier audio ne contient aucune piste sonore décodable.")
    return np.frombuffer(proc.stdout, np.int16).flatten().astype(np.float32) / 32768.0


def transcribe_audio(audio_source: str | Path | bytes, filename: str | None = None) -> str:
    """Transcrit un fichier audio (.wav, .mp3, ...) en texte français via Whisper."""
    if isinstance(audio_source, (str, Path)):
        path = Path(audio_source)
        if not path.is_file():
            raise FileNotFoundError(f"Fichier audio introuvable : {path}")
        audio_array = _decode_audio_to_pcm(path)
    else:
        suffix = Path(filename).suffix if filename else ".wav"
        tmp_path: str | None = None
        try:
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                tmp.write(audio_source)
                tmp_path = tmp.name
            audio_array = _decode_audio_to_pcm(Path(tmp_path))
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.unlink(tmp_path)

    model = _load_whisper_model(os.environ.get("WHISPER_MODEL", "base"))
    result = model.transcribe(audio_array, language="fr", fp16=False)
    texte = str(result.get("text", "")).strip()
    if not texte:
        raise ValueError("Aucun texte n'a pu être transcrit depuis le fichier audio.")
    return texte


def predict_from_audio(
    audio_source: str | Path | bytes,
    filename: str | None = None,
) -> tuple[str, str, float]:
    """Exécute la cascade ASR -> classifieur texte sur un fichier audio."""
    texte_extrait = transcribe_audio(audio_source, filename=filename)
    sentiment, confiance = predict_sentiment(texte_extrait)
    return texte_extrait, sentiment, confiance
