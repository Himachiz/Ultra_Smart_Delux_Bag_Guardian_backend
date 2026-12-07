from __future__ import annotations

import logging
import re
import threading
import unicodedata
from typing import Any

import numpy as np

from config import (
    ECAPA_MODEL_SOURCE,
    EMBEDDING_DIM,
    MODELS_DIR,
    TARGET_SAMPLE_RATE,
    WHISPER_MODEL_SIZE,
)

logger = logging.getLogger(__name__)

_THAI_CHAR_RE = re.compile(r"[\u0E00-\u0E7F]")
_LATIN_CHAR_RE = re.compile(r"[A-Za-z]")


def l2_normalize(vector: np.ndarray) -> np.ndarray:
    """L2-normalize a 1D vector into float32 unit length."""
    vec = np.asarray(vector, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(vec))
    if norm > 1e-12:
        vec = vec / norm
    return vec.astype(np.float32)


def average_and_l2_norm(vectors: list[np.ndarray] | np.ndarray) -> np.ndarray:
    """
    Phase 1 diagram step:
    3-5x [192] float -> Average & L2-Norm -> 1x [192] float32 (~768 B).
    """
    stacked = np.stack([l2_normalize(v) for v in vectors], axis=0).astype(np.float32)
    mean_vec = np.mean(stacked, axis=0)
    master = l2_normalize(mean_vec)
    if master.shape != (EMBEDDING_DIM,):
        raise ValueError(f"Expected master vector shape ({EMBEDDING_DIM},), got {master.shape}")
    return master


def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Compute cosine similarity in [-1.0, 1.0] between two [192] vectors."""
    a = l2_normalize(vec_a)
    b = l2_normalize(vec_b)
    return float(np.clip(np.dot(a, b), -1.0, 1.0))


def normalize_text(text: str) -> str:
    """Normalize Thai & English text by lowercasing and stripping punctuation."""
    normalized = unicodedata.normalize("NFC", text or "").lower().strip()
    # Keep letters, marks (critical for Thai vowels/tone marks!), numbers, and spaces
    cleaned_chars = [
        ch if unicodedata.category(ch)[0] in ("L", "M", "N") or ch.isspace() else " "
        for ch in normalized
    ]
    return " ".join("".join(cleaned_chars).split())


def infer_language_hint(target_word: str | None, explicit_language: str | None = None) -> str | None:
    """Infer 'th' or 'en' from target_word if no explicit language is set."""
    if explicit_language and explicit_language.lower() not in ("auto", "none", ""):
        return explicit_language.lower()
    if not target_word:
        return None
    has_thai = bool(_THAI_CHAR_RE.search(target_word))
    has_latin = bool(_LATIN_CHAR_RE.search(target_word))
    if has_thai and not has_latin:
        return "th"
    if has_latin and not has_thai:
        return "en"
    return None


def check_word_match(extracted_text: str, target_word: str, exact_only: bool = False) -> bool:
    """Compare STT extracted text against user-selected target word/phrase (Thai & English)."""
    norm_extracted = normalize_text(extracted_text)
    norm_target = normalize_text(target_word)

    if not norm_target:
        return True
    if not norm_extracted:
        return False

    if norm_extracted == norm_target:
        return True

    # Compact comparison without spaces (handles Thai word-segmentation differences)
    compact_extracted = norm_extracted.replace(" ", "")
    compact_target = norm_target.replace(" ", "")
    if compact_extracted == compact_target:
        return True

    if exact_only:
        return False

    # If target contains Thai characters, substring match on normalized text
    if _THAI_CHAR_RE.search(norm_target):
        return compact_target in compact_extracted

    # For English/space-delimited words, match whole token sequence so "open" matches
    # "please open" or "open now", without falsely matching "unopened"
    extracted_tokens = norm_extracted.split()
    target_tokens = norm_target.split()
    n = len(target_tokens)
    for i in range(len(extracted_tokens) - n + 1):
        if extracted_tokens[i : i + n] == target_tokens:
            return True
    return False


class AudioMLPipeline:
    """Lazy-loaded singleton wrapper around SpeechBrain ECAPA-TDNN and Faster-Whisper."""

    def __init__(self) -> None:
        self._ecapa: Any = None
        self._whisper: Any = None
        self._lock = threading.Lock()

    def _get_device(self) -> str:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"

    def _load_ecapa(self) -> Any:
        if self._ecapa is not None:
            return self._ecapa
        with self._lock:
            if self._ecapa is not None:
                return self._ecapa

            import torch
            from speechbrain.inference.speaker import EncoderClassifier
            from speechbrain.utils.fetching import LocalStrategy

            device = self._get_device()
            save_dir = MODELS_DIR / "spkrec-ecapa-voxceleb"
            save_dir.mkdir(parents=True, exist_ok=True)
            logger.info("Loading ECAPA-TDNN model (%s) on %s...", ECAPA_MODEL_SOURCE, device)
            self._ecapa = EncoderClassifier.from_hparams(
                source=ECAPA_MODEL_SOURCE,
                savedir=str(save_dir),
                run_opts={"device": device},
                local_strategy=LocalStrategy.COPY,
            )
            logger.info("ECAPA-TDNN loaded successfully.")
            return self._ecapa

    def _load_whisper(self) -> Any:
        if self._whisper is not None:
            return self._whisper
        with self._lock:
            if self._whisper is not None:
                return self._whisper

            from faster_whisper import WhisperModel

            device = self._get_device()
            compute_type = "float16" if device == "cuda" else "int8"
            whisper_dir = MODELS_DIR / "faster-whisper"
            whisper_dir.mkdir(parents=True, exist_ok=True)
            logger.info(
                "Loading Faster-Whisper (%s, %s) on %s...",
                WHISPER_MODEL_SIZE,
                compute_type,
                device,
            )
            self._whisper = WhisperModel(
                WHISPER_MODEL_SIZE,
                device=device,
                compute_type=compute_type,
                download_root=str(whisper_dir),
            )
            logger.info("Faster-Whisper loaded successfully.")
            return self._whisper

    def extract_embedding(self, waveform_16k: np.ndarray) -> np.ndarray:
        """Run ECAPA-TDNN on 16kHz mono float32 audio and return a [192] float32 vector."""
        import torch

        audio = np.asarray(waveform_16k, dtype=np.float32)
        # Cap ECAPA-TDNN input to the loudest 8-second window so >10s recordings don't spike VM CPU/RAM
        max_samples = 8 * TARGET_SAMPLE_RATE
        if audio.size > max_samples:
            step = TARGET_SAMPLE_RATE // 2
            best_idx = 0
            best_energy = -1.0
            for start in range(0, audio.size - max_samples + 1, step):
                energy = float(np.dot(audio[start : start + max_samples], audio[start : start + max_samples]))
                if energy > best_energy:
                    best_energy = energy
                    best_idx = start
            audio = audio[best_idx : best_idx + max_samples]

        classifier = self._load_ecapa()
        tensor = torch.from_numpy(audio).unsqueeze(0)
        with torch.no_grad():
            emb = classifier.encode_batch(tensor)
        vec = emb.squeeze().detach().cpu().numpy().astype(np.float32).reshape(-1)
        if vec.shape != (EMBEDDING_DIM,):
            raise RuntimeError(f"ECAPA-TDNN returned unexpected shape {vec.shape}")
        return vec

    def transcribe(
        self,
        waveform_16k: np.ndarray,
        language: str | None = None,
        target_word: str | None = None,
    ) -> dict[str, Any]:
        """Extract spoken words from 16kHz mono float32 audio using Faster-Whisper."""
        model = self._load_whisper()
        audio = np.asarray(waveform_16k, dtype=np.float32)
        lang_hint = infer_language_hint(target_word=target_word, explicit_language=language)

        segments, info = model.transcribe(
            audio,
            language=lang_hint,
            beam_size=2,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 250},
            condition_on_previous_text=False,
        )
        text = " ".join(seg.text.strip() for seg in segments).strip()

        # Fallback without VAD if VAD trimmed a quiet/short ESP32 mic clip
        if not text and audio.size >= int(0.15 * TARGET_SAMPLE_RATE):
            segments, info = model.transcribe(
                audio,
                language=lang_hint,
                beam_size=2,
                vad_filter=False,
                condition_on_previous_text=False,
            )
            text = " ".join(seg.text.strip() for seg in segments).strip()

        return {
            "text": text,
            "normalized_text": normalize_text(text),
            "language": info.language,
            "language_probability": round(float(info.language_probability), 4),
        }


ml_pipeline = AudioMLPipeline()
