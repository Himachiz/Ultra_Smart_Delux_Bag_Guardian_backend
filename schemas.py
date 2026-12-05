from __future__ import annotations

from typing import Any
from pydantic import BaseModel, Field


class StateUpdateRequest(BaseModel):
    train: int | bool | None = Field(
        default=None,
        description="1 (or true) = Enrollment mode (convert 3-5 clips to master vector), 0 (or false) = Verification mode",
    )
    enroll_profile_id: str | None = Field(
        default=None,
        description="ID of the voice profile to save when train=1",
    )
    enroll_profile_name: str | None = Field(
        default=None,
        description="Display name of the voice profile when train=1",
    )
    target_clips: int | None = Field(
        default=None,
        ge=1,
        le=5,
        description="Number of clips (recommended 3-5) before saving averaged & L2-normalized [192] vector",
    )
    auto_disable_train: bool | None = Field(
        default=None,
        description="Automatically switch train back to 0 once target_clips are collected",
    )
    selected_profile_id: str | None = Field(
        default=None,
        description="Stored voice vector ID selected by the user for verification when train=0",
    )
    target_word: str | None = Field(
        default=None,
        description="Expected spoken word/phrase selected by the user (Thai or English)",
    )
    selected_sound_id: str | None = Field(
        default=None,
        description="Playback sound ID to send back as WAV to ESP32 when verification passes",
    )
    similarity_threshold: float | None = Field(
        default=None,
        ge=-1.0,
        le=1.0,
        description="Cosine similarity threshold for ECAPA-TDNN speaker verification (default 0.55)",
    )
    language: str | None = Field(
        default=None,
        description="Optional STT language hint ('th', 'en', or null for automatic inference)",
    )
    exact_word_match: bool | None = Field(
        default=None,
        description="If true, extracted text must match target_word with no extra surrounding words",
    )


class VerificationResult(BaseModel):
    mode: str = "verify"
    verified: bool
    speaker_match: bool
    word_match: bool
    similarity: float
    similarity_threshold: float
    extracted_text: str
    normalized_text: str
    detected_language: str
    target_word: str
    selected_profile_id: str
    selected_sound_id: str
    play_sound_url: str | None = None
    timestamp: str


class TelemetryCreateRequest(BaseModel):
    source: str = Field(default="gateway01", description="Device or client name")
    event_type: str = Field(default="sensor", description="Category of stored data (e.g. sensor, alert, note)")
    data: dict[str, Any] = Field(description="Arbitrary JSON data to store in SQLite")


class NetpieCommandRequest(BaseModel):
    command: str = Field(
        description='Command to send to ESP32 via NETPIE (e.g. "record start", "record stop", "volume 60", "sound play verified.wav")'
    )
    device_name: str | None = Field(
        default=None,
        description="Optional override for target gateway device name (defaults to NETPIE_DEVICE_NAME)",
    )


