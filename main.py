from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
import json
import logging
import secrets
from typing import Annotated, Any, Literal
from urllib.parse import quote
from urllib.request import Request as UrlRequest, urlopen

from fastapi import (
    APIRouter,
    Depends,
    FastAPI,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    Response,
    Security,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
    status,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader
from starlette.requests import ClientDisconnect

from audio_utils import InvalidAudioError, load_wav_bytes_to_16k_mono
from config import ALLOWED_ORIGINS, API_KEY, DISCORD_WEBHOOK_URL, ENABLE_DOCS
from ml_models import check_word_match, cosine_similarity, ml_pipeline
from schemas import StateUpdateRequest
from store import store

LOCAL_TZ = timezone(timedelta(hours=7))  # Thailand ICT (UTC+7)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("backend")

api_key_header = APIKeyHeader(name="x-api-key", auto_error=False)


def verify_api_key(
    request: Request,
    provided_key: Annotated[str | None, Security(api_key_header)] = None,
) -> str:
    """Require a valid secret password in the `x-api-key` header for every HTTP request."""
    if not API_KEY:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Server misconfigured: API_KEY environment variable is not set.",
        )
    if not provided_key or not secrets.compare_digest(provided_key, API_KEY):
        client_ip = request.client.host if request.client else "unknown"
        logger.warning("Rejected unauthorized request from %s to %s", client_ip, request.url.path)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing x-api-key header.",
        )
    return provided_key


class RealtimeHub:
    """Broadcasts state and audio verification/enrollment events to live WebSockets."""

    def __init__(self) -> None:
        self._clients: set[WebSocket] = set()

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        self._clients.add(ws)

    def disconnect(self, ws: WebSocket) -> None:
        self._clients.discard(ws)

    async def broadcast(self, event_type: str, payload: dict[str, Any]) -> None:
        if not self._clients:
            return
        message = {"type": event_type, **payload}
        stale: list[WebSocket] = []
        for client in list(self._clients):
            try:
                await client.send_json(message)
            except Exception:
                stale.append(client)
        for dead in stale:
            self._clients.discard(dead)


hub = RealtimeHub()

app = FastAPI(
    title="ESP32 Voice Vector & Keyword Verification Backend",
    description=(
        "FastAPI backend for Phase 1 Multi-Clip Enrollment (ECAPA-TDNN -> Average & L2-Norm [192] .npy), "
        "Phase 2 Speaker + Spoken-Word Verification (Faster-Whisper Thai/English) returning WAV playback to ESP32, "
        "and real-time WebSocket updates."
    ),
    version="1.3.0",
    docs_url="/docs" if ENABLE_DOCS else None,
    redoc_url="/redoc" if ENABLE_DOCS else None,
    openapi_url="/openapi.json" if ENABLE_DOCS else None,
)

router = APIRouter(dependencies=[Depends(verify_api_key)])

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["*", "x-api-key", "Content-Type"],
    expose_headers=[
        "X-Verified",
        "X-Similarity",
        "X-Speaker-Match",
        "X-Word-Match",
        "X-Transcript",
        "X-Sound-Id",
    ],
)


def _utc_now() -> str:
    return datetime.now(LOCAL_TZ).isoformat()


def _snapshot() -> dict[str, Any]:
    return {
        "state": store.get_state(),
        "profiles": store.list_profiles(),
        "sounds": store.list_sounds(),
    }


async def _send_discord_unauthorized_alert() -> None:
    """Send a generic optional Discord alert without exposing verification details."""
    if not DISCORD_WEBHOOK_URL:
        return

    payload = {"content": "BAGGUARD alert: unauthorized access detected."}

    def _post() -> None:
        body = json.dumps(payload).encode("utf-8")
        request = UrlRequest(
            DISCORD_WEBHOOK_URL,
            data=body,
            headers={"Content-Type": "application/json", "User-Agent": "BAGGUARD/1.0"},
            method="POST",
        )
        with urlopen(request, timeout=10) as response:
            response.read()

    try:
        await asyncio.to_thread(_post)
    except Exception:
        logger.exception("Failed to send unauthorized alert to Discord")


async def _extract_wav_bytes_from_request(
    request: Request,
    file: UploadFile | None = None,
) -> bytes:
    """
    Accept WAV audio from either:
    1) multipart/form-data (`file` field - Swagger UI, frontend, curl -F)
    2) raw HTTP POST body (`Content-Type: audio/wav` or `application/octet-stream` - ESP32 HTTPClient)
    """
    try:
        if file is not None:
            return await file.read()

        content_type = (request.headers.get("content-type") or "").lower()
        if "multipart/form-data" in content_type:
            form = await request.form()
            for item in form.values():
                if hasattr(item, "read"):
                    return await item.read()  # type: ignore[no-any-return]
            raise HTTPException(status_code=400, detail="Multipart request missing WAV 'file' field.")

        body = await request.body()
    except ClientDisconnect as exc:
        client_ip = request.client.host if request.client else "unknown"
        logger.warning("ESP32/client (%s) disconnected mid-upload before WAV finished.", client_ip)
        raise HTTPException(status_code=499, detail="Client disconnected during audio upload.") from exc
    if not body:
        raise HTTPException(
            status_code=400,
            detail="Empty request body. Send raw audio/wav bytes or multipart/form-data 'file'.",
        )
    return body


# =====================================================================
# Real-Time WebSocket (`/ws` & `/api/ws`)
# =====================================================================
@app.websocket("/ws")
@app.websocket("/api/ws")
async def realtime_websocket(ws: WebSocket) -> None:
    """
    Real-time WebSocket stream for the frontend.
    Authenticate via header `x-api-key` OR query param `?api_key=<secret>` (for browser WebSockets).
    """
    provided = ws.headers.get("x-api-key") or ws.query_params.get("api_key")
    if not API_KEY or not provided or not secrets.compare_digest(provided, API_KEY):
        await ws.close(code=1008, reason="Invalid or missing API key")
        return

    await hub.connect(ws)
    try:
        await ws.send_json({"type": "init", **_snapshot()})
        while True:
            msg = await ws.receive_text()
            if msg.strip().lower() == "ping":
                await ws.send_json({"type": "pong", "timestamp": _utc_now()})
    except WebSocketDisconnect:
        pass
    finally:
        hub.disconnect(ws)


# =====================================================================
# Health & Frontend State Endpoints
# =====================================================================
@router.get("/health")
def health_check() -> dict[str, object]:
    state = store.get_state()
    return {
        "status": "ok",
        "storage": "filesystem",
        "train": state["train"],
        "profiles_count": len(store.list_profiles()),
        "sounds_count": len(store.list_sounds()),
    }


@router.get("/state")
@router.get("/api/state")
def get_state() -> dict[str, object]:
    """Read active mode (train=0/1), selected voice vector, target word, playback sound, and last result."""
    return _snapshot()


@router.post("/state")
@router.patch("/state")
@router.post("/api/state")
@router.patch("/api/state")
async def update_state(payload: StateUpdateRequest) -> dict[str, object]:
    """Frontend endpoint to set train=0/1, selected voice profile, target word, and playback sound."""
    updates = payload.model_dump(exclude_unset=True)
    try:
        store.update_state(updates)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    snap = _snapshot()
    await hub.broadcast("state_updated", snap)
    return snap


# =====================================================================
# Voice Profiles / Master Vector Store (.npy) Endpoints
# =====================================================================
@router.get("/profiles")
@router.get("/api/profiles")
def list_profiles() -> dict[str, object]:
    return {"profiles": store.list_profiles()}


@router.post("/enroll/finalize")
@router.post("/api/enroll/finalize")
async def finalize_enrollment(profile_id: str | None = Query(default=None)) -> dict[str, object]:
    """Manually average & L2-normalize buffered clips into a persistent [192] .npy master vector."""
    try:
        master = store.finalize_enrollment(profile_id=profile_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    snap = _snapshot()
    await hub.broadcast("profile_enrolled", {"master_profile": master, **snap})
    return {"enrolled": True, "master_profile": master, "state": snap["state"]}


@router.post("/enroll/reset")
@router.post("/api/enroll/reset")
async def reset_enrollment(profile_id: str | None = Query(default=None)) -> dict[str, object]:
    """Clear buffered clips for an unfinished enrollment session."""
    info = store.reset_enrollment(profile_id=profile_id)
    snap = _snapshot()
    await hub.broadcast("state_updated", snap)
    return {**info, "state": snap["state"]}


@router.delete("/profiles/{profile_id}")
@router.delete("/api/profiles/{profile_id}")
async def delete_profile(profile_id: str) -> dict[str, object]:
    try:
        store.delete_profile(profile_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    snap = _snapshot()
    await hub.broadcast("state_updated", snap)
    return {"deleted": profile_id, "profiles": snap["profiles"], "state": snap["state"]}


# =====================================================================
# Playback Sounds (.wav) Endpoints
# =====================================================================
@router.get("/sounds")
@router.get("/api/sounds")
def list_sounds() -> dict[str, object]:
    return {"sounds": store.list_sounds()}


@router.post("/sounds")
@router.post("/api/sounds")
async def upload_sound(
    file: Annotated[UploadFile, File(description="WAV sound to play on ESP32 upon verification")],
    name: Annotated[str | None, Form()] = None,
    sound_id: Annotated[str | None, Form()] = None,
    select_now: Annotated[bool, Form()] = True,
) -> dict[str, object]:
    """Upload a playback sound WAV (normalized to 16kHz 16-bit mono PCM WAV for ESP32)."""
    raw_bytes = await file.read()
    display_name = name or file.filename or "Custom Sound"
    try:
        meta = store.save_sound(raw_bytes, name=display_name, sound_id=sound_id)
        if select_now:
            store.update_state({"selected_sound_id": meta["id"]})
    except InvalidAudioError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    snap = _snapshot()
    await hub.broadcast("sound_uploaded", {"sound": meta, **snap})
    return {"sound": meta, "state": snap["state"]}


@router.get("/sounds/{sound_id}")
@router.get("/api/sounds/{sound_id}")
def get_sound_wav(sound_id: str) -> Response:
    """Stream or download a stored playback WAV file."""
    try:
        wav_bytes, meta = store.get_sound_bytes(sound_id)
    except (KeyError, FileNotFoundError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    return Response(
        content=wav_bytes,
        media_type="audio/wav",
        headers={
            "Content-Length": str(len(wav_bytes)),
            "Content-Disposition": f'inline; filename="{meta["filename"]}"',
        },
    )


@router.delete("/sounds/{sound_id}")
@router.delete("/api/sounds/{sound_id}")
async def delete_sound(sound_id: str) -> dict[str, object]:
    try:
        store.delete_sound(sound_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    snap = _snapshot()
    await hub.broadcast("state_updated", snap)
    return {"deleted": sound_id, "sounds": snap["sounds"], "state": snap["state"]}


# =====================================================================
# Recent Audio Logs (In-Memory Only)
# =====================================================================
@router.get("/logs")
@router.get("/api/logs")
def get_audio_logs(
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
    mode: Annotated[Literal["enroll", "verify"] | None, Query()] = None,
) -> dict[str, object]:
    """Fetch recent in-memory voice enrollment and verification events."""
    return {"logs": store.list_audio_logs(limit=limit, mode=mode)}


@router.delete("/logs")
@router.delete("/api/logs")
def clear_audio_logs() -> dict[str, object]:
    deleted = store.clear_audio_logs()
    return {"deleted_rows": deleted}


# =====================================================================
# Main ESP32 Audio Input Endpoint (Train = 1 Enroll / Train = 0 Verify)
# =====================================================================
@router.post("/audio")
@router.post("/api/audio")
async def process_esp32_audio(
    request: Request,
    file: Annotated[
        UploadFile | None,
        File(description="Optional multipart WAV file (ESP32 can also POST raw audio/wav bytes)"),
    ] = None,
    train: Annotated[int | None, Query(description="Optional override for train (1 or 0)")] = None,
    profile_id: Annotated[str | None, Query(description="Optional override for profile ID")] = None,
    target_word: Annotated[str | None, Query(description="Optional override for target word")] = None,
    sound_id: Annotated[str | None, Query(description="Optional override for playback sound ID")] = None,
    response_format: Annotated[
        Literal["wav", "json"],
        Query(description="'wav' (default for ESP32) returns WAV bytes on match; 'json' returns JSON metadata"),
    ] = "wav",
) -> Response:
    """
    Main endpoint called by ESP32 via HTTP POST with 16kHz WAV microphone recording:
    - If train == 1: Encodes clip with ECAPA-TDNN -> [192] float, buffers 3-5 clips, averages & L2-normalizes -> saves .npy.
    - If train == 0: Checks speaker similarity against selected .npy vector AND checks spoken word via Faster-Whisper,
      broadcasts real-time WebSocket event, and outputs WAV playback bytes to ESP32 if verified!
    """
    raw_wav = await _extract_wav_bytes_from_request(request, file=file)

    try:
        waveform_16k = await asyncio.to_thread(load_wav_bytes_to_16k_mono, raw_wav)
    except InvalidAudioError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    state = store.get_state()
    active_train = (1 if int(train) else 0) if train is not None else int(state["train"])

    # -----------------------------------------------------------------
    # MODE 1: ENROLLMENT (train == 1)
    # -----------------------------------------------------------------
    if active_train == 1:
        embedding = await asyncio.to_thread(ml_pipeline.extract_embedding, waveform_16k)
        enroll_result = store.add_enrollment_vector(
            vector=embedding,
            profile_id=profile_id,
        )
        enroll_result["timestamp"] = _utc_now()
        enroll_result["audio_duration_sec"] = round(len(waveform_16k) / 16000.0, 2)
        logged = store.record_audio_log(enroll_result)

        await hub.broadcast("audio_enroll", {"result": logged, **_snapshot()})
        logger.info(
            "Enrollment clip recorded for '%s' (%d/%d, enrolled=%s)",
            logged["profile_id"],
            logged["clips_collected"],
            logged["target_clips"],
            logged["enrolled"],
        )
        return JSONResponse(status_code=200, content=logged)

    # -----------------------------------------------------------------
    # MODE 2: VERIFICATION (train == 0)
    # -----------------------------------------------------------------
    active_profile_id = profile_id or state.get("selected_profile_id")
    if not active_profile_id:
        raise HTTPException(
            status_code=400,
            detail="No stored voice vector selected (selected_profile_id is empty). Enroll a voice with train=1 first.",
        )

    try:
        master_vector, _profile_meta = store.load_master_vector(active_profile_id)
    except (KeyError, FileNotFoundError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    active_target_word = target_word if target_word is not None else (state.get("target_word") or "")
    active_sound_id = sound_id or state.get("selected_sound_id") or "default_chime"
    threshold = float(state.get("similarity_threshold", 0.55))
    exact_only = bool(state.get("exact_word_match", False))
    lang = state.get("language")

    try:
        playback_wav_bytes, sound_meta = store.get_sound_bytes(active_sound_id)
    except (KeyError, FileNotFoundError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    query_vector, stt_info = await asyncio.gather(
        asyncio.to_thread(ml_pipeline.extract_embedding, waveform_16k),
        asyncio.to_thread(
            ml_pipeline.transcribe,
            waveform_16k,
            lang,
            active_target_word,
        ),
    )

    similarity = round(cosine_similarity(master_vector, query_vector), 4)
    speaker_match = similarity >= threshold
    extracted_text = stt_info["text"]
    word_match = check_word_match(
        extracted_text=extracted_text,
        target_word=active_target_word,
        exact_only=exact_only,
    )
    verified = bool(speaker_match and word_match)

    result_payload = {
        "mode": "verify",
        "verified": verified,
        "speaker_match": speaker_match,
        "word_match": word_match,
        "similarity": similarity,
        "similarity_threshold": threshold,
        "extracted_text": extracted_text,
        "normalized_text": stt_info["normalized_text"],
        "detected_language": stt_info["language"],
        "target_word": active_target_word,
        "selected_profile_id": active_profile_id,
        "selected_sound_id": active_sound_id,
        "play_sound_url": f"/sounds/{active_sound_id}" if verified else None,
        "audio_duration_sec": round(len(waveform_16k) / 16000.0, 2),
        "timestamp": _utc_now(),
    }
    logged_result = store.record_audio_log(result_payload)
    await hub.broadcast("audio_verify", {"result": logged_result, **_snapshot()})
    if not verified:
        await _send_discord_unauthorized_alert()

    logger.info(
        "Verification: verified=%s | speaker=%s (sim=%.4f >= %.2f) | word=%s (heard=%r vs target=%r)",
        verified,
        speaker_match,
        similarity,
        threshold,
        word_match,
        extracted_text,
        active_target_word,
    )

    common_headers = {
        "X-Verified": "true" if verified else "false",
        "X-Similarity": f"{similarity:.4f}",
        "X-Speaker-Match": "true" if speaker_match else "false",
        "X-Word-Match": "true" if word_match else "false",
        "X-Transcript": quote(extracted_text, safe=" "),
        "X-Sound-Id": active_sound_id,
    }

    if not verified:
        return JSONResponse(status_code=403, content=logged_result, headers=common_headers)

    if response_format == "json":
        return JSONResponse(status_code=200, content=logged_result, headers=common_headers)

    return Response(
        content=playback_wav_bytes,
        status_code=200,
        media_type="audio/wav",
        headers={
            **common_headers,
            "Content-Length": str(len(playback_wav_bytes)),
            "Content-Disposition": f'inline; filename="{sound_meta["filename"]}"',
        },
    )


app.include_router(router)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
