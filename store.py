from __future__ import annotations

from collections import deque
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import re
import threading
from typing import Any

import numpy as np

from audio_utils import convert_wav_bytes_for_esp32, generate_default_chime_wav
from config import (
    DEFAULT_SIMILARITY_THRESHOLD,
    DEFAULT_TARGET_CLIPS,
    EMBEDDING_DIM,
    ENROLL_CLIPS_DIR,
    MAX_ENROLL_CLIPS,
    MIN_ENROLL_CLIPS,
    SOUNDS_DIR,
    STORE_PATH,
    VECTORS_DIR,
    ensure_directories,
)
from ml_models import average_and_l2_norm

LOCAL_TZ = timezone(timedelta(hours=7))  # Thailand ICT (UTC+7)
MAX_IN_MEMORY_AUDIO_LOGS = 100


def _utc_now_iso() -> str:
    """Return ISO-8601 timestamp in Thailand local time (UTC+7)."""
    return datetime.now(LOCAL_TZ).isoformat()


def slugify_id(raw: str, fallback: str = "item") -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", (raw or "").strip()).strip("_").lower()
    return cleaned or fallback


class BackendStore:
    """
    Thread-safe filesystem + JSON metadata store (no SQLite) for:
      - Frontend state (`state`)
      - Voice master vector metadata (`profiles` -> `data/vectors/*.npy`)
      - Pending multi-clip enrollment buffers (`pending_clips` -> `data/enroll_clips/*.npy`)
      - Playback sounds metadata (`sounds` -> `data/sounds/*.wav`)
      - In-memory recent audio verification/enrollment events
    """

    def __init__(self, store_path: Path = STORE_PATH) -> None:
        self._lock = threading.RLock()
        self._store_path = store_path
        self._state: dict[str, Any] = {}
        self._profiles: dict[str, dict[str, Any]] = {}
        self._pending_clips: dict[str, list[str]] = {}
        self._sounds: dict[str, dict[str, Any]] = {}
        self._audio_logs: deque[dict[str, Any]] = deque(maxlen=MAX_IN_MEMORY_AUDIO_LOGS)
        self._next_log_id = 1
        ensure_directories()
        self._init_store()

    def _default_state(self) -> dict[str, Any]:
        return {
            "train": 0,
            "enroll_profile_id": "default_voice",
            "enroll_profile_name": "Default Voice",
            "target_clips": DEFAULT_TARGET_CLIPS,
            "auto_disable_train": True,
            "selected_profile_id": None,
            "target_word": "hello",
            "selected_sound_id": "default_chime",
            "similarity_threshold": DEFAULT_SIMILARITY_THRESHOLD,
            "language": None,
            "exact_word_match": False,
            "last_result": None,
            "updated_at": _utc_now_iso(),
        }

    def _init_store(self) -> None:
        default_chime_path = SOUNDS_DIR / "default_chime.wav"
        generate_default_chime_wav(default_chime_path)
        now = _utc_now_iso()

        with self._lock:
            loaded: dict[str, Any] = {}
            if self._store_path.exists():
                try:
                    loaded = json.loads(self._store_path.read_text(encoding="utf-8"))
                except Exception:
                    loaded = {}

            raw_state = loaded.get("state") if isinstance(loaded.get("state"), dict) else {}
            self._state = {**self._default_state(), **raw_state}

            raw_profiles = loaded.get("profiles") if isinstance(loaded.get("profiles"), dict) else {}
            self._profiles = {
                str(pid): dict(meta)
                for pid, meta in raw_profiles.items()
                if isinstance(meta, dict) and (VECTORS_DIR / str(meta.get("npy_file", ""))).exists()
            }

            # Auto-discover any .npy files in data/vectors not yet in store.json
            for npy_path in sorted(VECTORS_DIR.glob("*.npy")):
                pid = slugify_id(npy_path.stem, fallback="voice")
                if pid not in self._profiles:
                    try:
                        vec = np.load(npy_path).astype(np.float32).reshape(EMBEDDING_DIM)
                        self._profiles[pid] = {
                            "id": pid,
                            "name": npy_path.stem,
                            "npy_file": npy_path.name,
                            "clips_averaged": 1,
                            "vector_shape": [EMBEDDING_DIM],
                            "vector_dtype": "float32",
                            "raw_vector_bytes": int(vec.nbytes),
                            "npy_file_bytes": npy_path.stat().st_size,
                            "l2_norm": round(float(np.linalg.norm(vec)), 6),
                            "created_at": now,
                            "updated_at": now,
                        }
                    except Exception:
                        pass

            raw_pending = loaded.get("pending_clips") if isinstance(loaded.get("pending_clips"), dict) else {}
            self._pending_clips = {}
            for pid, files in raw_pending.items():
                if isinstance(files, list):
                    existing = [str(f) for f in files if (ENROLL_CLIPS_DIR / str(f)).exists()]
                    if existing:
                        self._pending_clips[str(pid)] = existing

            raw_sounds = loaded.get("sounds") if isinstance(loaded.get("sounds"), dict) else {}
            self._sounds = {
                str(sid): dict(meta)
                for sid, meta in raw_sounds.items()
                if isinstance(meta, dict) and (SOUNDS_DIR / str(meta.get("filename", ""))).exists()
            }

            if "default_chime" not in self._sounds:
                self._sounds["default_chime"] = {
                    "id": "default_chime",
                    "name": "Default Verification Chime",
                    "filename": "default_chime.wav",
                    "bytes": default_chime_path.stat().st_size,
                    "sample_rate": 16000,
                    "channels": 1,
                    "bits": 16,
                    "created_at": now,
                }

            # Validate state references
            sel_prof = self._state.get("selected_profile_id")
            if sel_prof and sel_prof not in self._profiles:
                self._state["selected_profile_id"] = next(iter(self._profiles), None)

            sel_snd = self._state.get("selected_sound_id")
            if not sel_snd or sel_snd not in self._sounds:
                self._state["selected_sound_id"] = "default_chime"

            self._persist()

    def _persist(self) -> None:
        payload = {
            "state": self._state,
            "profiles": self._profiles,
            "pending_clips": self._pending_clips,
            "sounds": self._sounds,
        }
        tmp_path = self._store_path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp_path, self._store_path)

    # -------------------------
    # Frontend State Management
    # -------------------------
    def get_state(self) -> dict[str, Any]:
        with self._lock:
            enroll_id = self._state["enroll_profile_id"]
            pending_cnt = len(self._pending_clips.get(enroll_id, []))
            return {
                "train": int(self._state["train"]),
                "enroll_profile_id": enroll_id,
                "enroll_profile_name": self._state["enroll_profile_name"],
                "target_clips": int(self._state["target_clips"]),
                "auto_disable_train": bool(self._state["auto_disable_train"]),
                "selected_profile_id": self._state["selected_profile_id"],
                "target_word": self._state["target_word"],
                "selected_sound_id": self._state["selected_sound_id"],
                "similarity_threshold": float(self._state["similarity_threshold"]),
                "language": self._state["language"],
                "exact_word_match": bool(self._state["exact_word_match"]),
                "pending_clips_count": pending_cnt,
                "last_result": self._state["last_result"],
            }

    def update_state(self, updates: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            current = self.get_state()

            train_val = current["train"]
            if "train" in updates and updates["train"] is not None:
                train_val = 1 if int(updates["train"]) else 0

            enroll_name = current["enroll_profile_name"]
            enroll_id = current["enroll_profile_id"]
            if "enroll_profile_name" in updates and updates["enroll_profile_name"] is not None:
                enroll_name = str(updates["enroll_profile_name"]).strip() or "Default Voice"
                if "enroll_profile_id" not in updates or updates["enroll_profile_id"] is None:
                    enroll_id = slugify_id(enroll_name, fallback="default_voice")

            if "enroll_profile_id" in updates and updates["enroll_profile_id"] is not None:
                enroll_id = slugify_id(str(updates["enroll_profile_id"]), fallback="default_voice")

            target_clips = current["target_clips"]
            if "target_clips" in updates and updates["target_clips"] is not None:
                tc = int(updates["target_clips"])
                if not (1 <= tc <= MAX_ENROLL_CLIPS):
                    raise ValueError(
                        f"target_clips must be between 1 and {MAX_ENROLL_CLIPS} (diagram recommends {MIN_ENROLL_CLIPS}-{MAX_ENROLL_CLIPS})."
                    )
                target_clips = tc

            auto_disable = bool(current["auto_disable_train"])
            if "auto_disable_train" in updates and updates["auto_disable_train"] is not None:
                auto_disable = bool(updates["auto_disable_train"])

            selected_profile = current["selected_profile_id"]
            if "selected_profile_id" in updates:
                prof_id = updates["selected_profile_id"]
                if prof_id is not None and prof_id != "":
                    if prof_id not in self._profiles:
                        raise KeyError(f"Voice profile '{prof_id}' does not exist.")
                    selected_profile = prof_id
                else:
                    selected_profile = None

            target_word = current["target_word"]
            if "target_word" in updates and updates["target_word"] is not None:
                target_word = str(updates["target_word"]).strip()

            selected_sound = current["selected_sound_id"]
            if "selected_sound_id" in updates and updates["selected_sound_id"] is not None:
                snd_id = str(updates["selected_sound_id"]).strip()
                if snd_id not in self._sounds:
                    raise KeyError(f"Sound '{snd_id}' does not exist.")
                selected_sound = snd_id

            sim_thresh = current["similarity_threshold"]
            if "similarity_threshold" in updates and updates["similarity_threshold"] is not None:
                thresh = float(updates["similarity_threshold"])
                if not (-1.0 <= thresh <= 1.0):
                    raise ValueError("similarity_threshold must be between -1.0 and 1.0.")
                sim_thresh = thresh

            language = current["language"]
            if "language" in updates:
                lang = updates["language"]
                language = str(lang).strip().lower() if lang else None

            exact_match = bool(current["exact_word_match"])
            if "exact_word_match" in updates and updates["exact_word_match"] is not None:
                exact_match = bool(updates["exact_word_match"])

            self._state.update(
                {
                    "train": train_val,
                    "enroll_profile_id": enroll_id,
                    "enroll_profile_name": enroll_name,
                    "target_clips": target_clips,
                    "auto_disable_train": auto_disable,
                    "selected_profile_id": selected_profile,
                    "target_word": target_word,
                    "selected_sound_id": selected_sound,
                    "similarity_threshold": sim_thresh,
                    "language": language,
                    "exact_word_match": exact_match,
                    "updated_at": _utc_now_iso(),
                }
            )
            self._persist()
            return self.get_state()

    def set_last_result(self, result: dict[str, Any] | None) -> None:
        with self._lock:
            self._state["last_result"] = result
            self._state["updated_at"] = _utc_now_iso()
            self._persist()

    # -------------------------
    # Enrollment & Vector Store
    # -------------------------
    def add_enrollment_vector(
        self,
        vector: np.ndarray,
        profile_id: str | None = None,
        profile_name: str | None = None,
        target_clips: int | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            state = self.get_state()
            pid = slugify_id(profile_id or state["enroll_profile_id"], fallback="default_voice")
            pname = (profile_name or state["enroll_profile_name"] or pid).strip()
            needed = int(target_clips or state["target_clips"] or DEFAULT_TARGET_CLIPS)
            now = _utc_now_iso()

            pending_files = list(self._pending_clips.get(pid, []))

            # Cap rolling buffer at MAX_ENROLL_CLIPS (5)
            while len(pending_files) >= MAX_ENROLL_CLIPS:
                oldest = pending_files.pop(0)
                (ENROLL_CLIPS_DIR / oldest).unlink(missing_ok=True)

            clip_index = len(pending_files) + 1
            clip_filename = f"{pid}_clip_{int(datetime.now(timezone.utc).timestamp() * 1000)}_{clip_index}.npy"
            np.save(
                ENROLL_CLIPS_DIR / clip_filename,
                np.asarray(vector, dtype=np.float32).reshape(EMBEDDING_DIM),
            )
            pending_files.append(clip_filename)
            self._pending_clips[pid] = pending_files

            clips_collected = len(pending_files)
            enrolled = False
            master_info: dict[str, Any] | None = None
            new_train = state["train"]

            if clips_collected >= needed:
                master_info = self._build_and_save_master(pid, pname, pending_files)
                enrolled = True
                if state.get("auto_disable_train", True):
                    new_train = 0
                    self._state["train"] = 0
                    self._state["updated_at"] = now
                    self._clear_pending(pid)

            self._persist()
            return {
                "mode": "enroll",
                "profile_id": pid,
                "profile_name": pname,
                "clips_collected": clips_collected,
                "target_clips": needed,
                "enrolled": enrolled,
                "train": new_train,
                "master_profile": master_info,
            }

    def finalize_enrollment(self, profile_id: str | None = None) -> dict[str, Any]:
        with self._lock:
            state = self.get_state()
            pid = slugify_id(profile_id or state["enroll_profile_id"], fallback="default_voice")
            pname = state["enroll_profile_name"] if pid == state["enroll_profile_id"] else pid
            pending_files = list(self._pending_clips.get(pid, []))
            if not pending_files:
                raise ValueError(f"No pending enrollment clips found for profile '{pid}'.")

            master_info = self._build_and_save_master(pid, pname, pending_files)
            self._clear_pending(pid)
            if state.get("auto_disable_train", True):
                self._state["train"] = 0
                self._state["updated_at"] = _utc_now_iso()
            self._persist()
            return master_info

    def reset_enrollment(self, profile_id: str | None = None) -> dict[str, Any]:
        with self._lock:
            state = self.get_state()
            pid = slugify_id(profile_id or state["enroll_profile_id"], fallback="default_voice")
            cleared = self._clear_pending(pid)
            self._persist()
            return {"profile_id": pid, "cleared_clips": cleared}

    def _clear_pending(self, pid: str) -> int:
        files = self._pending_clips.pop(pid, [])
        for fname in files:
            (ENROLL_CLIPS_DIR / fname).unlink(missing_ok=True)
        return len(files)

    def _build_and_save_master(
        self,
        pid: str,
        pname: str,
        pending_files: list[str],
    ) -> dict[str, Any]:
        vectors = []
        for fname in pending_files:
            fpath = ENROLL_CLIPS_DIR / fname
            if fpath.exists():
                vectors.append(np.load(fpath))
        if not vectors:
            raise ValueError(f"Pending clip files missing for profile '{pid}'.")

        master_vec = average_and_l2_norm(vectors)
        npy_filename = f"{pid}.npy"
        npy_path = VECTORS_DIR / npy_filename
        np.save(npy_path, master_vec)

        now = _utc_now_iso()
        existing = self._profiles.get(pid)
        created_at = existing["created_at"] if existing else now
        l2_val = round(float(np.linalg.norm(master_vec)), 6)
        npy_bytes = npy_path.stat().st_size

        profile_meta = {
            "id": pid,
            "name": pname,
            "npy_file": npy_filename,
            "clips_averaged": len(vectors),
            "vector_shape": [EMBEDDING_DIM],
            "vector_dtype": "float32",
            "raw_vector_bytes": int(master_vec.nbytes),
            "npy_file_bytes": npy_bytes,
            "l2_norm": l2_val,
            "created_at": created_at,
            "updated_at": now,
        }
        self._profiles[pid] = profile_meta

        # Auto-select newly created profile if none is currently selected
        if not self._state.get("selected_profile_id"):
            self._state["selected_profile_id"] = pid
            self._state["updated_at"] = now

        return dict(profile_meta)

    def list_profiles(self) -> list[dict[str, Any]]:
        with self._lock:
            return [
                dict(p)
                for p in sorted(
                    self._profiles.values(),
                    key=lambda item: item.get("updated_at", ""),
                    reverse=True,
                )
            ]

    def load_master_vector(self, profile_id: str) -> tuple[np.ndarray, dict[str, Any]]:
        with self._lock:
            pid = slugify_id(profile_id, fallback="default_voice")
            meta = self._profiles.get(pid)
            if meta is None:
                raise KeyError(f"Voice profile '{pid}' not found.")
            npy_path = VECTORS_DIR / meta["npy_file"]
            if not npy_path.exists():
                raise FileNotFoundError(f"Master vector file missing on disk: {npy_path.name}")
            vec = np.load(npy_path).astype(np.float32).reshape(EMBEDDING_DIM)
            return vec, dict(meta)

    def delete_profile(self, profile_id: str) -> None:
        with self._lock:
            pid = slugify_id(profile_id, fallback="default_voice")
            meta = self._profiles.pop(pid, None)
            if meta is None:
                raise KeyError(f"Voice profile '{pid}' not found.")
            (VECTORS_DIR / meta["npy_file"]).unlink(missing_ok=True)
            self._clear_pending(pid)

            if self._state.get("selected_profile_id") == pid:
                remaining = self.list_profiles()
                self._state["selected_profile_id"] = remaining[0]["id"] if remaining else None
                self._state["updated_at"] = _utc_now_iso()

            self._persist()

    # -------------------------
    # Playback Sounds Store
    # -------------------------
    def save_sound(
        self, raw_wav_bytes: bytes, name: str, sound_id: str | None = None
    ) -> dict[str, Any]:
        esp32_wav = convert_wav_bytes_for_esp32(raw_wav_bytes)
        with self._lock:
            sid = slugify_id(sound_id or Path(name).stem, fallback="sound")
            filename = f"{sid}.wav"
            out_path = SOUNDS_DIR / filename
            out_path.write_bytes(esp32_wav)
            now = _utc_now_iso()

            meta = {
                "id": sid,
                "name": name.strip() or sid,
                "filename": filename,
                "bytes": len(esp32_wav),
                "sample_rate": 16000,
                "channels": 1,
                "bits": 16,
                "created_at": now,
            }
            self._sounds[sid] = meta
            self._persist()
            return dict(meta)

    def list_sounds(self) -> list[dict[str, Any]]:
        with self._lock:
            return [
                dict(s)
                for s in sorted(
                    self._sounds.values(),
                    key=lambda item: item.get("created_at", ""),
                )
            ]

    def get_sound_bytes(self, sound_id: str) -> tuple[bytes, dict[str, Any]]:
        with self._lock:
            meta = self._sounds.get(sound_id)
            if meta is None:
                raise KeyError(f"Sound '{sound_id}' not found.")
            path = SOUNDS_DIR / meta["filename"]
            if not path.exists():
                if sound_id == "default_chime":
                    generate_default_chime_wav(path)
                else:
                    raise FileNotFoundError(f"Sound file missing on disk: {path.name}")
            return path.read_bytes(), dict(meta)

    def delete_sound(self, sound_id: str) -> None:
        if sound_id == "default_chime":
            raise ValueError("Cannot delete built-in 'default_chime' sound.")
        with self._lock:
            meta = self._sounds.pop(sound_id, None)
            if meta is None:
                raise KeyError(f"Sound '{sound_id}' not found.")
            (SOUNDS_DIR / meta["filename"]).unlink(missing_ok=True)
            if self._state.get("selected_sound_id") == sound_id:
                self._state["selected_sound_id"] = "default_chime"
                self._state["updated_at"] = _utc_now_iso()
            self._persist()

    # -------------------------
    # In-Memory Recent Audio Events (No SQLite)
    # -------------------------
    def record_audio_log(self, event: dict[str, Any]) -> dict[str, Any]:
        """Record recent audio enrollment/verification result in memory and update `last_result`."""
        created_at = event.get("timestamp") or _utc_now_iso()
        with self._lock:
            log_id = self._next_log_id
            self._next_log_id += 1
            entry = {**event, "log_id": log_id, "created_at": created_at}
            self._audio_logs.appendleft(entry)
            self._state["last_result"] = event
            self._state["updated_at"] = created_at
            self._persist()
            return entry

    def list_audio_logs(
        self, limit: int = 50, mode: str | None = None
    ) -> list[dict[str, Any]]:
        safe_limit = max(1, min(int(limit), MAX_IN_MEMORY_AUDIO_LOGS))
        with self._lock:
            items = [
                dict(item)
                for item in self._audio_logs
                if not mode or item.get("mode") == mode
            ]
            return items[:safe_limit]

    def clear_audio_logs(self) -> int:
        with self._lock:
            count = len(self._audio_logs)
            self._audio_logs.clear()
            return count


store = BackendStore()
