from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re
import sqlite3
import threading
from typing import Any, Iterator

import numpy as np

from audio_utils import convert_wav_bytes_for_esp32, generate_default_chime_wav
from config import (
    DB_PATH,
    DEFAULT_SIMILARITY_THRESHOLD,
    DEFAULT_TARGET_CLIPS,
    EMBEDDING_DIM,
    ENROLL_CLIPS_DIR,
    MAX_ENROLL_CLIPS,
    MIN_ENROLL_CLIPS,
    SOUNDS_DIR,
    VECTORS_DIR,
    ensure_directories,
)
from ml_models import average_and_l2_norm

LOCAL_TZ = timezone(timedelta(hours=7))  # Thailand ICT (UTC+7)


def _utc_now_iso() -> str:
    """Return ISO-8601 timestamp in Thailand local time (UTC+7)."""
    return datetime.now(LOCAL_TZ).isoformat()


def _now_epoch_ms() -> int:
    return int(datetime.now(LOCAL_TZ).timestamp() * 1000)


def slugify_id(raw: str, fallback: str = "item") -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", (raw or "").strip()).strip("_").lower()
    return cleaned or fallback


class BackendStore:
    """
    Thread-safe SQLite (WAL mode) store for:
      - Frontend state (`app_state`)
      - Voice master vector metadata (`voice_profiles` -> `vectors/*.npy`)
      - Pending multi-clip enrollment buffers (`pending_enroll_clips` -> `enroll_clips/*.npy`)
      - Playback sounds metadata (`sounds` -> `sounds/*.wav`)
      - Historical audio verification/enrollment logs (`audio_logs`)
      - General sensor / custom data logs (`telemetry_logs`)
    """

    def __init__(self, db_path: Path = DB_PATH) -> None:
        self._lock = threading.RLock()
        self._db_path = db_path
        ensure_directories()
        self._init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self._db_path), timeout=15.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_db(self) -> None:
        default_chime_path = SOUNDS_DIR / "default_chime.wav"
        generate_default_chime_wav(default_chime_path)
        now = _utc_now_iso()

        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS app_state (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    train INTEGER NOT NULL DEFAULT 0,
                    enroll_profile_id TEXT NOT NULL DEFAULT 'default_voice',
                    enroll_profile_name TEXT NOT NULL DEFAULT 'Default Voice',
                    target_clips INTEGER NOT NULL DEFAULT 3,
                    auto_disable_train INTEGER NOT NULL DEFAULT 1,
                    selected_profile_id TEXT,
                    target_word TEXT NOT NULL DEFAULT 'hello',
                    selected_sound_id TEXT NOT NULL DEFAULT 'default_chime',
                    similarity_threshold REAL NOT NULL DEFAULT 0.55,
                    language TEXT,
                    exact_word_match INTEGER NOT NULL DEFAULT 0,
                    last_result_json TEXT,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS voice_profiles (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    npy_file TEXT NOT NULL,
                    clips_averaged INTEGER NOT NULL,
                    vector_dim INTEGER NOT NULL DEFAULT 192,
                    raw_vector_bytes INTEGER NOT NULL DEFAULT 768,
                    npy_file_bytes INTEGER NOT NULL,
                    l2_norm REAL NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS pending_enroll_clips (
                    seq_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    profile_id TEXT NOT NULL,
                    clip_file TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_pending_profile
                    ON pending_enroll_clips (profile_id, seq_id);

                CREATE TABLE IF NOT EXISTS sounds (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    bytes INTEGER NOT NULL,
                    sample_rate INTEGER NOT NULL DEFAULT 16000,
                    channels INTEGER NOT NULL DEFAULT 1,
                    bits INTEGER NOT NULL DEFAULT 16,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS audio_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    mode TEXT NOT NULL,
                    profile_id TEXT,
                    verified INTEGER,
                    speaker_match INTEGER,
                    word_match INTEGER,
                    similarity REAL,
                    similarity_threshold REAL,
                    extracted_text TEXT,
                    detected_language TEXT,
                    target_word TEXT,
                    sound_id TEXT,
                    clips_collected INTEGER,
                    target_clips INTEGER,
                    enrolled INTEGER,
                    audio_duration_sec REAL,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_audio_logs_created
                    ON audio_logs (created_at DESC, id DESC);

                CREATE TABLE IF NOT EXISTS telemetry_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    source TEXT NOT NULL DEFAULT 'gateway01',
                    event_type TEXT NOT NULL DEFAULT 'sensor',
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_telemetry_created
                    ON telemetry_logs (created_at DESC, id DESC);

                CREATE TABLE IF NOT EXISTS netpie_sensor_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    device_id TEXT NOT NULL,
                    netpie_rev INTEGER,
                    sensor_connected INTEGER,
                    light_raw INTEGER,
                    light_percent REAL,
                    gps_fix INTEGER,
                    gps_lat REAL,
                    gps_lon REAL,
                    gps_alt_m REAL,
                    gps_speed_kmh REAL,
                    distance_min_cm REAL,
                    distance_avg_cm REAL,
                    vibration_count INTEGER,
                    accel_peak_g REAL,
                    gyro_peak_dps REAL,
                    record_state TEXT,
                    speaker_state TEXT,
                    data_json TEXT NOT NULL,
                    netpie_modified_at TEXT,
                    recorded_at TEXT NOT NULL,
                    recorded_at_ms INTEGER NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_netpie_logs_time
                    ON netpie_sensor_logs (recorded_at_ms DESC, id DESC);
                """
            )

            conn.execute(
                """
                INSERT OR IGNORE INTO app_state (
                    id, train, enroll_profile_id, enroll_profile_name,
                    target_clips, auto_disable_train, selected_profile_id,
                    target_word, selected_sound_id, similarity_threshold,
                    language, exact_word_match, last_result_json, updated_at
                ) VALUES (1, 0, 'default_voice', 'Default Voice', ?, 1, NULL, 'hello', 'default_chime', ?, NULL, 0, NULL, ?)
                """,
                (DEFAULT_TARGET_CLIPS, DEFAULT_SIMILARITY_THRESHOLD, now),
            )

            conn.execute(
                """
                INSERT OR IGNORE INTO sounds (
                    id, name, filename, bytes, sample_rate, channels, bits, created_at
                ) VALUES ('default_chime', 'Default Verification Chime', 'default_chime.wav', ?, 16000, 1, 16, ?)
                """,
                (default_chime_path.stat().st_size, now),
            )

    @staticmethod
    def _format_profile_row(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "name": row["name"],
            "npy_file": row["npy_file"],
            "clips_averaged": int(row["clips_averaged"]),
            "vector_shape": [int(row["vector_dim"])],
            "vector_dtype": "float32",
            "raw_vector_bytes": int(row["raw_vector_bytes"]),
            "npy_file_bytes": int(row["npy_file_bytes"]),
            "l2_norm": float(row["l2_norm"]),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    # -------------------------
    # Frontend State Management
    # -------------------------
    def get_state(self) -> dict[str, Any]:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM app_state WHERE id = 1").fetchone()
            assert row is not None
            enroll_id = row["enroll_profile_id"]
            pending_cnt = conn.execute(
                "SELECT COUNT(*) FROM pending_enroll_clips WHERE profile_id = ?",
                (enroll_id,),
            ).fetchone()[0]

            last_result = None
            if row["last_result_json"]:
                try:
                    last_result = json.loads(row["last_result_json"])
                except Exception:
                    last_result = None

            return {
                "train": int(row["train"]),
                "enroll_profile_id": enroll_id,
                "enroll_profile_name": row["enroll_profile_name"],
                "target_clips": int(row["target_clips"]),
                "auto_disable_train": bool(row["auto_disable_train"]),
                "selected_profile_id": row["selected_profile_id"],
                "target_word": row["target_word"],
                "selected_sound_id": row["selected_sound_id"],
                "similarity_threshold": float(row["similarity_threshold"]),
                "language": row["language"],
                "exact_word_match": bool(row["exact_word_match"]),
                "pending_clips_count": int(pending_cnt),
                "last_result": last_result,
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

            auto_disable = 1 if current["auto_disable_train"] else 0
            if "auto_disable_train" in updates and updates["auto_disable_train"] is not None:
                auto_disable = 1 if bool(updates["auto_disable_train"]) else 0

            selected_profile = current["selected_profile_id"]
            if "selected_profile_id" in updates:
                prof_id = updates["selected_profile_id"]
                if prof_id is not None and prof_id != "":
                    with self._connect() as conn:
                        exists = conn.execute(
                            "SELECT 1 FROM voice_profiles WHERE id = ?", (prof_id,)
                        ).fetchone()
                    if not exists:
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
                with self._connect() as conn:
                    exists = conn.execute(
                        "SELECT 1 FROM sounds WHERE id = ?", (snd_id,)
                    ).fetchone()
                if not exists:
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

            exact_match = 1 if current["exact_word_match"] else 0
            if "exact_word_match" in updates and updates["exact_word_match"] is not None:
                exact_match = 1 if bool(updates["exact_word_match"]) else 0

            with self._connect() as conn:
                conn.execute(
                    """
                    UPDATE app_state SET
                        train = ?,
                        enroll_profile_id = ?,
                        enroll_profile_name = ?,
                        target_clips = ?,
                        auto_disable_train = ?,
                        selected_profile_id = ?,
                        target_word = ?,
                        selected_sound_id = ?,
                        similarity_threshold = ?,
                        language = ?,
                        exact_word_match = ?,
                        updated_at = ?
                    WHERE id = 1
                    """,
                    (
                        train_val,
                        enroll_id,
                        enroll_name,
                        target_clips,
                        auto_disable,
                        selected_profile,
                        target_word,
                        selected_sound,
                        sim_thresh,
                        language,
                        exact_match,
                        _utc_now_iso(),
                    ),
                )
            return self.get_state()

    def set_last_result(self, result: dict[str, Any] | None) -> None:
        serialized = json.dumps(result, ensure_ascii=False) if result is not None else None
        with self._lock, self._connect() as conn:
            conn.execute(
                "UPDATE app_state SET last_result_json = ?, updated_at = ? WHERE id = 1",
                (serialized, _utc_now_iso()),
            )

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

            with self._connect() as conn:
                rows = conn.execute(
                    "SELECT seq_id, clip_file FROM pending_enroll_clips WHERE profile_id = ? ORDER BY seq_id ASC",
                    (pid,),
                ).fetchall()

                # Cap rolling buffer at MAX_ENROLL_CLIPS (5)
                while len(rows) >= MAX_ENROLL_CLIPS:
                    oldest = rows.pop(0)
                    (ENROLL_CLIPS_DIR / oldest["clip_file"]).unlink(missing_ok=True)
                    conn.execute(
                        "DELETE FROM pending_enroll_clips WHERE seq_id = ?", (oldest["seq_id"],)
                    )

                clip_index = len(rows) + 1
                clip_filename = f"{pid}_clip_{int(datetime.now(timezone.utc).timestamp() * 1000)}_{clip_index}.npy"
                np.save(
                    ENROLL_CLIPS_DIR / clip_filename,
                    np.asarray(vector, dtype=np.float32).reshape(EMBEDDING_DIM),
                )
                conn.execute(
                    "INSERT INTO pending_enroll_clips (profile_id, clip_file, created_at) VALUES (?, ?, ?)",
                    (pid, clip_filename, now),
                )

                pending_files = [r["clip_file"] for r in rows] + [clip_filename]
                clips_collected = len(pending_files)
                enrolled = False
                master_info: dict[str, Any] | None = None
                new_train = state["train"]

                if clips_collected >= needed:
                    master_info = self._build_and_save_master_conn(conn, pid, pname, pending_files)
                    enrolled = True
                    if state.get("auto_disable_train", True):
                        new_train = 0
                        conn.execute(
                            "UPDATE app_state SET train = 0, updated_at = ? WHERE id = 1", (now,)
                        )
                        self._clear_pending_conn(conn, pid)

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
            with self._connect() as conn:
                rows = conn.execute(
                    "SELECT clip_file FROM pending_enroll_clips WHERE profile_id = ? ORDER BY seq_id ASC",
                    (pid,),
                ).fetchall()
                if not rows:
                    raise ValueError(f"No pending enrollment clips found for profile '{pid}'.")
                pending_files = [r["clip_file"] for r in rows]
                master_info = self._build_and_save_master_conn(conn, pid, pname, pending_files)
                self._clear_pending_conn(conn, pid)
                if state.get("auto_disable_train", True):
                    conn.execute(
                        "UPDATE app_state SET train = 0, updated_at = ? WHERE id = 1",
                        (_utc_now_iso(),),
                    )
            return master_info

    def reset_enrollment(self, profile_id: str | None = None) -> dict[str, Any]:
        with self._lock:
            state = self.get_state()
            pid = slugify_id(profile_id or state["enroll_profile_id"], fallback="default_voice")
            with self._connect() as conn:
                cleared = self._clear_pending_conn(conn, pid)
            return {"profile_id": pid, "cleared_clips": cleared}

    def _clear_pending_conn(self, conn: sqlite3.Connection, pid: str) -> int:
        rows = conn.execute(
            "SELECT clip_file FROM pending_enroll_clips WHERE profile_id = ?", (pid,)
        ).fetchall()
        for r in rows:
            (ENROLL_CLIPS_DIR / r["clip_file"]).unlink(missing_ok=True)
        conn.execute("DELETE FROM pending_enroll_clips WHERE profile_id = ?", (pid,))
        return len(rows)

    def _build_and_save_master_conn(
        self,
        conn: sqlite3.Connection,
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
        existing = conn.execute(
            "SELECT created_at FROM voice_profiles WHERE id = ?", (pid,)
        ).fetchone()
        created_at = existing["created_at"] if existing else now
        l2_val = round(float(np.linalg.norm(master_vec)), 6)
        npy_bytes = npy_path.stat().st_size

        conn.execute(
            """
            INSERT INTO voice_profiles (
                id, name, npy_file, clips_averaged, vector_dim,
                raw_vector_bytes, npy_file_bytes, l2_norm, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                name = excluded.name,
                npy_file = excluded.npy_file,
                clips_averaged = excluded.clips_averaged,
                raw_vector_bytes = excluded.raw_vector_bytes,
                npy_file_bytes = excluded.npy_file_bytes,
                l2_norm = excluded.l2_norm,
                updated_at = excluded.updated_at
            """,
            (
                pid,
                pname,
                npy_filename,
                len(vectors),
                EMBEDDING_DIM,
                int(master_vec.nbytes),
                npy_bytes,
                l2_val,
                created_at,
                now,
            ),
        )

        # Auto-select newly created profile if none is currently selected
        conn.execute(
            """
            UPDATE app_state
            SET selected_profile_id = ?, updated_at = ?
            WHERE id = 1 AND (selected_profile_id IS NULL OR selected_profile_id = '')
            """,
            (pid, now),
        )

        row = conn.execute("SELECT * FROM voice_profiles WHERE id = ?", (pid,)).fetchone()
        assert row is not None
        return self._format_profile_row(row)

    def list_profiles(self) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute("SELECT * FROM voice_profiles ORDER BY updated_at DESC").fetchall()
            return [self._format_profile_row(r) for r in rows]

    def load_master_vector(self, profile_id: str) -> tuple[np.ndarray, dict[str, Any]]:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM voice_profiles WHERE id = ?", (profile_id,)
            ).fetchone()
            if row is None:
                raise KeyError(f"Voice profile '{profile_id}' not found.")
            meta = self._format_profile_row(row)
            npy_path = VECTORS_DIR / meta["npy_file"]
            if not npy_path.exists():
                raise FileNotFoundError(f"Master vector file missing on disk: {npy_path.name}")
            vec = np.load(npy_path).astype(np.float32).reshape(EMBEDDING_DIM)
            return vec, meta

    def delete_profile(self, profile_id: str) -> None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT npy_file FROM voice_profiles WHERE id = ?", (profile_id,)
            ).fetchone()
            if row is None:
                raise KeyError(f"Voice profile '{profile_id}' not found.")
            (VECTORS_DIR / row["npy_file"]).unlink(missing_ok=True)
            conn.execute("DELETE FROM voice_profiles WHERE id = ?", (profile_id,))
            self._clear_pending_conn(conn, profile_id)

            state_row = conn.execute(
                "SELECT selected_profile_id FROM app_state WHERE id = 1"
            ).fetchone()
            if state_row and state_row["selected_profile_id"] == profile_id:
                fallback = conn.execute(
                    "SELECT id FROM voice_profiles ORDER BY updated_at DESC LIMIT 1"
                ).fetchone()
                conn.execute(
                    "UPDATE app_state SET selected_profile_id = ?, updated_at = ? WHERE id = 1",
                    (fallback["id"] if fallback else None, _utc_now_iso()),
                )

    # -------------------------
    # Playback Sounds Store
    # -------------------------
    def save_sound(
        self, raw_wav_bytes: bytes, name: str, sound_id: str | None = None
    ) -> dict[str, Any]:
        esp32_wav = convert_wav_bytes_for_esp32(raw_wav_bytes)
        with self._lock, self._connect() as conn:
            sid = slugify_id(sound_id or Path(name).stem, fallback="sound")
            filename = f"{sid}.wav"
            out_path = SOUNDS_DIR / filename
            out_path.write_bytes(esp32_wav)
            now = _utc_now_iso()

            conn.execute(
                """
                INSERT INTO sounds (id, name, filename, bytes, sample_rate, channels, bits, created_at)
                VALUES (?, ?, ?, ?, 16000, 1, 16, ?)
                ON CONFLICT(id) DO UPDATE SET
                    name = excluded.name,
                    filename = excluded.filename,
                    bytes = excluded.bytes,
                    created_at = excluded.created_at
                """,
                (sid, name.strip() or sid, filename, len(esp32_wav), now),
            )
            row = conn.execute("SELECT * FROM sounds WHERE id = ?", (sid,)).fetchone()
            assert row is not None
            return dict(row)

    def list_sounds(self) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute("SELECT * FROM sounds ORDER BY created_at ASC").fetchall()
            return [dict(r) for r in rows]

    def get_sound_bytes(self, sound_id: str) -> tuple[bytes, dict[str, Any]]:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM sounds WHERE id = ?", (sound_id,)).fetchone()
            if row is None:
                raise KeyError(f"Sound '{sound_id}' not found.")
            meta = dict(row)
            path = SOUNDS_DIR / meta["filename"]
            if not path.exists():
                if sound_id == "default_chime":
                    generate_default_chime_wav(path)
                else:
                    raise FileNotFoundError(f"Sound file missing on disk: {path.name}")
            return path.read_bytes(), meta

    def delete_sound(self, sound_id: str) -> None:
        if sound_id == "default_chime":
            raise ValueError("Cannot delete built-in 'default_chime' sound.")
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT filename FROM sounds WHERE id = ?", (sound_id,)).fetchone()
            if row is None:
                raise KeyError(f"Sound '{sound_id}' not found.")
            (SOUNDS_DIR / row["filename"]).unlink(missing_ok=True)
            conn.execute("DELETE FROM sounds WHERE id = ?", (sound_id,))
            conn.execute(
                """
                UPDATE app_state
                SET selected_sound_id = 'default_chime', updated_at = ?
                WHERE id = 1 AND selected_sound_id = ?
                """,
                (_utc_now_iso(), sound_id),
            )

    # -------------------------
    # SQLite History & Telemetry Logs
    # -------------------------
    def record_audio_log(self, event: dict[str, Any]) -> dict[str, Any]:
        """Save an enrollment or verification event into SQLite `audio_logs` and update `last_result`."""
        created_at = event.get("timestamp") or _utc_now_iso()
        serialized = json.dumps(event, ensure_ascii=False)
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO audio_logs (
                    mode, profile_id, verified, speaker_match, word_match,
                    similarity, similarity_threshold, extracted_text,
                    detected_language, target_word, sound_id,
                    clips_collected, target_clips, enrolled,
                    audio_duration_sec, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event.get("mode", "verify"),
                    event.get("profile_id") or event.get("selected_profile_id"),
                    None if event.get("verified") is None else int(bool(event["verified"])),
                    None if event.get("speaker_match") is None else int(bool(event["speaker_match"])),
                    None if event.get("word_match") is None else int(bool(event["word_match"])),
                    event.get("similarity"),
                    event.get("similarity_threshold"),
                    event.get("extracted_text"),
                    event.get("detected_language"),
                    event.get("target_word"),
                    event.get("selected_sound_id"),
                    event.get("clips_collected"),
                    event.get("target_clips"),
                    None if event.get("enrolled") is None else int(bool(event["enrolled"])),
                    event.get("audio_duration_sec"),
                    created_at,
                ),
            )
            conn.execute(
                "UPDATE app_state SET last_result_json = ?, updated_at = ? WHERE id = 1",
                (serialized, created_at),
            )
            event_with_id = {**event, "log_id": cur.lastrowid}
            return event_with_id

    def list_audio_logs(
        self, limit: int = 50, mode: str | None = None
    ) -> list[dict[str, Any]]:
        safe_limit = max(1, min(int(limit), 500))
        with self._lock, self._connect() as conn:
            if mode:
                rows = conn.execute(
                    "SELECT * FROM audio_logs WHERE mode = ? ORDER BY id DESC LIMIT ?",
                    (mode, safe_limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM audio_logs ORDER BY id DESC LIMIT ?",
                    (safe_limit,),
                ).fetchall()

            results = []
            for r in rows:
                d = dict(r)
                for bool_col in ("verified", "speaker_match", "word_match", "enrolled"):
                    if d[bool_col] is not None:
                        d[bool_col] = bool(d[bool_col])
                results.append(d)
            return results

    def clear_audio_logs(self) -> int:
        with self._lock, self._connect() as conn:
            cur = conn.execute("DELETE FROM audio_logs")
            return int(cur.rowcount)

    def add_telemetry(
        self, source: str, event_type: str, data: dict[str, Any]
    ) -> dict[str, Any]:
        now = _utc_now_iso()
        payload_str = json.dumps(data, ensure_ascii=False)
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO telemetry_logs (source, event_type, payload_json, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (source.strip() or "gateway01", event_type.strip() or "sensor", payload_str, now),
            )
            return {
                "id": cur.lastrowid,
                "source": source.strip() or "gateway01",
                "event_type": event_type.strip() or "sensor",
                "data": data,
                "created_at": now,
            }

    def list_telemetry(
        self, limit: int = 50, event_type: str | None = None
    ) -> list[dict[str, Any]]:
        safe_limit = max(1, min(int(limit), 500))
        with self._lock, self._connect() as conn:
            if event_type:
                rows = conn.execute(
                    "SELECT * FROM telemetry_logs WHERE event_type = ? ORDER BY id DESC LIMIT ?",
                    (event_type, safe_limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM telemetry_logs ORDER BY id DESC LIMIT ?",
                    (safe_limit,),
                ).fetchall()
            return [
                {
                    "id": r["id"],
                    "source": r["source"],
                    "event_type": r["event_type"],
                    "data": json.loads(r["payload_json"]),
                    "created_at": r["created_at"],
                }
                for r in rows
            ]

    # -------------------------
    # NETPIE Timestamped Sensor Store
    # -------------------------
    @staticmethod
    def _format_netpie_row(row: sqlite3.Row) -> dict[str, Any]:
        raw_data = json.loads(row["data_json"])
        return {
            "id": int(row["id"]),
            "device_id": row["device_id"],
            "netpie_rev": row["netpie_rev"],
            "recorded_at": row["recorded_at"],
            "recorded_at_ms": int(row["recorded_at_ms"]),
            "netpie_modified_at": row["netpie_modified_at"],
            "sensor_connected": None if row["sensor_connected"] is None else bool(row["sensor_connected"]),
            "light_raw": row["light_raw"],
            "light_percent": row["light_percent"],
            "gps_fix": None if row["gps_fix"] is None else bool(row["gps_fix"]),
            "gps_lat": row["gps_lat"],
            "gps_lon": row["gps_lon"],
            "gps_alt_m": row["gps_alt_m"],
            "gps_speed_kmh": row["gps_speed_kmh"],
            "distance_min_cm": row["distance_min_cm"],
            "distance_avg_cm": row["distance_avg_cm"],
            "vibration_count": row["vibration_count"],
            "accel_peak_g": row["accel_peak_g"],
            "gyro_peak_dps": row["gyro_peak_dps"],
            "record_state": row["record_state"],
            "speaker_state": row["speaker_state"],
            "data": raw_data,
        }

    def save_netpie_shadow(
        self,
        shadow_payload: dict[str, Any],
        skip_if_unchanged: bool = False,
    ) -> tuple[dict[str, Any], bool]:
        """
        Store a NETPIE shadow snapshot in SQLite `netpie_sensor_logs` with exact timestamps.
        Returns `(record_dict, was_inserted)`.
        """
        device_id = str(shadow_payload.get("device_id") or "unknown")
        rev = shadow_payload.get("rev")
        netpie_mod = shadow_payload.get("netpie_modified_at")
        data: dict[str, Any] = dict(shadow_payload.get("data") or {})

        recorded_at = _utc_now_iso()
        recorded_at_ms = _now_epoch_ms()

        with self._lock, self._connect() as conn:
            if skip_if_unchanged:
                last = conn.execute(
                    "SELECT * FROM netpie_sensor_logs WHERE device_id = ? ORDER BY id DESC LIMIT 1",
                    (device_id,),
                ).fetchone()
                if last is not None:
                    same_rev = rev is not None and last["netpie_rev"] == rev
                    same_mod = netpie_mod is not None and last["netpie_modified_at"] == netpie_mod
                    if same_rev or (rev is None and same_mod):
                        return self._format_netpie_row(last), False

            def _opt_bool(key: str) -> int | None:
                return None if key not in data or data[key] is None else int(bool(data[key]))

            cur = conn.execute(
                """
                INSERT INTO netpie_sensor_logs (
                    device_id, netpie_rev, sensor_connected,
                    light_raw, light_percent,
                    gps_fix, gps_lat, gps_lon, gps_alt_m, gps_speed_kmh,
                    distance_min_cm, distance_avg_cm, vibration_count,
                    accel_peak_g, gyro_peak_dps,
                    record_state, speaker_state,
                    data_json, netpie_modified_at, recorded_at, recorded_at_ms
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    device_id,
                    int(rev) if rev is not None else None,
                    _opt_bool("sensor_connected"),
                    data.get("light_raw"),
                    data.get("light_percent"),
                    _opt_bool("gps_fix"),
                    data.get("gps_lat"),
                    data.get("gps_lon"),
                    data.get("gps_alt_m"),
                    data.get("gps_speed_kmh"),
                    data.get("distance_min_cm"),
                    data.get("distance_avg_cm"),
                    data.get("vibration_count"),
                    data.get("accel_peak_g"),
                    data.get("gyro_peak_dps"),
                    data.get("record_state"),
                    data.get("speaker_state"),
                    json.dumps(data, ensure_ascii=False),
                    netpie_mod,
                    recorded_at,
                    recorded_at_ms,
                ),
            )
            row = conn.execute(
                "SELECT * FROM netpie_sensor_logs WHERE id = ?", (cur.lastrowid,)
            ).fetchone()
            assert row is not None
            return self._format_netpie_row(row), True

    def list_netpie_logs(
        self,
        limit: int = 50,
        since_ms: int | None = None,
        until_ms: int | None = None,
    ) -> list[dict[str, Any]]:
        safe_limit = max(1, min(int(limit), 1000))
        clauses: list[str] = []
        params: list[Any] = []
        if since_ms is not None:
            clauses.append("recorded_at_ms >= ?")
            params.append(int(since_ms))
        if until_ms is not None:
            clauses.append("recorded_at_ms <= ?")
            params.append(int(until_ms))
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(safe_limit)

        with self._lock, self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM netpie_sensor_logs {where_sql} ORDER BY recorded_at_ms DESC, id DESC LIMIT ?",
                params,
            ).fetchall()
            return [self._format_netpie_row(r) for r in rows]

    def get_latest_netpie_log(self) -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM netpie_sensor_logs ORDER BY recorded_at_ms DESC, id DESC LIMIT 1"
            ).fetchone()
            return self._format_netpie_row(row) if row is not None else None

    def clear_netpie_logs(self) -> int:
        with self._lock, self._connect() as conn:
            cur = conn.execute("DELETE FROM netpie_sensor_logs")
            return int(cur.rowcount)


store = BackendStore()
