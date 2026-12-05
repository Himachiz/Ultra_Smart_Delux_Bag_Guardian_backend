from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

import httpx

from config import NETPIE_API_BASE, NETPIE_CLIENT_ID, NETPIE_DEVICE_NAME, NETPIE_TOKEN

LOCAL_TZ = timezone(timedelta(hours=7))  # Thailand ICT (UTC+7)


class NetpieError(RuntimeError):
    """Raised when NETPIE is not configured or returns an HTTP/network error."""

    def __init__(self, message: str, status_code: int = 502) -> None:
        super().__init__(message)
        self.status_code = status_code


def is_netpie_configured() -> bool:
    return bool(NETPIE_CLIENT_ID and NETPIE_TOKEN)


def _auth_headers() -> dict[str, str]:
    if not is_netpie_configured():
        raise NetpieError(
            "NETPIE credentials (NETPIE_CLIENT_ID and NETPIE_TOKEN) are not set in backend/.env.",
            status_code=400,
        )
    return {"Authorization": f"Device {NETPIE_CLIENT_ID}:{NETPIE_TOKEN}"}


def epoch_ms_to_iso_ict(epoch_val: int | float | None) -> str | None:
    """Convert NETPIE `modified` timestamp (ms or s) to ISO-8601 UTC+7 string."""
    if not epoch_val:
        return None
    val = float(epoch_val)
    # NETPIE `modified` is typically epoch milliseconds (13 digits)
    seconds = val / 1000.0 if val > 1e11 else val
    return datetime.fromtimestamp(seconds, tz=LOCAL_TZ).isoformat()


async def fetch_netpie_shadow() -> dict[str, Any]:
    """
    Query latest Device Shadow JSON from NETPIE 2020 REST API:
    GET https://api.netpie.io/v2/device/shadow/data
    Does NOT interrupt the ESP32's MQTT connection.
    """
    headers = _auth_headers()
    url = f"{NETPIE_API_BASE}/shadow/data"
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.get(url, headers=headers)
    except httpx.RequestError as exc:
        raise NetpieError(f"Failed to reach NETPIE API: {exc}", status_code=502) from exc

    if resp.status_code != 200:
        raise NetpieError(
            f"NETPIE API returned HTTP {resp.status_code}: {resp.text[:300]}",
            status_code=502 if resp.status_code >= 500 else resp.status_code,
        )

    payload = resp.json()
    if not isinstance(payload, dict):
        raise NetpieError("Unexpected non-JSON-object response from NETPIE shadow API.")

    raw_data = payload.get("data") if isinstance(payload.get("data"), dict) else payload
    modified_raw = payload.get("modified")
    return {
        "device_id": str(payload.get("deviceid") or NETPIE_CLIENT_ID),
        "rev": payload.get("rev"),
        "modified_raw": modified_raw,
        "netpie_modified_at": epoch_ms_to_iso_ict(modified_raw),
        "data": raw_data,
    }


async def send_netpie_command(command_text: str, device_name: str | None = None) -> dict[str, Any]:
    """
    Publish a command message to the ESP32 Gateway via NETPIE REST API:
    PUT https://api.netpie.io/v2/device/message/bag/<device_name>/cmd
    """
    headers = {**_auth_headers(), "Content-Type": "text/plain; charset=utf-8"}
    target_device = (device_name or NETPIE_DEVICE_NAME).strip()
    topic_path = f"bag/{target_device}/cmd"
    url = f"{NETPIE_API_BASE}/message/{topic_path}"
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.put(url, headers=headers, content=command_text.encode("utf-8"))
    except httpx.RequestError as exc:
        raise NetpieError(f"Failed to publish command to NETPIE: {exc}", status_code=502) from exc

    if resp.status_code not in (200, 201, 202, 204):
        raise NetpieError(
            f"NETPIE command publish failed (HTTP {resp.status_code}): {resp.text[:300]}",
            status_code=502 if resp.status_code >= 500 else resp.status_code,
        )

    return {
        "sent": True,
        "topic": f"@msg/{topic_path}",
        "command": command_text,
        "timestamp": datetime.now(LOCAL_TZ).isoformat(),
    }
