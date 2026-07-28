import json
from typing import Any, Dict, Mapping, Optional

from .state import EDASCState


def active_services_for_mode(mode: str) -> Dict[str, bool]:
    """Return the logical service activations used in the BECS prototype."""

    return {
        "feature_service": True,
        "anomaly_service": mode in ("L1", "L2"),
        "forensic_logger": mode == "L2",
    }


def build_transmission(
    sample: Mapping[str, Any],
    *,
    mode: str,
    event: str,
    features: Mapping[str, float],
    state: EDASCState,
    window_len: int,
    l0_emit_every: int = 5,
    metadata: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Build the original multi-fidelity payload and its accounting record."""

    send_sample = True
    send_features = True
    if mode == "L0" and int(sample["seq"]) % max(1, l0_emit_every) != 0:
        send_sample = False
        send_features = False

    services = active_services_for_mode(mode)
    payload: Dict[str, Any] = {
        "edasc": {
            "mode": mode,
            "event": event,
            "burst_until_t": state.burst_until_t,
            "window_len": window_len,
            "services": services,
        }
    }

    if send_features and features:
        payload["edasc"]["features"] = dict(features)
    if metadata:
        payload["edasc"]["adaptive"] = dict(metadata)
    if mode in ("L1", "L2") and send_sample:
        payload["sample"] = dict(sample)
    if mode == "L2":
        payload["edasc"]["burst"] = True

    wire = json.dumps(payload, ensure_ascii=False)
    bytes_calc = len(wire.encode("utf-8"))
    emitted = bool(send_sample or send_features)

    return {
        "payload": payload,
        "services": services,
        "emitted": emitted,
        "bytes_calc": bytes_calc,
        "bytes_sent": bytes_calc if emitted else 0,
    }
