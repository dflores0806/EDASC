import io
import time
import json
import threading
from typing import Optional, Dict, Any, List

import pandas as pd
from fastapi import FastAPI, UploadFile, File, HTTPException, Body
from fastapi.responses import HTMLResponse, StreamingResponse, PlainTextResponse, FileResponse
from fastapi.staticfiles import StaticFiles

from edasc.config import EDASCConfig
from edasc.controllers.rule_based import detect_event, policy
from edasc.features import compute_features
from edasc.payload import build_transmission
from edasc.state import EDASCState

# -----------------------
# FastAPI app
# -----------------------
app = FastAPI()

# Sirve /static/* (incluye index.html y data.csv si los pones ahí)
app.mount("/static", StaticFiles(directory="static"), name="static")

CSV_LOCK = threading.Lock()
CSV_DF: Optional[pd.DataFrame] = None

STREAM_LOCK = threading.Lock()
STREAM_RUNNING = False
STREAM_SPEED = 1.0
STREAM_RESET_FLAG = False

RUNTIME_LOCK = threading.Lock()
RUNTIME_CFG = {
    "window_s": 30,
    "cooldown_s": 30,
    "burst_s": 120,
    "warning_vwc": 0.20,
    "critical_vwc": 0.16,
    "warning_vpd": 0.65,
    "critical_vpd": 0.90,
    "l0_emit_every": 5,   # L0 emite 1 de cada N filas (reduce tráfico)
    "autotuned": False,
    "autotune_quantiles": {},
}

LOG_LOCK = threading.Lock()
LOG_ROWS: List[Dict[str, Any]] = []


def _parse_csv_to_df(content: bytes) -> pd.DataFrame:
    try:
        # Si tu CSV va con coma, esto está bien por defecto
        df = pd.read_csv(io.BytesIO(content))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"CSV inválido: {e}")

    required = [
        "t_s", "seq", "airTempC", "airRH", "solarRad_Wm2", "wind_mps",
        "vpd_kPa", "soilVWC", "leafTempC", "leafWetness"
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise HTTPException(status_code=400, detail=f"Faltan columnas: {missing}")

    # enforce numeric
    for c in required:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=required).reset_index(drop=True)

    if df.empty:
        raise HTTPException(status_code=400, detail="CSV sin filas válidas tras limpiar NaNs.")

    return df



def _autotune_thresholds_from_df(df: pd.DataFrame, window_s: int) -> Dict[str, Any]:
    """Compute dataset-aware thresholds from rolling-window statistics.

    We derive thresholds from quantiles of rolling features:
      - soilVWC_min (lower is worse)  -> warning/critical at higher/lower quantiles
      - vpd_max     (higher is worse) -> warning/critical at lower/higher quantiles

    This provides robust defaults that adapt to the dataset distribution.
    Assumption: samples are approximately 1 Hz (t_s in seconds).
    """
    win = max(5, int(window_s))
    tmp = df.copy()

    # Ensure numeric (safe if already cleaned)
    for c in ("soilVWC", "vpd_kPa"):
        tmp[c] = pd.to_numeric(tmp[c], errors="coerce")
    tmp = tmp.dropna(subset=["soilVWC", "vpd_kPa"])
    if tmp.empty:
        raise HTTPException(status_code=400, detail="No valid rows to auto-tune thresholds.")

    soil_min = tmp["soilVWC"].rolling(win, min_periods=5).min().dropna()
    vpd_max = tmp["vpd_kPa"].rolling(win, min_periods=5).max().dropna()

    if soil_min.empty or vpd_max.empty:
        raise HTTPException(status_code=400, detail="Not enough samples to auto-tune thresholds.")

    # Quantile policy (can be adjusted)
    q_warn_vwc = 0.20
    q_crit_vwc = 0.10
    q_warn_vpd = 0.80
    q_crit_vpd = 0.90

    warning_vwc = float(soil_min.quantile(q_warn_vwc))
    critical_vwc = float(soil_min.quantile(q_crit_vwc))
    warning_vpd = float(vpd_max.quantile(q_warn_vpd))
    critical_vpd = float(vpd_max.quantile(q_crit_vpd))

    # Safety: ensure ordering
    if critical_vwc > warning_vwc:
        critical_vwc, warning_vwc = warning_vwc, critical_vwc
    if critical_vpd < warning_vpd:
        critical_vpd, warning_vpd = warning_vpd, critical_vpd

    return {
        "warning_vwc": warning_vwc,
        "critical_vwc": critical_vwc,
        "warning_vpd": warning_vpd,
        "critical_vpd": critical_vpd,
        "quantiles": {
            "soilVWC_min_warning_q": q_warn_vwc,
            "soilVWC_min_critical_q": q_crit_vwc,
            "vpd_max_warning_q": q_warn_vpd,
            "vpd_max_critical_q": q_crit_vpd,
        },
        "rolling_window_samples": win,
        "rolling_samples_used": int(min(len(soil_min), len(vpd_max))),
    }


def sse_pack(event: str, data: Dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


# -----------------------
# Rutas base
# -----------------------
@app.get("/", response_class=HTMLResponse)
def home():
    # Sirve el index desde static/
    return FileResponse("static/index.html", media_type="text/html; charset=utf-8")


# (Opcional) para que /data.csv funcione también (y no solo /static/data.csv)
@app.get("/data.csv")
def get_data_csv():
    return FileResponse("static/data.csv", media_type="text/csv; charset=utf-8")


@app.post("/upload")
async def upload_csv(file: UploadFile = File(...)):
    content = await file.read()
    df = _parse_csv_to_df(content)

    global CSV_DF
    with CSV_LOCK:
        CSV_DF = df

    return {"ok": True, "rows": int(len(df)), "cols": list(df.columns)}


# -----------------------
# Control stream
# -----------------------
@app.post("/control/start")
def start_stream(speed: float = 1.0):
    if speed <= 0:
        raise HTTPException(status_code=400, detail="speed debe ser > 0")
    global STREAM_RUNNING, STREAM_SPEED, STREAM_RESET_FLAG
    with STREAM_LOCK:
        STREAM_RUNNING = True
        STREAM_SPEED = float(speed)
        STREAM_RESET_FLAG = False
    return {"ok": True, "running": True, "speed": STREAM_SPEED}


@app.post("/control/stop")
def stop_stream():
    global STREAM_RUNNING
    with STREAM_LOCK:
        STREAM_RUNNING = False
    return {"ok": True, "running": False}


@app.post("/control/reset")
def reset_stream():
    global STREAM_RESET_FLAG
    with STREAM_LOCK:
        STREAM_RESET_FLAG = True
    return {"ok": True}


@app.post("/control/clear_logs")
def clear_logs():
    with LOG_LOCK:
        LOG_ROWS.clear()
    return {"ok": True}


# -----------------------
# Config
# -----------------------
@app.get("/config")
def get_config():
    # ✅ IMPORTANTE: aquí damos al dashboard la ruta real del CSV
    with RUNTIME_LOCK:
        return {
            "cfg": dict(RUNTIME_CFG),
            "csv_url": "/static/data.csv",  # <- donde está tu data.csv
            "delimiter": ",",               # <- tu CSV va con coma
        }


@app.post("/config")
def set_config(cfg: dict = Body(...)):
    with RUNTIME_LOCK:
        for k, v in cfg.items():
            if k in RUNTIME_CFG:
                RUNTIME_CFG[k] = v
        return {"ok": True, "cfg": dict(RUNTIME_CFG)}


@app.post("/config/autotune")
def autotune_config():
    """Auto-tune warning/critical thresholds from the currently loaded CSV.

    This makes the demo and evaluation reproducible and dataset-aware by deriving
    thresholds from rolling-window statistics (quantiles).
    """
    with CSV_LOCK:
        df = CSV_DF
    if df is None:
        raise HTTPException(status_code=400, detail="Upload a CSV first via /upload before auto-tuning.")

    with RUNTIME_LOCK:
        window_s = int(RUNTIME_CFG.get("window_s", 30))

    tuned = _autotune_thresholds_from_df(df, window_s=window_s)

    with RUNTIME_LOCK:
        RUNTIME_CFG["warning_vwc"] = tuned["warning_vwc"]
        RUNTIME_CFG["critical_vwc"] = tuned["critical_vwc"]
        RUNTIME_CFG["warning_vpd"] = tuned["warning_vpd"]
        RUNTIME_CFG["critical_vpd"] = tuned["critical_vpd"]
        # optional metadata
        RUNTIME_CFG["autotuned"] = True
        RUNTIME_CFG["autotune_quantiles"] = tuned["quantiles"]

        cfg_out = dict(RUNTIME_CFG)

    return {"ok": True, "cfg": cfg_out, "tuned": tuned}


# -----------------------
# Export
# -----------------------
def csv_dict_writer(buf: io.StringIO, fieldnames):
    import csv
    writer = csv.DictWriter(buf, fieldnames=list(fieldnames))
    return {"writer": writer}


@app.get("/export/log.csv")
def export_log_csv():
    with LOG_LOCK:
        rows = list(LOG_ROWS)
    if not rows:
        return PlainTextResponse("No hay logs aún. Ejecuta el stream.", status_code=400)

    buf = io.StringIO()
    wr = csv_dict_writer(buf, rows[0].keys())
    wr["writer"].writeheader()
    wr["writer"].writerows(rows)
    return PlainTextResponse(buf.getvalue(), media_type="text/csv; charset=utf-8")



@app.get("/export/summary.json")
def export_summary():
    with LOG_LOCK:
        rows = list(LOG_ROWS)
    if not rows:
        return {"ok": False, "msg": "No logs yet"}

    total_bytes_sent = sum(int(r.get("bytes_sent", 0)) for r in rows)
    total_bytes_calc = sum(int(r.get("bytes_calc", 0)) for r in rows)
    sent_msgs = sum(int(r.get("emitted", 1)) for r in rows)  # legacy logs assume emitted=1

    modes = {"L0": 0, "L1": 0, "L2": 0}
    events = {"NORMAL": 0, "WARNING": 0, "CRITICAL": 0, "WARMUP": 0}
    bytes_by_mode = {"L0": 0, "L1": 0, "L2": 0}
    msgs_by_mode = {"L0": 0, "L1": 0, "L2": 0}

    for r in rows:
        m = r.get("mode", "L0")
        e = r.get("event", "WARMUP")
        emitted = int(r.get("emitted", 1))
        modes[m] = modes.get(m, 0) + 1
        events[e] = events.get(e, 0) + 1
        bytes_by_mode[m] = bytes_by_mode.get(m, 0) + int(r.get("bytes_sent", 0))
        msgs_by_mode[m] = msgs_by_mode.get(m, 0) + emitted

    n = len(rows)
    return {
        "ok": True,
        "samples_logged": n,
        "sent_msgs": sent_msgs,
        "total_bytes_sent": total_bytes_sent,
        "total_bytes_calc": total_bytes_calc,
        "bytes_by_mode": bytes_by_mode,
        "msgs_by_mode": msgs_by_mode,
        "mode_share": {k: (modes.get(k, 0) / n) for k in modes},
        "event_counts": events,
    }


# -----------------------
# Stream SSE
# -----------------------
@app.get("/stream")
def stream_sse():
    with CSV_LOCK:
        df = CSV_DF
    if df is None:
        raise HTTPException(status_code=400, detail="Sube un CSV primero en /upload")

    cfg = EDASCConfig()
    st = EDASCState()

    idx = 0
    window: List[Dict[str, float]] = []

    def gen():
        nonlocal idx, window, df, st, cfg

        yield sse_pack("status", {"msg": "stream_ready", "rows": int(len(df))})

        while True:
            with STREAM_LOCK:
                running = STREAM_RUNNING
                speed = STREAM_SPEED
                reset = STREAM_RESET_FLAG

            if reset:
                with STREAM_LOCK:
                    globals()["STREAM_RESET_FLAG"] = False
                idx = 0
                window = []
                st = EDASCState()
                yield sse_pack("status", {"msg": "reset_done"})

            if not running:
                yield sse_pack("heartbeat", {"ts": time.time()})
                time.sleep(0.5)
                continue

            if idx >= len(df):
                yield sse_pack("status", {"msg": "eof"})
                with STREAM_LOCK:
                    globals()["STREAM_RUNNING"] = False
                continue

            # runtime config
            with RUNTIME_LOCK:
                rcfg = dict(RUNTIME_CFG)

            cfg.window_s = int(rcfg["window_s"])
            cfg.cooldown_s = int(rcfg["cooldown_s"])
            cfg.burst_s = int(rcfg["burst_s"])
            cfg.warning_vwc = float(rcfg["warning_vwc"])
            cfg.critical_vwc = float(rcfg["critical_vwc"])
            cfg.warning_vpd = float(rcfg["warning_vpd"])
            cfg.critical_vpd = float(rcfg["critical_vpd"])
            l0_emit_every = max(1, int(rcfg["l0_emit_every"]))

            row = df.iloc[idx].to_dict()
            sample = {
                "t_s": float(row["t_s"]),
                "seq": int(row["seq"]),
                "airTempC": float(row["airTempC"]),
                "airRH": float(row["airRH"]),
                "solarRad_Wm2": float(row["solarRad_Wm2"]),
                "wind_mps": float(row["wind_mps"]),
                "vpd_kPa": float(row["vpd_kPa"]),
                "soilVWC": float(row["soilVWC"]),
                "leafTempC": float(row["leafTempC"]),
                "leafWetness": float(row["leafWetness"]),
            }
            idx += 1

            # window update based on t_s
            window.append(sample)
            t_now = sample["t_s"]
            t_min = t_now - cfg.window_s
            while window and window[0]["t_s"] < t_min:
                window.pop(0)

            # EDASC
            if len(window) >= 5:
                feats = compute_features(window)
                event = detect_event(feats, cfg)
                mode = policy(event, t_now, st, cfg)
            else:
                feats = {}
                event = "WARMUP"
                mode = st.mode

            transmission = build_transmission(
                sample,
                mode=mode,
                event=event,
                features=feats,
                state=st,
                window_len=len(window),
                l0_emit_every=l0_emit_every,
            )
            payload = transmission["payload"]
            services = transmission["services"]
            emitted = transmission["emitted"]
            bytes_calc = transmission["bytes_calc"]
            bytes_sent = transmission["bytes_sent"]

            # Log (record both computed and emitted bytes for evaluation reproducibility)
            log_row = {
                "t_s": sample["t_s"],
                "seq": sample["seq"],
                "mode": mode,
                "event": event,
                "emitted": int(emitted),
                "bytes_sent": int(bytes_sent),
                "bytes_calc": int(bytes_calc),
                "feature_service": int(services["feature_service"]),
                "anomaly_service": int(services["anomaly_service"]),
                "forensic_logger": int(services["forensic_logger"]),
            }
            with LOG_LOCK:
                LOG_ROWS.append(log_row)

            # If nothing to send (L0 downsample), just wait
            if not emitted:
                time.sleep(1.0 / speed)
                continue

            yield sse_pack("data", payload)
            time.sleep(1.0 / speed)

    # ✅ CORREGIDO: SSE correcto
    return StreamingResponse(gen(), media_type="text/event-stream")
