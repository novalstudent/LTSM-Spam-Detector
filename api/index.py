import os
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any

from fastapi import APIRouter, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.predictor import SpamDetectorService  # noqa: E402

MODEL_DIR = PROJECT_ROOT / "artifacts" / "model"
PUBLIC_DIR = PROJECT_ROOT / "public"

# Nonaktifkan dokumentasi interaktif Swagger & skema OpenAPI otomatis saat berjalan di Vercel/Produksi
IS_PRODUCTION = bool(
    os.environ.get("VERCEL")
    or os.environ.get("VERCEL_ENV")
    or os.environ.get("DISABLE_DOCS")
)

# Konfigurasi Rate Limiter per IP (sliding window in-memory)
RATE_LIMIT_MAX_REQUESTS = int(os.environ.get("RATE_LIMIT_MAX_REQUESTS", "25"))
RATE_LIMIT_WINDOW_SECONDS = int(os.environ.get("RATE_LIMIT_WINDOW_SECONDS", "60"))
MAX_TRACKED_IPS = 2000

_rate_limit_store: dict[str, deque[float]] = {}

RECOMMENDATIONS = {
    "normal": (
        "Tidak ditemukan pola penipuan atau promosi agresif. "
        "Tetap pastikan identitas pengirim apabila pesan berasal dari nomor baru."
    ),
    "penipuan": (
        "Pesan terindikasi penipuan atau phishing. Jangan mengklik tautan, "
        "jangan menginstal file .APK, dan jangan membagikan kode OTP maupun PIN."
    ),
    "promo": (
        "Pesan terindikasi penawaran promosi komersial. Pastikan penawaran berasal dari "
        "aplikasi atau kanal resmi penyedia layanan sebelum bertransaksi."
    ),
}

_detector_instance: SpamDetectorService | None = None


def get_detector() -> SpamDetectorService:
    global _detector_instance
    if _detector_instance is None:
        _detector_instance = SpamDetectorService(MODEL_DIR)
    return _detector_instance


def _build_allowed_origins() -> list[str]:
    origins = [
        "http://localhost:8000",
        "http://127.0.0.1:8000",
    ]
    for env_key in ("VERCEL_URL", "VERCEL_PROJECT_PRODUCTION_URL"):
        val = (os.environ.get(env_key) or "").strip()
        if val:
            if not val.startswith(("http://", "https://")):
                val = f"https://{val}"
            if val not in origins:
                origins.append(val)
    return origins


def _get_client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        first_ip = forwarded.split(",")[0].strip()
        if first_ip:
            return first_ip
    real_ip = request.headers.get("x-real-ip")
    if real_ip and real_ip.strip():
        return real_ip.strip()
    return request.client.host if request.client else "unknown"


def _enforce_rate_limit(request: Request) -> None:
    now = time.monotonic()
    cutoff = now - RATE_LIMIT_WINDOW_SECONDS
    client_ip = _get_client_ip(request)

    # Cegah pertumbuhan memori berlebih saat trafik tinggi
    if len(_rate_limit_store) >= MAX_TRACKED_IPS and client_ip not in _rate_limit_store:
        stale_ips = [ip for ip, ts in _rate_limit_store.items() if not ts or ts[-1] < cutoff]
        for ip in stale_ips:
            _rate_limit_store.pop(ip, None)

    timestamps = _rate_limit_store.setdefault(client_ip, deque())
    while timestamps and timestamps[0] < cutoff:
        timestamps.popleft()

    if len(timestamps) >= RATE_LIMIT_MAX_REQUESTS:
        raise HTTPException(
            status_code=429,
            detail=(
                "Terlalu banyak permintaan dalam waktu singkat. "
                "Silakan tunggu sekitar 1 menit sebelum mencoba kembali."
            ),
            headers={"Retry-After": str(RATE_LIMIT_WINDOW_SECONDS)},
        )

    timestamps.append(now)


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=4000, description="Teks pesan SMS atau WhatsApp")


app = FastAPI(
    title="SpamGuard ID — Bi-LSTM Spam Detector",
    version="2.1.0",
    docs_url=None if IS_PRODUCTION else "/api/docs",
    openapi_url=None if IS_PRODUCTION else "/api/openapi.json",
    redoc_url=None,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_build_allowed_origins(),
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


router = APIRouter()


@router.get("/health")
def health_check() -> dict[str, Any]:
    svc = get_detector()
    return {
        "status": "ok",
        "model_loaded": True,
        "load_time_ms": svc.load_time_ms,
    }


@router.get("/model-info")
def model_info() -> dict[str, Any]:
    svc = get_detector()
    cfg = svc.config
    return {
        "model_name": cfg.get("model_name"),
        "engine": cfg.get("engine"),
        "architecture": (
            f"Embedding({cfg.get('embed_dim')}, mask_zero) -> "
            f"Bi-LSTM({cfg.get('lstm_units')}x2 + MeanPool) -> "
            f"Dense({cfg.get('hidden_dim')}, ReLU) -> Softmax(3)"
        ),
        "total_parameters": cfg.get("total_parameters"),
        "vocab_size": cfg.get("vocab_size"),
        "max_len": cfg.get("max_len"),
        "classes": cfg.get("classes"),
        "dataset": cfg.get("dataset"),
        "metrics_test": cfg.get("metrics_test"),
        "artifact_sizes": cfg.get("artifact_sizes"),
        "license": "CC BY-SA 4.0 (Rahmi & Wibisono 2016/2018 + Suplemen Modern Indonesia)",
    }


@router.post("/predict")
def predict_message(payload: PredictRequest, request: Request) -> dict[str, Any]:
    _enforce_rate_limit(request)

    cleaned_input = payload.text.strip()
    if not cleaned_input:
        raise HTTPException(
            status_code=400,
            detail="Teks pesan tidak boleh kosong. Masukkan atau tempel pesan yang ingin diperiksa.",
        )

    svc = get_detector()
    result = svc.predict(cleaned_input)
    tokens = result["cleaned_text"].split() if result["cleaned_text"] else []

    return {
        **result,
        "token_count": len(tokens),
        "max_len": svc.max_len,
        "recommendation": RECOMMENDATIONS.get(result["label_key"], ""),
    }


# Daftarkan rute di /api/* dan juga tanpa prefix, karena Vercel dapat meneruskan
# path ke fungsi Python dengan atau tanpa awalan /api.
app.include_router(router, prefix="/api")
app.include_router(router)

if PUBLIC_DIR.exists():
    app.mount("/", StaticFiles(directory=str(PUBLIC_DIR), html=True), name="public")
