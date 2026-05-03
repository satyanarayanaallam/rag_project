"""
api/routes/health.py
────────────────────
GET /health — system status check.

Returns LM Studio connectivity, index status, and uptime.
Used for monitoring and as a startup readiness check.
"""

import time
import urllib.request

from fastapi import APIRouter, Depends

from api.models import HealthResponse
from api.dependencies import AppState, get_app_state
from config import settings

router = APIRouter()

# Track server start time for uptime calculation
_start_time = time.time()


def _check_lm_studio() -> bool:
    """Quick ping to LM Studio — returns True if reachable."""
    try:
        url = settings.lm_studio_base_url.rstrip("/v1") + "/v1/models"
        req = urllib.request.Request(url)
        with urllib.request.urlopen(req, timeout=3):
            return True
    except Exception:
        return False


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Health check",
    description="Check the status of LM Studio, the FAISS index, and overall system readiness.",
)
async def health_endpoint(
    state: AppState = Depends(get_app_state),
) -> HealthResponse:

    lm_studio_up = _check_lm_studio()
    index_loaded = state.ready and state.vector_store is not None

    if lm_studio_up and index_loaded:
        status = "ok"
    elif index_loaded:
        status = "degraded"   # Index fine but LM Studio down
    else:
        status = "error"

    return HealthResponse(
        status=status,
        model=settings.model_name,
        lm_studio_url=settings.lm_studio_base_url,
        lm_studio_up=lm_studio_up,
        index_loaded=index_loaded,
        index_size=state.index_size,
        uptime_seconds=round(time.time() - _start_time, 1),
    )
