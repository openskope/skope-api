import logging
import math
import anyio
from pathlib import Path

import httpx
import sentry_sdk
from sentry_sdk.integrations.asgi import SentryAsgiMiddleware
from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.middleware.body_limit import RequestBodyLimitMiddleware
from starlette.status import HTTP_422_UNPROCESSABLE_CONTENT
from contextlib import asynccontextmanager

from app.core.job_control import JobContractError
from app.telemetry import RequestTimingMiddleware, log_event
from app.config import get_settings
from app.exceptions import TimeseriesValidationError
from app.registry.compose import (
    Refusal,
    ReleaseRefused,
    load_pin,
    log_refusals,
    verify_releases,
)
from app.registry.display import DisplayFileError, check_display, load_display
from app.palette_identity import colormap_name
from app.registry.metadata import build_metadata
from app.store.jobs import cleanup_stale_jobs, create_job_store
from app.routers import api

settings = get_settings()
logger = logging.getLogger(__name__)


def compose_registry():
    """Check the pinned releases and the display files, and compose the registry.

    On any failed check (PIN-004, DISP-012, DISP-013), log each failure and
    raise, so the process exits instead of serving some datasets.
    """
    pin = load_pin(Path(settings.release_pin_path))
    try:
        registry = verify_releases(pin, Path(settings.release_root))
        try:
            preferences, palettes = load_display(
                Path(settings.display_preferences_path),
                Path(settings.display_palettes_path),
            )
        except DisplayFileError as exc:
            raise ReleaseRefused(
                [Refusal("DISP-012", "-", "-", "display files are valid", "valid", exc)]
            ) from exc
        refusals = check_display(registry, preferences, palettes)
        if refusals:
            raise ReleaseRefused(refusals)
    except ReleaseRefused as exc:
        log_refusals(exc.refusals)
        raise
    logger.info(
        "Serving %s",
        ", ".join(r.overview.release_id for r in registry.releases.values()),
    )
    return registry, preferences, palettes


@asynccontextmanager
async def lifespan(app: FastAPI):
    cleanup_stale_jobs()
    logger.info("Stale jobs cleaned up.")

    job_store = create_job_store(
        settings.redis_url, password_file=settings.redis_password_file
    )
    # The limits ensure we don't overwhelm Titiler while handling concurrency
    limits = httpx.Limits(max_keepalive_connections=20, max_connections=100)
    async_client = httpx.AsyncClient(
        timeout=httpx.Timeout(10.0, read=60.0), limits=limits
    )
    try:
        (
            app.state.registry,
            app.state.display,
            app.state.palettes,
        ) = compose_registry()
        app.state.metadata = build_metadata(
            app.state.registry, app.state.display, app.state.palettes
        )
        app.state.tile_variables = {
            variable.tile_url_template: (dataset.id, variable.id)
            for dataset in app.state.metadata.datasets
            for variable in dataset.variables
        }
        app.state.colormaps = {
            name: colormap_name(palette.kind, palette.colors)
            for name, palette in app.state.palettes.root.items()
        }
        await job_store.healthcheck()
        app.state.client = async_client
        app.state.job_store = job_store
        app.state.analysis_limiter = anyio.CapacityLimiter(1)

        yield
    finally:
        await async_client.aclose()
        await job_store.close()


app = FastAPI(
    title="SKOPE API Services",
    version="0.1.0",
    description="""
Discover datasets, request raster tiles, and extract or analyze time series.

### Extract a time series

1. Find a dataset, variable, and time range in `GET /metadata`.
2. Send `POST /timeseries/extract` with an `Idempotency-Key` for this attempt.
   The `202` response includes a `job_id`.
3. Poll `GET /timeseries/status/{job_id}` for the result. After `SUCCESS`,
   pass the same ID as `extraction_id` to `POST /timeseries/analyze` to change
   analysis options without reading the rasters again.

[Run the extraction quickstart](https://github.com/openskope/skope-api/blob/main/docs/extraction-quickstart.md).

### Versions

The version next to the Swagger title is the API document version.
`GET /version` identifies the running software build and environment. The
software is published under [CalVer release tags](https://github.com/openskope/skope-api/releases).
`GET /metadata` reports its response format as `schema_version` and identifies
each dataset release separately.
""".strip(),
    lifespan=lifespan,
)
app.add_middleware(
    RequestBodyLimitMiddleware, max_body_size=settings.max_request_body_size
)
app.add_middleware(RequestTimingMiddleware)

if settings.is_production:
    sentry_sdk.init(dsn=settings.sentry_dsn)
    try:
        app.add_middleware(SentryAsgiMiddleware)
    except Exception:
        logger.error("Unable to initialize Sentry middleware")

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["Retry-After", "X-Request-ID"],
)


@app.exception_handler(JobContractError)
async def job_contract_error_handler(request: Request, exc: JobContractError):
    log_event("job_contract_error", status=exc.status, error_code=exc.code)
    return JSONResponse(
        status_code=exc.status,
        content={"detail": {"code": exc.code, "msg": exc.message}},
        headers=(
            {"Retry-After": "5"}
            if exc.code in {"CAPACITY_EXHAUSTED", "COORDINATION_UNAVAILABLE"}
            else None
        ),
    )


def _json_safe(value):
    """`value` with NaN and infinities as strings. Python's JSON parser takes
    them in a request body, but a response can't hold them."""
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    return value


@app.exception_handler(RequestValidationError)
async def request_validation_error_handler(
    request: Request, exc: RequestValidationError
):
    """FastAPI's 422, whose errors echo the input, made safe to serialize."""
    return JSONResponse(
        status_code=HTTP_422_UNPROCESSABLE_CONTENT,
        content={"detail": _json_safe(jsonable_encoder(exc.errors()))},
    )


@app.exception_handler(TimeseriesValidationError)
async def timeseries_error_handler(request: Request, exc: TimeseriesValidationError):
    return JSONResponse(
        status_code=HTTP_422_UNPROCESSABLE_CONTENT,
        content={"detail": exc.to_request_validation_error().errors()},
    )


app.include_router(api.router)
