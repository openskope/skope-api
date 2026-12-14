"""
Pipeline integration tests.

These tests exercise the full HTTP request → background task → job store
flow against small synthetic releases composed at startup (see conftest.py).
Background tasks run synchronously inside Starlette's TestClient, so each
client.post() returns only after the task has written its final status.
"""

import json
import math
import time
import uuid
from dataclasses import replace

import httpx
import pytest
from pyproj import Geod
from shapely import segmentize
from shapely.geometry import LinearRing, box as shapely_box
from fastapi.responses import Response
from fastapi.testclient import TestClient

from app.tests.pipeline.conftest import SINGLE_CELL_POLYGON
from app.schemas.jobs import ExtractionJobRecord

EXTRACT_URL = "/timeseries/extract"
ANALYZE_URL = "/timeseries/analyze"
STATUS_URL = "/timeseries/status"
ONE_MIB = 1_048_576


# ---------------------------------------------------------------------------
# Public surface


def test_settings_endpoint_is_not_exposed(pipeline_client):
    response = pipeline_client.get("/settings")

    assert response.status_code == 404


# ---------------------------------------------------------------------------
# Helpers


def _capture_tile(monkeypatch):
    captured = {}

    async def fake_stream_tile(**kwargs):
        captured.update(kwargs)
        return Response(content=b"tile", media_type="image/png")

    monkeypatch.setattr("app.routers.api.stream_tile", fake_stream_tile)
    return captured


def _extract_payload(dataset_id: str, gte: str, lte: str, **overrides) -> dict:
    payload = {
        "dataset_id": dataset_id,
        "variable_id": "ppt",
        "selected_area": SINGLE_CELL_POLYGON,
        "zonal_statistic": "mean",
        "transform": {"type": "NoTransform"},
        "requested_series_options": [
            {"name": "raw", "smoother": {"type": "NoSmoother"}}
        ],
        "time_range": {"gte": gte, "lte": lte},
    }
    payload.update(overrides)
    return payload


def _analyze_payload(extraction_id: str, **overrides) -> dict:
    payload = {
        "extraction_id": extraction_id,
        "transform": {"type": "NoTransform"},
        "requested_series_options": [
            {"name": "raw", "smoother": {"type": "NoSmoother"}}
        ],
    }
    payload.update(overrides)
    return payload


def _do_extract(client, dataset_id: str, gte: str, lte: str, **overrides) -> str:
    """POST /extract and return the job_id. Asserts 202."""
    resp = client.post(
        EXTRACT_URL,
        json=_extract_payload(dataset_id, gte, lte, **overrides),
        headers={"Idempotency-Key": uuid.uuid4().hex},
    )
    assert resp.status_code == 202, resp.text
    job_id = resp.json()["job_id"]
    assert job_id
    return job_id


def _get_status(client, job_id: str) -> dict:
    resp = client.get(f"{STATUS_URL}/{job_id}")
    assert resp.status_code == 200, resp.text
    return resp.json()


@pytest.mark.parametrize("query", ["", "?colormap=magma&rescale=0,1"])
def test_tile_uses_the_display_palette_and_range(pipeline_client, monkeypatch, query):
    captured = _capture_tile(monkeypatch)

    response = pipeline_client.get(f"/tiles/test_annual/ppt/0001/0/0/0{query}")

    assert response.status_code == 200
    assert captured["colormap"] == pipeline_client.app.state.colormaps["skope-precip"]
    assert captured["rescale"] == "0,4.5"


@pytest.mark.parametrize("change", ["release", "palette"])
def test_tile_template_rollover(monkeypatch, tmp_path, job_store, change):
    import rasterio
    from app.palette_identity import colormap_name
    from app.tests.pipeline.conftest import _cube, _serve_releases, PALETTES
    from app.tests.release_builder import build_release

    captured = _capture_tile(monkeypatch)
    root = tmp_path / "releases"
    release = build_release(root, "test_annual", {"ppt": _cube(2)})
    palettes = PALETTES
    previous_url = None
    for generation in range(2):
        if generation and change == "release":
            release = build_release(
                root, "test_annual", {"ppt": _cube(2) + 10}, date="2026.01.02"
            )
        if generation and change == "palette":
            palettes = PALETTES.replace("#358C87", "#FF00FF")
        with _serve_releases(
            monkeypatch, tmp_path, job_store, root, [release], palettes=palettes
        ) as client:
            variable = client.get("/metadata").json()["datasets"][0]["variables"][0]
            url = variable["tile_url_template"].format(timestep="0001", z=0, x=0, y=0)
            if previous_url:
                assert url != previous_url
                captured.clear()
                assert client.get(previous_url).status_code == 410
                assert not captured
            assert client.get(url).status_code == 200
            with rasterio.open(captured["cog_path"]) as raster:
                assert raster.read(captured["band"])[0, 0] == (
                    11 if generation and change == "release" else 1
                )
            legend = variable["display"]
            assert legend["colors"][-1] == (
                "#FF00FF" if generation and change == "palette" else "#358C87"
            )
            assert captured["colormap"] == colormap_name("ramp", legend["colors"])
            assert list(map(float, captured["rescale"].split(","))) == legend["range"]
            previous_url = url


# ---------------------------------------------------------------------------
# Extract pipeline — happy path


def test_extract_annual_full_range_succeeds(pipeline_client):
    job_id = _do_extract(pipeline_client, "test_annual", "0001", "0005")
    job = _get_status(pipeline_client, job_id)

    assert job["status"] == "SUCCESS"
    assert "base_series" not in job
    assert len(job["result"]["series"][0]["values"]) == 5


@pytest.mark.parametrize("offset, status", [(-1, 202), (0, 202), (1, 413)])
def test_extract_limits_request_body_bytes(pipeline_client, offset, status):
    payload = json.dumps(_extract_payload("test_annual", "0001", "0001")).encode()
    response = pipeline_client.post(
        EXTRACT_URL,
        content=payload.ljust(ONE_MIB + offset),
        headers={
            "Content-Type": "application/json",
            "Idempotency-Key": uuid.uuid4().hex,
        },
    )

    assert response.status_code == status
    if status == 413:
        assert response.headers["content-type"].startswith("text/plain")


async def test_extract_rejects_oversized_content_length_before_reading(pipeline_client):
    async def body():
        pytest.fail("The declared size should be rejected before reading the body")
        yield b""

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=pipeline_client.app), base_url="http://test"
    ) as client:
        response = await client.post(
            EXTRACT_URL,
            content=body(),
            headers={
                "Content-Length": str(ONE_MIB + 1),
                "Content-Type": "application/json",
                "Idempotency-Key": uuid.uuid4().hex,
            },
        )

    assert response.status_code == 413


@pytest.mark.parametrize("offset, status", [(-1, 202), (1, 413)])
async def test_extract_limits_chunked_requests(pipeline_client, offset, status):
    payload = json.dumps(_extract_payload("test_annual", "0001", "0001")).encode()

    async def chunks():
        first = ONE_MIB // 2
        yield payload.ljust(first)
        yield b" " * (ONE_MIB + offset - first)
        if status == 413:
            pytest.fail("The body should be rejected as soon as it exceeds the limit")

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=pipeline_client.app), base_url="http://test"
    ) as client:
        request = client.build_request(
            "POST",
            EXTRACT_URL,
            content=chunks(),
            headers={
                "Content-Type": "application/json",
                "Idempotency-Key": uuid.uuid4().hex,
            },
        )
        assert "content-length" not in request.headers
        assert request.headers["transfer-encoding"] == "chunked"
        response = await client.send(request)

    assert response.status_code == status


def test_extract_accepts_a_polygon_at_the_coordinate_limit(pipeline_client):
    # A closed 10,000-coordinate ring fits in the default request body budget.
    ring = [
        (
            -121.5 + 0.1 * math.cos(i * math.tau / 9999),
            43.5 + 0.1 * math.sin(i * math.tau / 9999),
        )
        for i in range(9999)
    ]
    ring.append(ring[0])
    job_id = _do_extract(
        pipeline_client,
        "test_annual",
        "0001",
        "0001",
        selected_area={"type": "Polygon", "coordinates": [ring]},
    )

    job = _get_status(pipeline_client, job_id)
    assert job["status"] == "SUCCESS", job
    assert job["result"]["n_cells"] == 1


def test_status_keeps_null_statistics_and_lists_only_set_fields(pipeline_client):
    # 0001 has no predecessors, so it has no moving z-score and no statistics.
    job_id = _do_extract(
        pipeline_client,
        "test_annual",
        "0001",
        "0001",
        transform={"type": "ZScoreMovingInterval", "width": 2},
    )
    job = _get_status(pipeline_client, job_id)

    assert set(job) == {"status", "result", "lifecycle"}
    assert job["result"]["summary_stats"][0]["stdev"] is None


def test_extract_monthly_full_range_succeeds(pipeline_client):
    job_id = _do_extract(pipeline_client, "test_monthly", "0001-01", "0005-12")
    job = _get_status(pipeline_client, job_id)

    assert job["status"] == "SUCCESS"
    assert "base_series" not in job
    assert len(job["result"]["series"][0]["values"]) == 60


def test_extract_partial_range_returns_correct_slice(pipeline_client):
    # Request years 2–4 out of 5: expect 3 timesteps
    job_id = _do_extract(pipeline_client, "test_annual", "0002", "0004")
    job = _get_status(pipeline_client, job_id)

    assert job["status"] == "SUCCESS"
    assert "base_series" not in job
    series = job["result"]["series"][0]
    assert series["time_range"] == {"gte": "0002", "lte": "0004"}
    assert len(series["values"]) == 3


def test_extract_null_range_uses_dataset_period(pipeline_client):
    job_id = _do_extract(
        pipeline_client, "test_annual", "0001", "0005", time_range=None
    )
    job = _get_status(pipeline_client, job_id)

    assert job["status"] == "SUCCESS"
    assert job["result"]["series"][0]["time_range"] == {
        "gte": "0001",
        "lte": "0005",
    }


def test_extract_rejected_when_worker_is_at_capacity(pipeline_client, job_store):
    pipeline_client.portal.call(
        job_store.atomic_extraction,
        "occupied",
        lambda state: state["active"].update(occupied=time.time() + 60),
    )

    response = pipeline_client.post(
        EXTRACT_URL,
        json=_extract_payload("test_annual", "0001", "0005"),
        headers={"Idempotency-Key": uuid.uuid4().hex},
    )

    assert response.status_code == 503
    assert response.headers["retry-after"] == "5"


def test_extract_processing_deadline_is_enforced(pipeline_client):
    job_id = _do_extract(
        pipeline_client,
        "test_annual",
        "0001",
        "0005",
        max_processing_time=0,
    )

    job = _get_status(pipeline_client, job_id)
    assert job["status"] == "TIMED_OUT"
    assert job["error"] == "Processing exceeded 0 ms."


def test_extract_stops_reading_at_its_deadline(pipeline_client, monkeypatch, job_store):
    # One band per read, each taking longer than the deadline. The release's
    # 5 bands sit in 3 files read in parallel, so a stopped job reads at most
    # one band per file; a job that runs on reads all 5.
    reads = []

    def slow_chunks(band_indices, chunk_size):
        for band in band_indices:
            yield [band]
            # Resumed once the band has been read.
            time.sleep(0.3)
            reads.append(band)

    monkeypatch.setattr("app.core.zonal_stats.generate_band_chunks", slow_chunks)

    job_id = _do_extract(
        pipeline_client,
        "test_annual",
        "0001",
        "0005",
        max_processing_time=100,
    )

    assert _get_status(pipeline_client, job_id)["status"] == "TIMED_OUT"
    assert len(reads) <= 3
    assert (
        pipeline_client.portal.call(
            job_store.atomic_extraction, "inspect", lambda state: state["active"]
        )
        == {}
    )


# ---------------------------------------------------------------------------
# Extract pipeline — error cases


def test_extract_unknown_dataset_returns_404(pipeline_client):
    resp = pipeline_client.post(
        EXTRACT_URL,
        json=_extract_payload("nonexistent-ds", "0001", "0005"),
        headers={"Idempotency-Key": uuid.uuid4().hex},
    )
    assert resp.status_code == 404


def test_extract_unknown_variable_returns_404(pipeline_client):
    payload = _extract_payload("test_annual", "0001", "0005")
    payload["variable_id"] = "no-such-var"
    resp = pipeline_client.post(
        EXTRACT_URL, json=payload, headers={"Idempotency-Key": uuid.uuid4().hex}
    )
    assert resp.status_code == 404


def _box(x0, y0, x1, y1):
    return {
        "type": "Polygon",
        "coordinates": [[[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]],
    }


@pytest.mark.parametrize(
    "area, message",
    [
        (_box(-100.0, 10.0, -99.0, 11.0), "outside this dataset's region"),
        (_box(-118.0, 39.0, -117.0, 40.0), "outside this dataset's region"),
        (
            {
                "type": "Polygon",
                "coordinates": [
                    [[-122.5, 44.5], [-121.5, 43.5], [-121.5, 44.5], [-122.5, 43.5]]
                    + [[-122.5, 44.5]]
                ],
            },
            "not a valid polygon",
        ),
    ],
    ids=["outside", "touches-corner", "crosses-itself"],
)
def test_extract_refuses_an_area_it_cannot_read(pipeline_client, area, message):
    resp = pipeline_client.post(
        EXTRACT_URL,
        json=_extract_payload("test_annual", "0001", "0005", selected_area=area),
        headers={"Idempotency-Key": uuid.uuid4().hex},
    )

    assert resp.status_code == 422
    assert message in resp.json()["detail"][0]["msg"]


@pytest.mark.parametrize(
    "wrapped", [False, True], ids=["polygon", "feature-collection"]
)
def test_extract_rejects_full_width_ring_before_reservation(
    dateline_pipeline_client, wrapped
):
    area = _box(-180, 0, 180, 1)
    if wrapped:
        area = {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "properties": {},
                    "geometry": {
                        "type": "MultiPolygon",
                        "coordinates": [area["coordinates"]],
                    },
                }
            ],
        }
    client = dateline_pipeline_client
    headers = {"Idempotency-Key": uuid.uuid4().hex}
    payload = _extract_payload("test_annual", "0001", "0001", selected_area=area)
    response = client.post(EXTRACT_URL, json=payload, headers=headers)

    assert response.status_code == 422
    error = response.json()["detail"][0]
    assert error["loc"] == ["body", "selected_area"]
    assert "360 degrees of longitude" in error["msg"]
    # The rejected submission did not bind the key or claim a slot.
    payload["selected_area"] = _box(-180, 0, -179, 1)
    assert client.post(EXTRACT_URL, json=payload, headers=headers).status_code == 202


def test_extract_accepts_narrow_parts_split_at_dateline(dateline_pipeline_client):
    area = {
        "type": "MultiPolygon",
        "coordinates": [
            _box(-180, 0, -179, 1)["coordinates"],
            _box(179, 0, 180, 1)["coordinates"],
        ],
    }
    client = dateline_pipeline_client
    job_id = _do_extract(client, "test_annual", "0001", "0001", selected_area=area)
    job = _get_status(client, job_id)
    assert job["status"] == "SUCCESS", job
    result = job["result"]
    assert result["n_cells"] == 2
    assert result["series"][0]["values"] == [179.5]
    one_cell = _straight_edged_ring_area(
        Geod(ellps="WGS84"), shapely_box(179, 0, 180, 1).exterior.coords
    )
    assert result["area"] == pytest.approx(2 * abs(one_cell), rel=1e-9)


def test_extract_enforces_clipped_window_limit_before_reservation(window_limit_client):
    client = window_limit_client
    headers = {"Idempotency-Key": uuid.uuid4().hex}
    # A full extra column exceeds the cap; clipping the west edge alone does not.
    payload = _extract_payload(
        "test_annual", "0001", "0001", selected_area=_box(-1, -500 / 64, 501 / 64, 0)
    )
    rejected = client.post(EXTRACT_URL, json=payload, headers=headers)
    assert rejected.status_code == 422
    assert "250500 cells, maximum allowed: 250000" in rejected.json()["detail"]

    payload["selected_area"] = _box(-1, -500 / 64, 500 / 64, 0)
    accepted = client.post(EXTRACT_URL, json=payload, headers=headers)
    assert accepted.status_code == 202
    result = _get_status(client, accepted.json()["job_id"])
    assert result["status"] == "SUCCESS", result
    assert result["result"]["n_cells"] == 250_000


def test_extract_accepts_a_point_at_the_grid_corner(pipeline_client):
    point = {"type": "Point", "coordinates": [-118.0, 40.0]}

    job_id = _do_extract(
        pipeline_client, "test_annual", "0001", "0005", selected_area=point
    )
    job = _get_status(pipeline_client, job_id)

    assert job["status"] == "SUCCESS", job
    assert job["result"]["n_cells"] == 1
    assert job["result"]["area"] == 0
    assert job["result"]["series"][0]["values"] == [1.0, 2.0, 3.0, 4.0, 5.0]


@pytest.mark.parametrize("token", ["NaN", "Infinity", "-Infinity"])
def test_a_non_finite_coordinate_is_a_422(pipeline_client, token):
    # Python's JSON parser takes these tokens; the 422 that echoes them back
    # must still serialize.
    body = json.dumps(_extract_payload("test_annual", "0001", "0005")).replace(
        "-121.0, 43.0]", f"{token}, 43.0]", 1
    )

    resp = pipeline_client.post(
        EXTRACT_URL,
        content=body,
        headers={
            "Idempotency-Key": uuid.uuid4().hex,
            "Content-Type": "application/json",
        },
    )

    assert resp.status_code == 422, resp.text
    assert "finite" in resp.json()["detail"][0]["msg"]


def test_extract_reads_the_part_of_an_area_on_the_dataset(pipeline_client, monkeypatch):
    from unittest.mock import Mock
    from app.core import zonal_stats
    from app.routers import api

    validate = Mock(wraps=api.validate_window_size)
    coverage = Mock(wraps=zonal_stats.calculate_spatial_coverage)
    monkeypatch.setattr(api, "validate_window_size", validate)
    monkeypatch.setattr(zonal_stats, "calculate_spatial_coverage", coverage)
    # The grid ends at -118: the area's cells on it are columns 3 and 4 of row 3.
    area = _box(-119.6, 41.0, -110.0, 42.0)

    job_id = _do_extract(
        pipeline_client, "test_annual", "0001", "0005", selected_area=area
    )
    job = _get_status(pipeline_client, job_id)

    assert job["status"] == "SUCCESS", job
    result = job["result"]
    assert validate.call_args.args[0] is coverage.call_args.args[0]
    assert result["n_cells"] == 2
    assert result["series"][0]["values"] == [1.0, 2.0, 3.0, 4.0, 5.0]
    # Edges straight in longitude and latitude: short enough geodesics follow them.
    overlap, _ = Geod(ellps="WGS84").geometry_area_perimeter(
        segmentize(shapely_box(-119.6, 41.0, -118.0, 42.0), 1e-4)
    )
    assert result["area"] == pytest.approx(abs(overlap), rel=1e-9)


def _straight_edged_ring_area(geod, ring):
    """A ring's area with edges straight in longitude and latitude: the
    geodesic area once the edges are short enough to follow them."""
    area, _ = geod.polygon_area_perimeter(
        *zip(*segmentize(LinearRing(ring), 1e-4).coords)
    )
    return area


def test_extract_original_chaco_feature_collection(
    chaco_pipeline_client, chaco_geometry
):
    job_id = _do_extract(
        chaco_pipeline_client,
        "test_chaco",
        "0001",
        "0001",
        selected_area=chaco_geometry,
    )
    job = _get_status(chaco_pipeline_client, job_id)

    assert job["status"] == "SUCCESS", job
    result = job["result"]
    # A ray-crossing check of the source rings at each cell center gives
    # 3,395 cells whose row-major indices sum to 24,505,009.
    assert result["n_cells"] == 3_395
    assert result["series"][0]["values"] == pytest.approx(
        [24_505_009 / 3_395], rel=1e-12
    )

    geod = Geod(ellps="WGS84")
    expected_area = 0.0
    for feature in chaco_geometry["features"]:
        for shell, *holes in feature["geometry"]["coordinates"]:
            shell_area = _straight_edged_ring_area(geod, shell)
            hole_areas = [_straight_edged_ring_area(geod, ring) for ring in holes]
            expected_area += abs(shell_area) - sum(map(abs, hole_areas))
    # Allow floating-point accumulation differences between the ring sums.
    assert result["area"] == pytest.approx(expected_area, rel=1e-9)


# ---------------------------------------------------------------------------
# Analyze pipeline — extract first, then analyze


def test_analyze_on_extract_result_returns_correct_response(pipeline_client):
    job_id = _do_extract(pipeline_client, "test_annual", "0001", "0005")
    assert _get_status(pipeline_client, job_id)["status"] == "SUCCESS"

    resp = pipeline_client.post(ANALYZE_URL, json=_analyze_payload(job_id))

    assert resp.status_code == 200
    body = resp.json()
    assert body["dataset_id"] == "test_annual"
    assert body["variable_id"] == "ppt"
    assert len(body["series"][0]["values"]) == 5


def test_analyze_with_time_range_slices_series(pipeline_client):
    job_id = _do_extract(pipeline_client, "test_annual", "0001", "0005")
    assert _get_status(pipeline_client, job_id)["status"] == "SUCCESS"

    resp = pipeline_client.post(
        ANALYZE_URL,
        json=_analyze_payload(job_id, time_range={"gte": "0002", "lte": "0004"}),
    )

    assert resp.status_code == 200
    assert len(resp.json()["series"][0]["values"]) == 3


def test_analyze_with_zscore_transform_returns_valid_response(pipeline_client):
    job_id = _do_extract(pipeline_client, "test_annual", "0001", "0005")
    assert _get_status(pipeline_client, job_id)["status"] == "SUCCESS"

    resp = pipeline_client.post(
        ANALYZE_URL,
        json=_analyze_payload(
            job_id,
            transform={"type": "ZScoreFixedInterval"},
            zonal_statistic="mean",
        ),
    )

    assert resp.status_code == 200
    values = resp.json()["series"][0]["values"]
    assert len(values) == 5
    # All-constant rasters produce std=0, which returns zeros rather than NaN
    assert all(v is not None for v in values)


def test_extract_stores_the_whole_axis_for_any_range(pipeline_client):
    job_id = _do_extract(pipeline_client, "test_annual", "0002", "0004")
    assert _get_status(pipeline_client, job_id)["status"] == "SUCCESS"

    resp = pipeline_client.post(ANALYZE_URL, json=_analyze_payload(job_id))

    assert resp.status_code == 200
    assert resp.json()["series"][0]["values"] == [1.0, 2.0, 3.0, 4.0, 5.0]


def test_extract_smooths_with_the_years_before_its_range(pipeline_client):
    job_id = _do_extract(
        pipeline_client,
        "test_annual",
        "0003",
        "0005",
        requested_series_options=[
            {
                "name": "smoothed",
                "smoother": {
                    "type": "MovingAverageSmoother",
                    "method": "trailing",
                    "width": 3,
                },
            }
        ],
    )

    series = _get_status(pipeline_client, job_id)["result"]["series"][0]
    assert series["values"] == [2.0, 3.0, 4.0]
    assert series["timesteps"] == ["0003", "0004", "0005"]


def test_extract_reference_interval_can_lie_outside_its_range(pipeline_client):
    job_id = _do_extract(
        pipeline_client,
        "test_annual",
        "0004",
        "0005",
        transform={
            "type": "ZScoreFixedInterval",
            "time_range": {"gte": "0001", "lte": "0002"},
        },
    )

    job = _get_status(pipeline_client, job_id)
    assert job["status"] == "SUCCESS", job
    # Reference mean 1.5, population stdev 0.5.
    assert job["result"]["series"][0]["values"] == [5.0, 7.0]


@pytest.mark.parametrize(
    "options, expected",
    [
        ({"method": "trailing", "width": 2}, [1.5, 2.5, None, None]),
        ({"method": "centered", "width": 3}, [2.0, None, None, None]),
    ],
)
def test_analyze_matches_fresh_smoothing_with_nodata(
    nodata_pipeline_client, options, expected
):
    client = nodata_pipeline_client
    analysis = {
        "requested_series_options": [
            {
                "name": "smoothed",
                "smoother": {"type": "MovingAverageSmoother", **options},
            }
        ]
    }
    fresh = _do_extract(client, "test_annual", "0002", "0005", **analysis)
    initial = _do_extract(client, "test_annual", "0001", "0001")
    response = client.post(
        ANALYZE_URL,
        json=_analyze_payload(
            initial, time_range={"gte": "0002", "lte": "0005"}, **analysis
        ),
    )

    assert response.status_code == 200
    assert response.json() == _get_status(client, fresh)["result"]
    assert response.json()["series"][0]["values"] == expected


def test_analyze_matches_fresh_external_reference_with_nodata(nodata_pipeline_client):
    client = nodata_pipeline_client
    transform = {
        "type": "ZScoreFixedInterval",
        "time_range": {"gte": "0001", "lte": "0002"},
    }
    fresh = _do_extract(client, "test_annual", "0003", "0005", transform=transform)
    initial = _do_extract(client, "test_annual", "0006", "0006")
    response = client.post(
        ANALYZE_URL,
        json=_analyze_payload(
            initial, time_range={"gte": "0003", "lte": "0005"}, transform=transform
        ),
    )

    assert response.status_code == 200
    assert response.json() == _get_status(client, fresh)["result"]
    assert response.json()["series"][0]["values"] == [3.0, None, 7.0]


# ---------------------------------------------------------------------------
# Analyze pipeline — error cases


@pytest.mark.parametrize(
    "timesteps",
    [
        ["0002", "0003", "0004", "0005"],
        ["0001", "0002", "0004", "0005"],
        ["0001", "0002", "0003", "0004", "0006"],
    ],
    ids=["missing-start", "missing-interior", "off-axis-substitution"],
)
async def test_analyze_requires_the_exact_release_axis(
    pipeline_client, job_store, timesteps
):
    job_id = _do_extract(pipeline_client, "test_annual", "0001", "0005")
    stored = await job_store.get_job_status(job_id)
    values = [float(step) for step in timesteps]
    stored["base_series"] = {"timesteps": timesteps, "mean": values, "median": values}
    await job_store.update_job(job_id, stored)

    response = pipeline_client.post(
        ANALYZE_URL,
        json=_analyze_payload(
            job_id,
            time_range={"gte": "0002", "lte": "0002"},
            requested_series_options=[
                {
                    "name": "smoothed",
                    "smoother": {
                        "type": "MovingAverageSmoother",
                        "method": "trailing",
                        "width": 2,
                    },
                }
            ],
        ),
    )

    assert response.status_code == 410
    assert response.json()["detail"]["code"] == "EXTRACTION_INCOMPATIBLE"


async def test_job_lifecycle_keeps_private_release_provenance(
    pipeline_client, job_store, monkeypatch
):
    written = []
    atomic = job_store.atomic_extraction

    async def capture(job_id, change, **kwargs):
        def observed(state):
            result = change(state)
            meta = state["meta"]
            if meta and (not written or written[-1].status != meta["status"]):
                written.append(
                    ExtractionJobRecord.model_validate(
                        {
                            "schema_version": "1.0.0",
                            "provenance": meta["provenance"],
                            "status": meta["status"],
                            **(state["data"] or {}),
                        }
                    )
                )
            return result

        return await atomic(job_id, observed, **kwargs)

    monkeypatch.setattr(job_store, "atomic_extraction", capture)
    job_id = _do_extract(pipeline_client, "test_annual", "0001", "0005")
    assert [record.status for record in written] == ["PENDING", "PROCESSING", "SUCCESS"]
    release = pipeline_client.app.state.registry.get("test_annual")
    for record in written:
        assert record.schema_version == "1.0.0"
        assert record.provenance.release_id == release.overview.release_id
        assert (
            record.provenance.declaration_digest == release.overview.declaration_digest
        )
        assert record.provenance.precision == "year"
    assert set(_get_status(pipeline_client, job_id)) == {
        "status",
        "result",
        "lifecycle",
    }


@pytest.mark.parametrize(
    "field,value",
    [("release_id", "test_annual-r-2026.02.02"), ("declaration_digest", "e" * 64)],
)
def test_analyze_rejects_a_previous_source_release(
    pipeline_client, monkeypatch, field, value
):
    job_id = _do_extract(pipeline_client, "test_annual", "0001", "0005")
    releases = pipeline_client.app.state.registry.releases
    release = releases["test_annual"]
    monkeypatch.setitem(
        releases,
        "test_annual",
        replace(release, overview=release.overview.model_copy(update={field: value})),
    )

    response = pipeline_client.post(ANALYZE_URL, json=_analyze_payload(job_id))

    assert response.status_code == 410
    assert "source release has changed" in response.json()["detail"]["msg"]


@pytest.mark.parametrize(
    "field,value",
    [
        ("schema_version", "2.0.0"),
        ("schema_version", None),
        ("provenance", None),
        ("base_series", {"timesteps": [], "mean": [], "median": []}),
        ("base_series", {"timesteps": ["bad"], "mean": [1], "median": [1]}),
        ("base_series", {"timesteps": ["0001"], "mean": [1, 2], "median": [1]}),
    ],
)
async def test_analyze_requires_a_supported_job_record(
    pipeline_client, job_store, field, value
):
    job_id = _do_extract(pipeline_client, "test_annual", "0001", "0005")
    stored = await job_store.get_job_status(job_id)
    if value is None:
        stored.pop(field)
    else:
        stored[field] = value
    await job_store.update_job(job_id, stored)

    response = pipeline_client.post(ANALYZE_URL, json=_analyze_payload(job_id))

    assert response.status_code == 410
    assert "incompatible" in response.json()["detail"]["msg"]


@pytest.mark.parametrize(
    "overrides, message",
    [
        # test_annual has 5 timesteps: 4 can precede the last one.
        ({"transform": {"type": "ZScoreMovingInterval", "width": 5}}, "z-score window"),
        (
            {
                "requested_series_options": [
                    {
                        "name": "raw",
                        "smoother": {
                            "type": "MovingAverageSmoother",
                            "method": "trailing",
                            "width": 6,
                        },
                    }
                ]
            },
            "smoothing window",
        ),
        (
            {
                "transform": {
                    "type": "ZScoreFixedInterval",
                    "time_range": {"gte": "0003-01-01", "lte": "0003"},
                }
            },
            "needs at least 2",
        ),
    ],
)
def test_analyze_explains_a_request_it_cannot_compute(
    pipeline_client, overrides, message
):
    job_id = _do_extract(pipeline_client, "test_annual", "0001", "0005")
    assert _get_status(pipeline_client, job_id)["status"] == "SUCCESS"

    resp = pipeline_client.post(ANALYZE_URL, json=_analyze_payload(job_id, **overrides))

    assert resp.status_code == 422
    assert message in resp.json()["detail"]


def test_extract_refuses_a_window_longer_than_the_dataset(pipeline_client):
    resp = pipeline_client.post(
        EXTRACT_URL,
        json=_extract_payload(
            "test_annual",
            "0001",
            "0005",
            transform={"type": "ZScoreMovingInterval", "width": 5},
        ),
        headers={"Idempotency-Key": uuid.uuid4().hex},
    )

    assert resp.status_code == 422


def test_analyze_nonexistent_job_returns_404(pipeline_client):
    resp = pipeline_client.post(ANALYZE_URL, json=_analyze_payload("does-not-exist"))
    assert resp.status_code == 404


async def test_analyze_pending_job_returns_409(pipeline_client, job_store):
    await job_store.update_job("pending-job", {"status": "PENDING"})

    resp = pipeline_client.post(ANALYZE_URL, json=_analyze_payload("pending-job"))
    assert resp.status_code == 409


async def test_analyze_failed_job_returns_409(pipeline_client, job_store):
    await job_store.update_job(
        "failed-job", {"status": "FAILED", "error": "upstream error"}
    )

    resp = pipeline_client.post(ANALYZE_URL, json=_analyze_payload("failed-job"))
    assert resp.status_code == 409


# ---------------------------------------------------------------------------
# Releases: tiles by canonical key, ranges, startup refusal


@pytest.mark.parametrize(
    "path, cog, band",
    [
        ("test_annual/ppt/0001", "test_annual--0001--0002.tif", 1),
        ("test_annual/ppt/0005", "test_annual--0005--0005.tif", 1),
        ("test_monthly/ppt/0003-02", "test_monthly--0003-01--0003-12.tif", 2),
    ],
)
def test_tile_resolves_the_timestep_to_its_cog_and_band(
    pipeline_client, monkeypatch, path, cog, band
):
    captured = _capture_tile(monkeypatch)

    response = pipeline_client.get(f"/tiles/{path}/0/0/0")

    assert response.status_code == 200
    assert captured["cog_path"].endswith(f"/cogs/ppt/{cog}")
    assert captured["band"] == band


@pytest.mark.parametrize(
    "path, status",
    [
        ("test_annual/ppt/0006", 404),  # after the last timestep
        ("test_monthly/ppt/0003", 422),  # coarser than the dataset: malformed
        ("test_annual/ppt/0001-01-01", 422),  # tiles take the exact key only
        ("test_annual/ppt/year1", 422),
        ("test_annual/nope/0001", 404),
        ("nope/ppt/0001", 404),
    ],
)
def test_tile_rejects_unknown_and_malformed_timesteps(
    pipeline_client, monkeypatch, path, status
):
    _capture_tile(monkeypatch)

    assert pipeline_client.get(f"/tiles/{path}/0/0/0").status_code == status


def test_extract_range_that_selects_nothing_is_rejected(pipeline_client):
    resp = pipeline_client.post(
        EXTRACT_URL,
        json=_extract_payload("test_annual", "0010", "0020"),
        headers={"Idempotency-Key": uuid.uuid4().hex},
    )

    assert resp.status_code == 422
    assert "selects no timesteps" in resp.json()["detail"]


def test_extract_rejects_a_range_in_an_axis_gap(pipeline_client, monkeypatch):
    from app.vendor.timeaxis import Axis

    releases = pipeline_client.app.state.registry.releases
    release = releases["test_annual"]
    axis = Axis.enumerated(["0001", "0005"], "year")
    monkeypatch.setitem(
        releases,
        "test_annual",
        replace(release, layout=replace(release.layout, axis=axis)),
    )
    response = pipeline_client.post(
        EXTRACT_URL,
        json=_extract_payload("test_annual", "0002", "0004"),
        headers={"Idempotency-Key": uuid.uuid4().hex},
    )
    assert response.status_code == 422
    assert "selects no timesteps" in response.json()["detail"]


def test_extract_malformed_range_is_rejected(pipeline_client):
    resp = pipeline_client.post(
        EXTRACT_URL,
        json=_extract_payload("test_annual", "0002-06-01", "0004"),
        headers={"Idempotency-Key": uuid.uuid4().hex},
    )

    assert resp.status_code == 422


@pytest.mark.parametrize("endpoint", ["extract", "analyze"])
@pytest.mark.parametrize("reference", [False, True])
@pytest.mark.parametrize(
    "dataset_id,lower,upper,message",
    [
        ("test_annual", "0000", "0004", "not a valid date"),
        ("test_annual", "0004", "0002-01-01", "after end date"),
        ("test_annual", "0002-01-02", "0004", "year-precision"),
        ("test_monthly", "0002-13", "0004-12", "not a valid date"),
        ("test_monthly", "0002-00-01", "0004-01-01", "not a valid date"),
    ],
)
def test_invalid_ranges_return_422(
    pipeline_client, endpoint, reference, dataset_id, lower, upper, message
):
    invalid_range = {"gte": lower, "lte": upper}
    overrides = (
        {"transform": {"type": "ZScoreFixedInterval", "time_range": invalid_range}}
        if reference
        else {"time_range": invalid_range}
    )
    if endpoint == "extract":
        payload = _extract_payload(dataset_id, "0001-01-01", "0004-01-01", **overrides)
        url = EXTRACT_URL
    else:
        job_id = _do_extract(pipeline_client, dataset_id, "0001-01-01", "0004-01-01")
        payload = _analyze_payload(job_id, **overrides)
        url = ANALYZE_URL

    response = pipeline_client.post(
        url, json=payload, headers={"Idempotency-Key": uuid.uuid4().hex}
    )

    assert response.status_code == 422, response.text
    assert message in response.json()["detail"]


@pytest.mark.parametrize("endpoint", ["extract", "analyze"])
@pytest.mark.parametrize("start,end", [("0002-01-01", "0002"), ("0002", "0002-01-01")])
def test_mixed_precision_output_and_reference_ranges(
    pipeline_client, endpoint, start, end
):
    options = {
        "time_range": {"gte": start, "lte": end},
        "transform": {
            "type": "ZScoreFixedInterval",
            "time_range": {"gte": "0001-01-01", "lte": "0003"},
        },
    }
    if endpoint == "extract":
        job_id = _do_extract(pipeline_client, "test_annual", start, end, **options)
        result = _get_status(pipeline_client, job_id)["result"]
    else:
        job_id = _do_extract(pipeline_client, "test_annual", "0001", "0005")
        response = pipeline_client.post(
            ANALYZE_URL, json=_analyze_payload(job_id, **options)
        )
        assert response.status_code == 200, response.text
        result = response.json()

    assert result["series"][0]["timesteps"] == ["0002"]
    assert result["series"][0]["values"] == [0.0]
    assert result["transform"]["time_range"] == {"gte": "0001", "lte": "0003"}


def test_extract_values_follow_the_axis_across_files(pipeline_client):
    job_id = _do_extract(pipeline_client, "test_monthly", "0001-11", "0002-02")

    series = _get_status(pipeline_client, job_id)["result"]["series"][0]
    # Months 11-14 of the axis span two COGs; each pixel holds its index + 1.
    assert series["values"] == [11.0, 12.0, 13.0, 14.0]
    assert series["timesteps"] == ["0001-11", "0001-12", "0002-01", "0002-02"]
    assert series["time_range"] == {"gte": "0001-11", "lte": "0002-02"}


def test_analyze_range_finer_than_the_dataset_keeps_its_first_timestep(
    pipeline_client,
):
    job_id = _do_extract(pipeline_client, "test_annual", "0001", "0005")

    resp = pipeline_client.post(
        ANALYZE_URL,
        json=_analyze_payload(
            job_id, time_range={"gte": "0002-01-01", "lte": "0004-01-01"}
        ),
    )

    assert resp.status_code == 200
    assert resp.json()["series"][0]["values"] == [2.0, 3.0, 4.0]
    assert resp.json()["series"][0]["timesteps"] == ["0002", "0003", "0004"]


def test_api_refuses_to_start_on_a_wrong_pin(tmp_path, monkeypatch):
    import app.main
    from app.main import app as fastapi_app
    from app.registry.compose import ReleaseRefused
    from app.tests.pipeline.conftest import GRID, _cube
    from app.tests.release_builder import build_release, write_pin

    root = tmp_path / "releases"
    pinned = build_release(root, "test_annual", {"ppt": _cube(5)}, transform=GRID)
    pin = write_pin(
        tmp_path / "releases.yml",
        root,
        [pinned.model_copy(update={"manifest_sha256": "0" * 64})],
    )
    monkeypatch.setattr(app.main.settings, "release_pin_path", str(pin))
    monkeypatch.setattr(app.main.settings, "release_root", str(root))

    with pytest.raises(ReleaseRefused):
        with TestClient(fastapi_app):
            pass


def test_api_refuses_to_start_without_a_display_entry(tmp_path, monkeypatch):
    import app.main
    from app.main import app as fastapi_app
    from app.registry.compose import ReleaseRefused
    from app.tests.pipeline.conftest import DISPLAY, GRID, _cube, write_display
    from app.tests.release_builder import build_release, write_pin

    root = tmp_path / "releases"
    pinned = build_release(root, "test_extra", {"ppt": _cube(2)}, transform=GRID)
    pin = write_pin(tmp_path / "releases.yml", root, [pinned])
    monkeypatch.setattr(app.main.settings, "release_pin_path", str(pin))
    monkeypatch.setattr(app.main.settings, "release_root", str(root))
    write_display(tmp_path, monkeypatch, DISPLAY)

    with pytest.raises(ReleaseRefused) as exc_info:
        with TestClient(fastapi_app):
            pass
    assert [r.requirement for r in exc_info.value.refusals] == ["DISP-001"]


def test_metadata_serves_schema_1_0_0_in_display_order(pipeline_client):
    body = pipeline_client.get("/metadata").json()

    assert body["schema_version"] == "1.1.0"
    assert [d["id"] for d in body["datasets"]] == ["test_annual", "test_monthly"]
    monthly = body["datasets"][1]
    assert monthly["time"]["origin"] == "0001-01"
    assert monthly["time"]["end"] == "0005-12"
    assert monthly["variables"][0]["display"]["range"] == [1, 60]


def test_lost_acceptance_response_recovers_the_same_job_even_at_capacity(
    pipeline_client, job_store, monkeypatch
):
    from app.core.timeseries_tasks import execute_timeseries_job

    calls = []

    async def tracked(**kwargs):
        calls.append(True)
        return await execute_timeseries_job(**kwargs)

    monkeypatch.setattr("app.core.timeseries_tasks.execute_timeseries_job", tracked)
    headers = {"Idempotency-Key": "lost-acceptance"}
    payload = _extract_payload("test_annual", "0001", "0005")
    original = pipeline_client.post(EXTRACT_URL, json=payload, headers=headers)
    assert original.status_code == 202
    pipeline_client.portal.call(
        job_store.atomic_extraction,
        "occupied",
        lambda state: state["active"].update(occupied=time.time() + 60),
    )
    retry = pipeline_client.post(EXTRACT_URL, json=payload, headers=headers)
    assert retry.status_code == 202
    assert retry.json()["job_id"] == original.json()["job_id"]
    assert len(calls) == 1
    assert "owner" not in retry.text and "fingerprint" not in retry.text
    conflict = pipeline_client.post(
        EXTRACT_URL, json={**payload, "zonal_statistic": "median"}, headers=headers
    )
    assert conflict.status_code == 409
    assert conflict.json()["detail"]["code"] == "IDEMPOTENCY_CONFLICT"


def test_recovery_keeps_accepted_release_but_new_submissions_check_source(
    pipeline_client, monkeypatch
):
    release = pipeline_client.app.state.registry.get("test_annual")
    headers = {
        "Idempotency-Key": "release-bound",
        "X-Skope-Release-Id": release.overview.release_id,
        "X-Skope-Declaration-Digest": release.overview.declaration_digest,
    }
    payload = _extract_payload("test_annual", "0001", "0005")
    first = pipeline_client.post(EXTRACT_URL, json=payload, headers=headers)
    assert first.status_code == 202
    monkeypatch.setitem(
        pipeline_client.app.state.registry.releases,
        "test_annual",
        replace(
            release,
            overview=release.overview.model_copy(
                update={"declaration_digest": "a" * 64}
            ),
        ),
    )
    recovered = pipeline_client.post(EXTRACT_URL, json=payload, headers=headers)
    assert recovered.status_code == 202
    assert recovered.json()["job_id"] == first.json()["job_id"]
    fresh = pipeline_client.post(
        EXTRACT_URL,
        json=payload,
        headers={**headers, "Idempotency-Key": "fresh-release"},
    )
    assert fresh.status_code == 409
    assert fresh.json()["detail"]["code"] == "SOURCE_CHANGED"


def test_scheduling_failure_remains_bound_to_its_key_and_releases_admission(
    pipeline_client, monkeypatch
):
    from fastapi import BackgroundTasks

    def broken(*args, **kwargs):
        raise RuntimeError("scheduler unavailable")

    with monkeypatch.context() as patch:
        patch.setattr(BackgroundTasks, "add_task", broken)
        failure = pipeline_client.post(
            EXTRACT_URL,
            json=_extract_payload("test_annual", "0001", "0005"),
            headers={"Idempotency-Key": "schedule-failure"},
        )
        assert failure.status_code == 503
        assert failure.json()["detail"]["code"] == "SCHEDULING_FAILED"
        assert "retry-after" not in failure.headers
    recovered = pipeline_client.post(
        EXTRACT_URL,
        json=_extract_payload("test_annual", "0001", "0005"),
        headers={"Idempotency-Key": "schedule-failure"},
    )
    assert recovered.status_code == 202
    job = _get_status(pipeline_client, recovered.json()["job_id"])
    assert job["status"] == "FAILED" and job["error_code"] == "SCHEDULING_FAILED"
    _do_extract(pipeline_client, "test_annual", "0001", "0005")


def test_retry_after_is_visible_to_browser_clients(pipeline_client, job_store):
    pipeline_client.portal.call(
        job_store.atomic_extraction,
        "occupied",
        lambda state: state["active"].update(occupied=time.time() + 60),
    )
    response = pipeline_client.post(
        EXTRACT_URL,
        json=_extract_payload("test_annual", "0001", "0005"),
        headers={"Origin": "https://example.test", "Idempotency-Key": uuid.uuid4().hex},
    )
    assert response.status_code == 503
    assert response.json()["detail"]["code"] == "CAPACITY_EXHAUSTED"
    assert "Retry-After" in response.headers["access-control-expose-headers"]


def test_openapi_declares_submission_analysis_and_structured_errors(pipeline_client):
    paths = pipeline_client.app.openapi()["paths"]
    extraction = paths[EXTRACT_URL]["post"]["responses"]
    assert paths[EXTRACT_URL]["post"]["responses"]["202"]["content"][
        "application/json"
    ]["schema"]["$ref"].endswith("/ExtractionAcceptedResponse")
    assert paths[ANALYZE_URL]["post"]["responses"]["200"]["content"][
        "application/json"
    ]["schema"]["$ref"].endswith("/TimeseriesResponse")
    assert extraction["409"]["content"]["application/json"]["schema"]["$ref"].endswith(
        "/JobErrorResponse"
    )
    assert extraction["404"]["content"]["application/json"]["schema"]["$ref"].endswith(
        "/HTTPErrorResponse"
    )
    assert extraction["422"]["content"]["application/json"]["schema"]["$ref"].endswith(
        "/RequestValidationResponse"
    )
    assert set(extraction["413"]["content"]) == {"text/plain"}
    assert "Retry-After" in extraction["503"]["headers"]


def test_openapi_describes_tile_images_and_expired_templates(pipeline_client):
    paths = pipeline_client.app.openapi()["paths"]
    versioned = paths["/tiles/{revision}/{timestep}/{z}/{x}/{y}"]["get"]["responses"]
    by_variable = paths["/tiles/{dataset_id}/{variable_id}/{timestep}/{z}/{x}/{y}"][
        "get"
    ]["responses"]

    for responses in (versioned, by_variable):
        assert set(responses["200"]["content"]) == {"image/png", "image/jpeg"}
        assert all(
            response["schema"] == {"type": "string", "format": "binary"}
            for response in responses["200"]["content"].values()
        )
        assert "404" in responses and "502" in responses

    assert versioned["410"]["content"]["application/json"]["schema"]["$ref"].endswith(
        "/HTTPErrorResponse"
    )


def test_extract_requires_an_idempotency_key_before_accepting_work(pipeline_client):
    response = pipeline_client.post(
        EXTRACT_URL, json=_extract_payload("test_annual", "0001", "0005")
    )
    assert response.status_code == 422
    assert any(
        item["loc"] == ["header", "Idempotency-Key"]
        for item in response.json()["detail"]
    )
    operation = pipeline_client.app.openapi()["paths"][EXTRACT_URL]["post"]
    key = next(
        parameter
        for parameter in operation["parameters"]
        if parameter["name"] == "Idempotency-Key"
    )
    assert key["required"] is True


def test_analysis_documents_coordination_unavailability(pipeline_client):
    response = pipeline_client.app.openapi()["paths"][ANALYZE_URL]["post"]["responses"][
        "503"
    ]
    assert response["content"]["application/json"]["schema"]["$ref"].endswith(
        "/JobErrorResponse"
    )
