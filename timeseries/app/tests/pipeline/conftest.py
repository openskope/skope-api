from contextlib import contextmanager

import numpy as np
import pytest

from fastapi.testclient import TestClient

import app.main
from app.main import app as fastapi_app
from app.store.jobs import FileSystemJobStore, get_job_store
from app.tests.release_builder import build_release, write_pin

# Two small releases on a 5x5 grid of 1-degree pixels with its top-left corner
# at (-123, 45). Every pixel of timestep i holds the value i + 1.
GRID = (1.0, 0.0, -123.0, 0.0, -1.0, 45.0)


def _cube(count):
    return np.stack([np.full((5, 5), i + 1, dtype=np.float32) for i in range(count)])


# 1°×1° polygon covering exactly one pixel of the 1°/pixel test rasters.
# Pixel column 1, row 1 in the 5×5 grid (0-indexed from top-left at -123, 45).
SINGLE_CELL_POLYGON = {
    "type": "Polygon",
    "coordinates": [
        [
            [-122.0, 43.0],
            [-121.0, 43.0],
            [-121.0, 44.0],
            [-122.0, 44.0],
            [-122.0, 43.0],
        ]
    ],
}


DISPLAY = """
datasets:
  test_annual:
    order: 10
    variables:
      ppt: {order: 10, palette: skope-precip, range: [0, 4.5]}
  test_monthly:
    order: 20
    default_variable: ppt
    variables:
      ppt: {order: 10, palette: skope-precip, range: [1, 60]}
"""
PALETTES = """
skope-precip:
  kind: ramp
  colors: ["#B5834A", "#358C87"]
"""


def write_display(tmp_path, monkeypatch, preferences=DISPLAY, palettes=PALETTES):
    (tmp_path / "preferences.yml").write_text(preferences)
    (tmp_path / "palettes.yml").write_text(palettes)
    monkeypatch.setattr(
        app.main.settings, "display_preferences_path", str(tmp_path / "preferences.yml")
    )
    monkeypatch.setattr(
        app.main.settings, "display_palettes_path", str(tmp_path / "palettes.yml")
    )


@pytest.fixture
def job_store(tmp_path):
    store_dir = tmp_path / "jobs"
    store_dir.mkdir()
    return FileSystemJobStore(directory=str(store_dir))


@contextmanager
def _serve_releases(
    monkeypatch,
    tmp_path,
    job_store,
    root,
    releases,
    preferences=DISPLAY,
    palettes=PALETTES,
):
    pin = write_pin(tmp_path / "releases.yml", root, releases)
    monkeypatch.setattr(app.main.settings, "release_pin_path", str(pin))
    monkeypatch.setattr(app.main.settings, "release_root", str(root))
    write_display(tmp_path, monkeypatch, preferences, palettes)

    fastapi_app.dependency_overrides[get_job_store] = lambda: job_store

    try:
        with TestClient(fastapi_app, raise_server_exceptions=True) as client:
            yield client
    finally:
        fastapi_app.dependency_overrides.clear()


@pytest.fixture
def pipeline_client(monkeypatch, tmp_path, job_store):
    # Serve two synthetic releases through the real startup composition.
    root = tmp_path / "releases"
    releases = [
        build_release(root, "test_annual", {"ppt": _cube(5)}, transform=GRID),
        build_release(
            root,
            "test_monthly",
            {"ppt": _cube(60)},
            origin="0001-01",
            step="P1M",
            precision="month",
            chunk_size=12,
            transform=GRID,
        ),
    ]
    with _serve_releases(monkeypatch, tmp_path, job_store, root, releases) as client:
        yield client


@pytest.fixture
def dateline_pipeline_client(monkeypatch, tmp_path, job_store):
    root = tmp_path / "releases"
    # One row around the world. The two cells at the seam contain 0 and 359.
    cube = np.arange(360, dtype=np.float32).reshape(1, 1, 360)
    release = build_release(
        root, "test_annual", {"ppt": cube}, transform=(1, 0, -180, 0, -1, 1)
    )
    with _serve_releases(monkeypatch, tmp_path, job_store, root, [release]) as client:
        yield client


@pytest.fixture
def window_limit_client(monkeypatch, tmp_path, job_store):
    root = tmp_path / "releases"
    cube = np.ones((1, 500, 501), dtype=np.uint8)
    release = build_release(
        root, "test_annual", {"ppt": cube}, transform=(1 / 64, 0, 0, 0, -1 / 64, 0)
    )
    with _serve_releases(monkeypatch, tmp_path, job_store, root, [release]) as client:
        yield client


@pytest.fixture
def nodata_pipeline_client(monkeypatch, tmp_path, job_store):
    root = tmp_path / "releases"
    data = _cube(6)
    data[3] = -9999
    release = build_release(
        root, "test_annual", {"ppt": data}, transform=GRID, nodata=-9999
    )
    with _serve_releases(monkeypatch, tmp_path, job_store, root, [release]) as client:
        yield client


@pytest.fixture
def chaco_pipeline_client(monkeypatch, tmp_path, job_store, chaco_grid):
    transform, (rows, cols) = chaco_grid
    # One band whose value is the cell's row-major index.
    data = np.arange(rows * cols, dtype=np.float32).reshape(1, rows, cols)
    root = tmp_path / "releases"
    release = build_release(root, "test_chaco", {"ppt": data}, transform=transform)
    preferences = """
datasets:
  test_chaco:
    order: 10
    variables:
      ppt: {order: 10, palette: skope-precip, range: [0, 55000]}
"""
    with _serve_releases(
        monkeypatch, tmp_path, job_store, root, [release], preferences
    ) as client:
        yield client
