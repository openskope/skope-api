"""Shared request, plot, and CSV export for the Chaco notebook examples."""

import csv
import io
import json
import os
import time
from dataclasses import dataclass
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from uuid import uuid4

API_URL = os.environ.get("SKOPE_API_URL", "https://api.openskope.org").rstrip("/")
DATASET_ID = "paleocar_v3"
VARIABLE_ID = "ppt_annual"
OPTIONS = {
    "zonal_statistic": "mean",
    "transform": {"type": "NoTransform"},
    "requested_series_options": [{"name": "raw", "smoother": {"type": "NoSmoother"}}],
}


@dataclass(frozen=True)
class Extraction:
    api_url: str
    unit: str
    payload: dict
    accepted: dict

    @property
    def job_id(self):
        return self.accepted["job_id"]


def _request(api_url, path, payload=None, headers=None):
    data = json.dumps(payload).encode() if payload is not None else None
    headers = {"Content-Type": "application/json", **(headers or {})}
    try:
        with urlopen(Request(api_url + path, data, headers), timeout=30) as response:
            return json.load(response)
    except HTTPError as error:
        body = error.read().decode()
        raise RuntimeError(f"{path} returned HTTP {error.code}: {body}") from error


def submit_chaco(api_url=API_URL):
    datasets = _request(api_url, "/metadata")["datasets"]
    dataset = next((item for item in datasets if item["id"] == DATASET_ID), None)
    if dataset is None:
        raise RuntimeError("This API does not serve PaleoCAR V3.")
    variable = next(
        (item for item in dataset["variables"] if item["id"] == VARIABLE_ID), None
    )
    if variable is None:
        raise RuntimeError("This API does not serve PaleoCAR V3 annual precipitation.")

    payload = {
        **OPTIONS,
        "dataset_id": DATASET_ID,
        "variable_id": VARIABLE_ID,
        "selected_area": {"type": "Point", "coordinates": [-107.971802, 36.048799]},
        "time_range": {"gte": "1900", "lte": "1902"},
    }
    headers = {
        "Idempotency-Key": uuid4().hex,
        "X-Skope-Release-Id": dataset["release_id"],
        "X-Skope-Declaration-Digest": dataset["declaration_digest"],
    }
    accepted = _request(api_url, "/timeseries/extract", payload, headers)
    return Extraction(api_url, variable["unit"], payload, accepted)


def wait_for_result(extraction):
    path = f"/timeseries/status/{extraction.job_id}"
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        job = _request(extraction.api_url, path)
        status = job["status"]
        if status == "SUCCESS":
            return job["result"]
        if status in {"FAILED", "TIMED_OUT"}:
            raise RuntimeError(f"Extraction {status}: {job.get('error', '')}")
        time.sleep(1)
    raise TimeoutError(f"Still waiting. Poll {extraction.api_url + path} again.")


def analyze_range(extraction, start="1901", end="1902"):
    payload = {
        **OPTIONS,
        "extraction_id": extraction.job_id,
        "time_range": {"gte": start, "lte": end},
    }
    return payload, _request(extraction.api_url, "/timeseries/analyze", payload)


def plot_precipitation(extraction_result, analysis_result, unit):
    from matplotlib import pyplot as plt

    extracted = extraction_result["series"][0]
    analyzed = analysis_result["series"][0]
    years = [int(year) for year in extracted["timesteps"]]

    figure, axis = plt.subplots(figsize=(7, 3.5), layout="constrained")
    axis.plot(years, extracted["values"], "o-", label="Extracted series")
    axis.plot(
        [int(year) for year in analyzed["timesteps"]],
        analyzed["values"],
        marker="o",
        linestyle="none",
        markerfacecolor="none",
        markersize=11,
        label="Analyzed range",
    )
    axis.set(title="Precipitation near Chaco", xlabel="Year")
    axis.set_ylabel(f"Annual precipitation ({unit})")
    axis.set_xticks(years)
    axis.legend()
    return figure


def export_csv(extraction, extraction_result, analysis_payload, analysis_result):
    """Return CSV bytes with a row per timestep in each result."""
    provenance = {
        "unit": extraction.unit,
        "api_url": extraction.api_url,
        "dataset_id": extraction.payload["dataset_id"],
        "variable_id": extraction.payload["variable_id"],
        "release_id": extraction.accepted["release_id"],
        "declaration_digest": extraction.accepted["declaration_digest"],
        "extraction_request": json.dumps(extraction.payload),
    }
    buffer = io.StringIO(newline="")
    fields = ["series", "timestep", "value", *provenance, "analysis_request"]
    writer = csv.DictWriter(buffer, fieldnames=fields)
    writer.writeheader()
    for label, result, request in (
        ("extraction", extraction_result, ""),
        ("analysis", analysis_result, json.dumps(analysis_payload)),
    ):
        series = result["series"][0]
        for timestep, value in zip(series["timesteps"], series["values"], strict=True):
            writer.writerow(
                {
                    "series": label,
                    "timestep": timestep,
                    "value": value,
                    **provenance,
                    "analysis_request": request,
                }
            )
    return buffer.getvalue().encode("utf-8")
