"""Shared request, plot, and CSV export for the Chaco notebook examples."""

import csv
import io
import json
import os
import time
from dataclasses import dataclass
from statistics import mean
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
        "time_range": {"gte": "1100", "lte": "1200"},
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


def analyze_range(extraction, start="1130", end="1180"):
    payload = {
        **OPTIONS,
        "extraction_id": extraction.job_id,
        "time_range": {"gte": start, "lte": end},
    }
    return payload, _request(extraction.api_url, "/timeseries/analyze", payload)


def plot_precipitation(extraction_result, analysis_result, unit):
    from matplotlib import pyplot as plt
    from matplotlib.ticker import MaxNLocator

    extracted = extraction_result["series"][0]
    analyzed = analysis_result["series"][0]
    years = [int(year) for year in extracted["timesteps"]]
    first, last = (int(analyzed["timesteps"][i]) for i in (0, -1))

    figure, axis = plt.subplots(figsize=(7, 3.5), layout="constrained")
    axis.axvspan(
        first - 0.5,
        last + 0.5,
        color="#b85c23",
        alpha=0.18,
        label=f"Analyzed years ({first}–{last})",
    )
    axis.plot(years, extracted["values"], color="#245383", label="PaleoCAR V3")
    axis.set(
        title="Reconstructed precipitation near Chaco",
        xlabel="Year (CE)",
        ylabel=f"Annual precipitation ({unit})",
        xlim=(years[0], years[-1]),
    )
    axis.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    axis.legend()
    # Let the notebook display the figure explicitly.
    plt.close(figure)
    return figure


def summarize_periods(extraction_result, analysis_result, unit):
    """Compare mean precipitation before, within, and after the analyzed years."""
    extracted = extraction_result["series"][0]
    analyzed = analysis_result["series"][0]
    annual = list(zip(extracted["timesteps"], extracted["values"], strict=True))
    first, last = analyzed["timesteps"][0], analyzed["timesteps"][-1]
    periods = (
        ("Before", [(year, value) for year, value in annual if year < first]),
        ("Analyzed", list(zip(analyzed["timesteps"], analyzed["values"], strict=True))),
        ("After", [(year, value) for year, value in annual if year > last]),
    )
    lines = [
        f"| Period | Years (CE) | Years with data | Mean annual precipitation ({unit}) |",
        "| --- | --- | ---: | ---: |",
    ]
    for label, points in periods:
        if points:
            values = [value for _, value in points if value is not None]
            average = f"{mean(values):.1f}" if values else "Missing"
            lines.append(
                f"| {label} | {points[0][0]}–{points[-1][0]} | {len(values)} | {average} |"
            )
    lines.extend(
        [
            "",
            "The default windows span 30, 51, and 20 years. These means are "
            "descriptive comparisons for one reconstructed grid cell.",
        ]
    )
    return "\n".join(lines)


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
