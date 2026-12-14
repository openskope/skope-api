# Extract a time series with the SKOPE API

Run this example to extract annual precipitation near Chaco for 1900–1902, then select 1901–1902 from the stored result. It uses Python 3’s standard library and calls production by default. To use staging, set `SKOPE_API_URL` to `https://staging-api.openskope.org`.

To plot the results and export them with the dataset release details, use the [Jupyter or Marimo notebook](notebooks/README.md).

```bash
python3 - <<'PY'
import json
import os
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from uuid import uuid4

base = os.environ.get("SKOPE_API_URL", "https://api.openskope.org").rstrip("/")


def request(path, payload=None, headers=None):
    data = json.dumps(payload).encode() if payload is not None else None
    headers = {"Content-Type": "application/json", **(headers or {})}
    try:
        with urlopen(Request(base + path, data, headers), timeout=30) as response:
            return json.load(response)
    except HTTPError as error:
        detail = error.read().decode()
        raise SystemExit(f"{path} returned HTTP {error.code}: {detail}") from error


# Find the dataset and variable in metadata.
datasets = {dataset["id"]: dataset for dataset in request("/metadata")["datasets"]}
dataset = datasets.get("paleocar_v3")
if not dataset or "ppt_annual" not in {v["id"] for v in dataset["variables"]}:
    raise SystemExit("This API does not serve PaleoCAR V3 annual precipitation.")

options = {
    "zonal_statistic": "mean",
    "transform": {"type": "NoTransform"},
    "requested_series_options": [{"name": "raw", "smoother": {"type": "NoSmoother"}}],
}
# Submit the extraction with a fresh key and the dataset release identity.
accepted = request(
    "/timeseries/extract",
    {
        **options,
        "dataset_id": dataset["id"],
        "variable_id": "ppt_annual",
        "selected_area": {"type": "Point", "coordinates": [-107.971802, 36.048799]},
        "time_range": {"gte": "1900", "lte": "1902"},
    },
    {
        "Idempotency-Key": uuid4().hex,
        "X-Skope-Release-Id": dataset["release_id"],
        "X-Skope-Declaration-Digest": dataset["declaration_digest"],
    },
)
# Poll until the extraction finishes.
job_id = accepted["job_id"]
status_url = f"/timeseries/status/{job_id}"
deadline = time.monotonic() + 60
while time.monotonic() < deadline:
    job = request(status_url)
    if job["status"] not in {"PENDING", "PROCESSING"}:
        break
    time.sleep(1)
else:
    raise SystemExit(f"Still waiting. Poll {base + status_url} again.")

if job["status"] != "SUCCESS":
    raise SystemExit(f"Extraction {job_id}: {job['status']} {job.get('error', '')}")
print("Extraction:", job["result"]["series"][0]["values"])

# Analyze the stored result using the extraction's job ID.
analysis = request(
    "/timeseries/analyze",
    {**options, "extraction_id": job_id, "time_range": {"gte": "1901", "lte": "1902"}},
)
print("Analysis:", analysis["series"][0]["values"])
PY
```

To extract another time series, check the dataset’s `time` in `/metadata`. Enter GeoJSON coordinates in longitude, latitude order.

## Retry an extraction

Save the `Idempotency-Key`, request body, and any source headers before submitting. If the response is lost, retry with the same values to recover the job. If `503` includes `Retry-After`, wait that many seconds before retrying. Supply both source headers or omit both.

A changed request with the same key returns `409 IDEMPOTENCY_CONFLICT`. Results expire 24 hours after acceptance. If the job store loses its data, results can disappear sooner. For `410 RESULT_EXPIRED`, submit a new request with a fresh key. [Extraction lifecycle and error codes](specs/recoverable-extraction-jobs-v1.md)

## Find version information

| Value | Where to find it |
| --- | --- |
| API document version | `info.version` in `/openapi.json` and the [Swagger heading](https://api.openskope.org/docs) |
| Running build and environment | `/version` |
| Dataset metadata format | `/metadata` under `schema_version` |
| Dataset release identity | Each dataset in `/metadata`, under `release_id` and `declaration_digest` |
