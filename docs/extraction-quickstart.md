# Extract a time series with the SKOPE API

This Python 3 example retrieves three annual precipitation values from PaleoCAR
V3 for a point near Chaco, then narrows the result to two years with the analysis
endpoint. It uses the standard library and defaults to the public production API.
Set `SKOPE_API_URL=https://staging-api.openskope.org` to run it against staging.
For other selections, check the dataset's `time` in `/metadata` and use
longitude, latitude order for GeoJSON coordinates.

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
    headers = {"Accept": "application/json", **(headers or {})}
    data = None
    if payload is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(payload).encode()
    try:
        with urlopen(Request(base + path, data=data, headers=headers), timeout=30) as response:
            return json.load(response)
    except HTTPError as error:
        raise SystemExit(f"{path} returned HTTP {error.code}: {error.read().decode()}") from error


metadata = request("/metadata")
dataset = next((d for d in metadata["datasets"] if d["id"] == "paleocar_v3"), None)
if dataset is None or not any(v["id"] == "ppt_annual" for v in dataset["variables"]):
    raise SystemExit("This API does not serve PaleoCAR V3 annual precipitation.")

options = {
    "zonal_statistic": "mean",
    "transform": {"type": "NoTransform"},
    "requested_series_options": [{"name": "raw", "smoother": {"type": "NoSmoother"}}],
}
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
job_id = accepted["job_id"]
deadline = time.monotonic() + 60
while time.monotonic() < deadline:
    job = request(f"/timeseries/status/{job_id}")
    if job["status"] == "SUCCESS":
        print("Extraction:", job["result"]["series"][0]["values"])
        break
    if job["status"] in {"FAILED", "TIMED_OUT"}:
        raise SystemExit(f"Extraction {job_id}: {job['status']} {job.get('error', '')}")
    time.sleep(1)
else:
    raise SystemExit(f"Still waiting for extraction {job_id}. Poll its status URL again.")

analysis = request(
    "/timeseries/analyze",
    {**options, "extraction_id": job_id, "time_range": {"gte": "1901", "lte": "1902"}},
)
print("Analysis:", analysis["series"][0]["values"])
PY
```

## Recover an extraction attempt

The example submits one extraction each time you run it. In a client that retries
requests, save the key, body, and source headers before submitting. If acceptance
is uncertain, reuse all three to recover the same job. For `503` responses with a
`Retry-After` header, wait the indicated number of seconds. A key reused with a
different request produces `409 IDEMPOTENCY_CONFLICT`. Both source identity
headers are optional and must be sent together when used.

Results expire 24 hours after acceptance, and loss of the transient job store
can remove them sooner. A `410 RESULT_EXPIRED` requires a new extraction attempt
with a fresh key. Use the structured error code to decide how to recover. See
the [extraction lifecycle and error codes](specs/recoverable-extraction-jobs-v1.md).

## Identify the API and dataset release

| Value | Where to find it |
| --- | --- |
| API document version | `/openapi.json` under `info.version`, also shown by [Swagger](https://api.openskope.org/docs) |
| Running software build and environment | `/version`. Match the reported build to a [tagged software release](https://github.com/openskope/skope-api/releases) when applicable. |
| Dataset metadata format | `/metadata` under `schema_version` |
| Dataset release identity | Each dataset in `/metadata`, under `release_id` and `declaration_digest` |
