# Extract a time series with the SKOPE API

Extract reconstructed annual precipitation near Chaco for 1100–1200 CE, then select the documented drought interval, 1130–1180 CE, from the stored result. The wider window shows how the dry period compares with the years around it. [Chaco Canyon climate history](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0258369)

## Run the Python example

The example uses Python 3’s standard library and calls production by default. To use staging, set `SKOPE_API_URL` to `https://staging-api.openskope.org`. To plot, compare, and export the results, use the [Jupyter or Marimo notebook](notebooks/README.md).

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
        "time_range": {"gte": "1100", "lte": "1200"},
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
print("Extracted years:", len(job["result"]["series"][0]["timesteps"]))

# Analyze the stored result using the extraction's job ID.
analysis = request(
    "/timeseries/analyze",
    {**options, "extraction_id": job_id, "time_range": {"gte": "1130", "lte": "1180"}},
)
print("Years in the drought window:", len(analysis["series"][0]["timesteps"]))
PY
```

To extract another time series, check the dataset’s `time` in `/metadata`. Enter GeoJSON coordinates in longitude, latitude order.

## Run the example with a coding agent

Paste this prompt into a coding agent that can run Python and make HTTP requests. Edit the point or years to use your own study area and time window.

```text
Use Python 3 to extract and analyze reconstructed annual precipitation near Chaco.
Use SKOPE_API_URL if it is set, otherwise use https://api.openskope.org.

1. Read /openapi.json for the request and response schemas. Check /metadata to
   confirm that paleocar_v3 serves ppt_annual and covers the requested years.
2. Submit one POST to /timeseries/extract for the GeoJSON Point
   [-107.971802, 36.048799] (longitude, latitude), using the inclusive years
   1100 through 1200 CE. Request the mean, with no transform or smoothing.
   Send a fresh Idempotency-Key and set X-Skope-Release-Id and
   X-Skope-Declaration-Digest from that dataset's metadata. If the submission
   response is lost, reuse the same request body and headers when retrying.
3. Poll GET /timeseries/status/{job_id} about once a second for up to one minute.
   If the job fails or is still running at the deadline, report the job ID and
   last status, along with any API error, and stop.
4. After SUCCESS, POST to /timeseries/analyze using the job ID as extraction_id.
   Keep the same series options and select the inclusive years 1130 through 1180 CE.
5. Report the number of timesteps returned for each window and the dataset
   release ID. Include the Python code you ran so I can reproduce the result.
```

## Retry an extraction

The example stops on HTTP errors. For a client that retries, save the `Idempotency-Key`, request body, and any source headers before submitting. If the response is lost, retry with the same values to recover the job. If `503` includes `Retry-After`, wait that many seconds before retrying. Supply both source headers or omit both.

A changed request with the same key returns `409 IDEMPOTENCY_CONFLICT`. Results expire 24 hours after acceptance. If the job store loses its data, results can disappear sooner. For `410 RESULT_EXPIRED`, submit a new request with a fresh key. [Extraction lifecycle and error codes](specs/recoverable-extraction-jobs-v1.md)

## Find version information

| Value | Where to find it |
| --- | --- |
| SKOPE API release version | `info.version` in `/openapi.json` and the [Swagger heading](https://api.openskope.org/docs) |
| Running build and environment | `/version` |
| Dataset metadata format | `/metadata` under `schema_version` |
| Dataset release identity | Each dataset in `/metadata`, under `release_id` and `declaration_digest` |
