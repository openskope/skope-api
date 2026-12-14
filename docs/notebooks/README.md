# Plot and export precipitation near Chaco

Both notebooks extract PaleoCAR V3 annual precipitation for 1900–1902 and use the same job to analyze 1901–1902. They plot both series and export one CSV with the values, units, request parameters, and the dataset release ID and digest returned by the API.

Run either example from `docs/notebooks/` using [uv](https://docs.astral.sh/uv/getting-started/installation/). Keep the notebook beside [`chaco.py`](chaco.py), which handles the API requests and CSV export.

## Jupyter

```bash
uv run --with jupyterlab --with matplotlib jupyter lab chaco-extraction.ipynb
```

Run the cells in order. The final cell writes `chaco-precipitation.csv` in the notebook directory.

## Marimo

```bash
uv run --with marimo --with matplotlib marimo run chaco_marimo.py
```

Click **Run extraction** to submit a job. When the plot appears, click **Download series and provenance** to save the CSV.

Both notebooks use production by default. Set `SKOPE_API_URL` to `https://staging-api.openskope.org` before launching to use staging. Each run of the submission cell or button starts a new job. Results expire 24 hours after acceptance. [API extraction quickstart](../extraction-quickstart.md)

The `extraction_request` and `analysis_request` columns contain JSON request bodies. The analysis request is empty on extraction rows. The `release_id` and `declaration_digest` columns identify the accepted dataset release, and a blank value represents missing data.
