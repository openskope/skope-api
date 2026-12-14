# Plot and export precipitation near Chaco

Use PaleoCAR V3 to compare annual precipitation near Chaco before, during, and after the documented 1130–1180 CE drought. Both notebooks extract 1100–1200 CE from one grid cell, then reuse the job to analyze 1130–1180 CE. They plot the annual values and compare the means for the three periods. [Chaco Canyon climate history](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0258369)

The record represents reconstructed precipitation at one location. Individual years vary across all three periods. The CSV includes the values, units, request parameters, and dataset release ID and digest returned by the API.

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
