import marimo

__generated_with = "0.26.1"
app = marimo.App()


@app.cell
def _():
    import marimo as mo

    from chaco import (
        analyze_range,
        export_csv,
        plot_precipitation,
        submit_chaco,
        summarize_periods,
        wait_for_result,
    )

    return (
        analyze_range,
        export_csv,
        mo,
        plot_precipitation,
        submit_chaco,
        summarize_periods,
        wait_for_result,
    )


@app.cell
def _(mo):
    mo.md("""
    # Extract and plot precipitation near Chaco

    Extract PaleoCAR V3 annual precipitation for 1100–1200 CE. Compare the
    documented 1130–1180 CE drought interval with the years around it, then
    download both series and their provenance.
    """)


@app.cell
def _(mo):
    run_extraction = mo.ui.run_button(label="Run extraction")
    run_extraction
    return (run_extraction,)


@app.cell
def run_chaco(mo, run_extraction, submit_chaco, wait_for_result):
    mo.stop(not run_extraction.value)
    extraction = submit_chaco()
    extracted = wait_for_result(extraction)
    mo.md(f"Dataset release `{extraction.accepted['release_id']}`")
    return extracted, extraction


@app.cell
def analyze_chaco(
    analyze_range, extracted, extraction, mo, plot_precipitation, summarize_periods
):
    analysis_request, analyzed = analyze_range(extraction)
    mo.vstack(
        [
            plot_precipitation(extracted, analyzed, extraction.unit),
            mo.md(summarize_periods(extracted, analyzed, extraction.unit)),
        ]
    )
    return analysis_request, analyzed


@app.cell
def download_chaco(
    analysis_request,
    analyzed,
    export_csv,
    extracted,
    extraction,
    mo,
):
    mo.download(
        data=export_csv(extraction, extracted, analysis_request, analyzed),
        filename="chaco-precipitation.csv",
        mimetype="text/csv",
        label="Download series and provenance",
    )


if __name__ == "__main__":
    app.run()
