"""Run the documented Streamlit example and export its plotted data."""
from pathlib import Path
import json
import sys

from streamlit.testing.v1 import AppTest


ROOT = Path(__file__).resolve().parent
APP = ROOT / "app.py"


def check_case(backend, index, expected, grid_size=40, include_strips=False):
    app = AppTest.from_file(str(APP), default_timeout=45).run()
    assert not app.exception, list(app.exception)

    def by_label(elements, label):
        return next(item for item in elements if item.label == label)

    by_label(app.selectbox, "alpha choice").set_value("golden mean: (sqrt(5)-1)/2")
    by_label(app.selectbox, "spectrum backend").set_value(backend)
    by_label(app.number_input, "convergent index n").set_value(index)
    by_label(app.number_input, "n_theta grid size").set_value(grid_size)
    by_label(app.number_input, "n_k grid size").set_value(grid_size)
    if include_strips:
        by_label(app.checkbox, "Chambers interval strips").check()
    by_label(app.button, "Run test").click().run()
    assert not app.exception, list(app.exception)
    tables = [list(table.value["p/q"]) for table in app.dataframe]
    assert expected in tables, tables
    metrics = {item.label: item.value for item in app.metric}
    assert metrics["Contained numerically?"] == "yes", metrics
    assert metrics["Escaping sampled points"] == "0", metrics
    if include_strips:
        assert metrics["Is n+2 covered?"] == "yes", metrics
        assert metrics["Escape intervals"] == "0", metrics
    charts = [json.loads(chart.proto.spec) for chart in app.get("plotly_chart")]
    assert len(charts) == (3 if include_strips else 2)
    main = next(ch for ch in charts if ch["layout"]["title"]["text"] ==
                "Sampled Spectra and Containment Cover")
    print(f"{backend}: {', '.join(expected)}, {metrics['Escaping sampled points']} sample escapes")
    return main


if __name__ == "__main__":
    example = check_case("Chambers", 4, ["3/5", "5/8", "8/13"], include_strips=True)
    check_case("brute force sanity check", 4, ["3/5", "5/8", "8/13"])
    check_case("brute force sanity check", 0, ["0/1", "1/1", "1/2"], grid_size=4)
    if len(sys.argv) == 2:
        Path(sys.argv[1]).write_text(json.dumps(example), encoding="utf-8")
