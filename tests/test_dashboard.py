"""Read-only results dashboard (Phase 5C-d).

* Loader: reads only the four whitelisted result files; missing files, invalid
  JSON and missing keys raise ``ResultsError`` with a clear message.
* Isolation: ``app/`` never imports ``src``, scikit-learn, data or runner code,
  and names no file other than the four result files.
* Labelling: no currency symbol; the [H] banner on every hypothetical page and tab.
* Smoke test (skipped without Streamlit): every page renders, shows the key numbers
  of the delivery registry, and a missing result file gives an error message.
"""

from __future__ import annotations

import ast
import importlib.util
import re
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from delivery_registry import PROJECT_ROOT, _json, registry  # noqa: E402

from app import results  # noqa: E402

APP = PROJECT_ROOT / "app"
APP_FILES = sorted(APP.rglob("*.py"))
VIEWS = ("overview", "fixed_k", "operations", "calibration", "missed_frauds")
ALLOWED_IMPORTS = {"__future__", "functools", "json", "pathlib", "sys", "altair", "pandas", "streamlit", "app"}
#: Registry numbers the dashboard shows (the rest use report-specific wording).
DASHBOARD_NUMBERS = ("test fraud count", "LR-10 test AP (H1)", "H1 interval", "delta AP (H3)",
                     "H3 CBB 15-min interval", "TP@50", "R@50 percent", "R@100 percent",
                     "HGB-14 test AP", "dummy AP", "LR O/E", "validation AP LR-10", "missed by both (test)",
                     "missed by both (validation)", "test rows")
HAS_STREAMLIT = importlib.util.find_spec("streamlit") is not None


class _TempResults:
    """Point the loader at a temporary results folder."""

    def __init__(self):
        self.tmp = tempfile.TemporaryDirectory()

    def __enter__(self) -> Path:
        self.saved = results.RESULTS_DIR
        results.RESULTS_DIR = Path(self.tmp.name)
        results._read.cache_clear()
        return results.RESULTS_DIR

    def __exit__(self, *exc):
        results.RESULTS_DIR = self.saved
        results._read.cache_clear()
        self.tmp.cleanup()


class TestLoader(unittest.TestCase):
    def test_whitelist_is_the_four_result_files(self):
        self.assertEqual(set(results.FILES.values()), {"phase5_final_test_results.json", "phase5b3_results.json",
                                                       "phase5b4_results.json",
                                                       "phase5c_posthoc_missed_frauds.json"})
        with self.assertRaises(results.ResultsError):
            results.load("freeze_manifest")

    def test_missing_file_invalid_json_and_missing_key_raise_clear_errors(self):
        with _TempResults() as folder:
            with self.assertRaisesRegex(results.ResultsError, "missing: reports/phase5_final_test_results.json"):
                results.load("final")
            (folder / results.FILES["final"]).write_text("{not json")
            with self.assertRaisesRegex(results.ResultsError, "not valid JSON"):
                results.load("final")
            (folder / results.FILES["final"]).write_text('{"headline": {}}')
            results._read.cache_clear()  # the loader caches each file by path
            with self.assertRaisesRegex(results.ResultsError, "headline.H1_lr10_average_precision"):
                results.headline()
            (folder / results.FILES["final"]).write_text('{"cost": {"hypothetical": false}}')
            results._read.cache_clear()
            with self.assertRaisesRegex(results.ResultsError, "not marked hypothetical"):
                results.disclosure("final", "cost")

    def test_page_data_matches_the_result_files(self):
        final, posthoc = _json("phase5_final_test_results.json"), _json("phase5c_posthoc_missed_frauds.json")
        h = results.headline()
        h1 = final["headline"]["H1_lr10_average_precision"]
        self.assertEqual(h["ap"], h1["average_precision"])
        self.assertEqual(list(h["ap_interval"]), h1["cbb_15_min_95"])
        self.assertEqual(h["delta_ap"], final["ranking"]["delta_ap_hgb_minus_lr"])
        self.assertEqual(h["n_frauds"], 52)
        ks = final["fixed_k"]["ks"]
        fixed = results.fixed_k_rows()
        self.assertEqual(len(fixed), 2 * 3 * len(ks))
        lr_test = {r["k"]: r for r in fixed if r["partition"] == "test" and r["model"] == "LR-10"}
        for row in final["fixed_k"]["by_model"]["LR-10"]:
            self.assertEqual((lr_test[row["k"]]["tp"], lr_test[row["k"]]["recall"]), (row["tp"], row["recall_at_k"]))
        self.assertEqual({r["n_frauds"] for r in fixed if r["partition"] == "validation"}, {56})
        queue = results.queue_rows()
        self.assertEqual(len(queue), 2 * len(final["time_based_queue"]["scenarios"]) * 3)
        self.assertEqual(len(results.cost_rows()), 2 * len(final["cost"]["by_model"]["LR-10"]) * 2)
        self.assertEqual(results.calibration()["LR-10"]["oe"], final["calibration"]["by_model"]["LR"]["test"][
            "observed_expected"])
        self.assertEqual(results.posthoc()["label"], posthoc["label"])


class TestIsolation(unittest.TestCase):
    def test_app_imports_only_the_allowed_modules(self):
        self.assertTrue(APP_FILES)
        for path in APP_FILES:
            for node in ast.walk(ast.parse(path.read_text())):
                names = ([a.name for a in node.names] if isinstance(node, ast.Import)
                         else [node.module or ""] if isinstance(node, ast.ImportFrom) else [])
                for name in names:
                    with self.subTest(file=path.name, module=name):
                        self.assertIn(name.split(".")[0], ALLOWED_IMPORTS)

    def test_app_names_no_file_other_than_the_whitelist(self):
        allowed = set(results.FILES.values()) | {"streamlit_app.py"}
        for path in APP_FILES:
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    for name in re.findall(r"[\w./-]+\.(?:json|csv|pkl|joblib|parquet|py)\b", node.value):
                        with self.subTest(file=path.name, name=name):
                            self.assertIn(Path(name).name, allowed)
                    self.assertNotIn("data/raw", node.value)
            source = path.read_text()
            if path.name != "results.py":  # only the loader opens files
                for call in ("open(", "read_text(", "read_bytes(", "json.load"):
                    self.assertNotIn(call, source, f"{path.name} calls {call}")

    def test_no_currency_and_hypothetical_banners(self):
        for path in APP_FILES:
            with self.subTest(file=path.name):
                self.assertIsNone(re.search(r"[$€£¥₫]", path.read_text()))
        operations = (APP / "views" / "operations.py").read_text()
        self.assertEqual(operations.count("ui.hypothetical_banner("), 3)  # the page and each of its two tabs
        self.assertEqual(operations.count("results.disclosure("), 2)
        for view in VIEWS:
            source = (APP / "views" / f"{view}.py").read_text()
            if 'st.title("' in source and "[H]" in re.search(r'st\.title\("([^"]*)"', source).group(1):
                self.assertIn("ui.hypothetical_banner(", source, view)

    def test_deployment_requirements_pin_streamlit_only(self):
        lines = [line.strip() for line in (APP / "requirements.txt").read_text().splitlines()
                 if line.strip() and not line.startswith("#")]
        self.assertEqual(len(lines), 1)
        self.assertRegex(lines[0], r"^streamlit==\d+\.\d+\.\d+$")


def _page_text(at) -> str:
    parts = []
    for kind in ("title", "header", "subheader", "markdown", "caption", "info", "warning", "error", "success"):
        parts += [str(e.value) for e in getattr(at, kind)]
    parts += [f"{m.label} {m.value}" for m in at.metric]
    parts += [e.value.to_string() for e in at.dataframe]
    return "\n".join(parts)


def _run_view(view: str):
    from streamlit.testing.v1 import AppTest
    return AppTest.from_string(f"from app.views import {view}\n{view}.render()\n", default_timeout=60).run()


@unittest.skipUnless(HAS_STREAMLIT, "Streamlit is not installed (pip install -r app/requirements.txt)")
class TestAppSmoke(unittest.TestCase):
    def test_every_page_renders_and_shows_the_registry_numbers(self):
        texts = {}
        for view in VIEWS:
            at = _run_view(view)
            with self.subTest(view=view):
                self.assertFalse(at.exception, [e.value for e in at.exception])
                self.assertFalse(at.error, [e.value for e in at.error])
            texts[view] = _page_text(at)
        shown = "\n".join(texts.values())
        expected = {name: text for name, text, _ in registry()}
        for name in DASHBOARD_NUMBERS:
            with self.subTest(number=name):
                self.assertIn(expected[name], shown)
        self.assertIn("Built only from committed result files; no data, no models, no rescoring.",
                      texts["overview"])
        self.assertIn("~6 evening hours of one day, 2013 public dataset", texts["overview"])
        final = _json("phase5_final_test_results.json")
        for model, rows in final["fixed_k"]["by_model"].items():  # the plateau, per model, on the Fixed-K page
            last = max(rows, key=lambda r: r["k"])
            self.assertIn(f"{last['tp']} of 52 ({round(100 * last['recall_at_k'])}%, {model})", texts["fixed_k"])

    def test_hypothetical_and_posthoc_labels_render(self):
        at = _run_view("operations")
        warnings = [w.value for w in at.warning]
        self.assertGreaterEqual(len(warnings), 3)
        self.assertTrue(all("[H] Hypothetical" in w and "not observed real-world facts" in w for w in warnings))
        at = _run_view("missed_frauds")
        self.assertIn("POST-HOC, EXPLORATORY, AFTER TEST RESULTS WERE SEEN", at.warning[0].value)

    def test_missing_result_file_shows_an_error_not_a_crash(self):
        with _TempResults():
            for view in VIEWS:
                at = _run_view(view)
                with self.subTest(view=view):
                    self.assertFalse(at.exception)
                    self.assertTrue(at.error)
                    self.assertIn("Result file missing", at.error[0].value)

    def test_entry_point_runs_the_overview(self):
        from streamlit.testing.v1 import AppTest
        at = AppTest.from_file(str(APP / "streamlit_app.py"), default_timeout=60).run()
        self.assertFalse(at.exception, [e.value for e in at.exception])
        self.assertEqual(at.title[0].value, "FraudGuard: final results")


if __name__ == "__main__":
    unittest.main()
