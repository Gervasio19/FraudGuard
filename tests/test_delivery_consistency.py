"""Pre-delivery consistency check (Phase 5C): key numbers in the delivery documents match the result files.

* Each registry entry reads one value from a committed result JSON file, formats
  it as the documents print it, and requires that text in every listed document.
* Context rule (mentor, Phase 5C; revised at the Phase 5C approval for readability):
  in the README and the executive summary, each document states the full test
  scope (52 frauds, ~6 evening hours of one day, 2013 public dataset) at least
  once, and every sentence that quotes a test figure either states the full
  scope, carries the short tag "test" plus the fraud count, or sits in a section
  whose first sentence states the full scope. Every sentence that quotes the
  test AP also gives the H1 interval.
* The test count stated in the documents equals the discovered suite.

Reads JSON and Markdown only; no dataset row, no model.
"""

from __future__ import annotations

import json
import re
import unittest

from src.config import PROJECT_ROOT

REPORTS = PROJECT_ROOT / "reports"
README = PROJECT_ROOT / "README.md"
EXECUTIVE = PROJECT_ROOT / "docs" / "EXECUTIVE_SUMMARY.md"
FINAL = PROJECT_ROOT / "docs" / "FINAL_REPORT.md"
REPRO = PROJECT_ROOT / "docs" / "REPRODUCIBILITY.md"


def _json(name: str) -> dict:
    return json.loads((REPORTS / name).read_text())


def _signed(x: float) -> str:
    return f"{x:+.3f}".replace("-", "−")


def registry() -> list[tuple[str, str, tuple]]:
    """(name, expected text, documents that must contain it)."""
    final = _json("phase5_final_test_results.json")
    phase5b3 = _json("phase5b3_results.json")
    posthoc = _json("phase5c_posthoc_missed_frauds.json")
    lr_k = {r["k"]: r for r in final["fixed_k"]["by_model"]["LR-10"]}
    h1 = final["headline"]["H1_lr10_average_precision"]
    h3 = final["headline"]["H3_paired_delta_ap_hgb_minus_lr"]["cbb_envelope_95_by_block_minutes"]["15"]
    n = final["test_scope"]["n_frauds"]
    ceiling = max(r["recall_at_k"] for r in lr_k.values())
    all3 = (README, EXECUTIVE, FINAL)
    return [
        ("test fraud count", f"{n} frauds", all3),
        ("LR-10 test AP (H1)", f"{h1['average_precision']:.3f}", all3),
        ("H1 interval", f"[{h1['cbb_15_min_95'][0]:.3f}, {h1['cbb_15_min_95'][1]:.3f}]", all3),
        ("delta AP (H3)", f"+{final['ranking']['delta_ap_hgb_minus_lr']:.3f}", all3),
        ("H3 CBB 15-min interval", f"[{_signed(h3['lower'])}, {_signed(h3['upper'])}]", (FINAL,)),
        ("TP@50", f"{lr_k[50]['tp']} of the {n}", all3),
        ("R@50 percent", f"{round(100 * lr_k[50]['recall_at_k'])}%", (README, EXECUTIVE)),
        ("R@50", f"R@50 {lr_k[50]['recall_at_k']:.2f}", (FINAL,)),
        ("R@100 percent", f"{round(100 * lr_k[100]['recall_at_k'])}%", (EXECUTIVE,)),
        ("R@100", f"R@100 {lr_k[100]['recall_at_k']:.2f}", (FINAL,)),
        ("recall ceiling", f"{round(100 * ceiling)}%", all3),
        ("HGB-14 test AP", f"{final['ranking']['average_precision']['HGB-14']:.3f}", (FINAL,)),
        ("dummy AP", f"{final['ranking']['reference_dummy_prior']['average_precision']:.4f}", (EXECUTIVE, FINAL)),
        ("LR O/E", f"{final['calibration']['by_model']['LR']['test']['observed_expected']['ratio']:.2f}", (FINAL,)),
        ("validation AP LR-10", f"{phase5b3['e1_conditional_bootstrap']['observed']['average_precision']['LR']:.3f}",
         (FINAL,)),
        ("E2 frequency", f"{phase5b3['e2_selection_aware']['gate']['frequency']:.2f}", (FINAL,)),
        ("test rows", f"{final['test_scope']['n_rows']:,}", (FINAL,)),
        ("missed by both (test)", f"{posthoc['test']['primary']['missed_by_both']['n']} of the {n}",
         (README, EXECUTIVE)),
        ("missed by both (test, report)", f"{posthoc['test']['primary']['missed_by_both']['n']} of {n}", (FINAL,)),
        ("missed by both (validation)", f"{posthoc['validation_comparison']['primary']['missed_by_both']['n']} of "
                                        f"{posthoc['validation_comparison']['n_frauds']}", (FINAL,)),
    ]


TEST_FIGURES = (r"0\.695", r"0\.748", r"\+0\.053", r"\b71%", r"\b79%", r"\b81%", r"\b37 of the 52",
                r"\b9 of the 52", r"30% more frauds")
SCOPE = (r"\b52 (test )?frauds", r"evening hours", r"\b2013\b")  # full scope: all three
SHORT_TAG = (r"(?i)\btest\b", r"\b52\b")  # short tag: "test" plus the fraud count


def sentences(text: str) -> list[str]:
    out = []
    for line in text.splitlines():
        out += [s for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9*\[(])", line) if s.strip()]
    return out


def sections(text: str) -> list[list[str]]:
    """Sentences grouped by Markdown section; the text before the first heading is a section too."""
    chunks = re.split(r"^#{1,6} .*$", text, flags=re.MULTILINE)
    return [sentences(chunk) for chunk in chunks]


def _all(patterns: tuple, sentence: str) -> bool:
    return all(re.search(p, sentence) for p in patterns)


def context_violations(text: str, ap: str, interval: str) -> list[str]:
    """Sentences that quote a test figure without scope, or the test AP without the H1 interval."""
    bad = []
    for section in sections(text):
        section_scoped = bool(section) and _all(SCOPE, section[0])
        for sentence in section:
            if not any(re.search(p, sentence) for p in TEST_FIGURES):
                continue
            scoped = section_scoped or _all(SCOPE, sentence) or _all(SHORT_TAG, sentence)
            if not scoped or (ap in sentence and interval not in sentence):
                bad.append(sentence)
    return bad


class TestKeyNumbers(unittest.TestCase):
    def test_every_key_number_matches_its_result_file(self):
        texts = {path: path.read_text() for path in (README, EXECUTIVE, FINAL)}
        for name, expected, documents in registry():
            for path in documents:
                with self.subTest(number=name, document=path.name):
                    self.assertTrue(expected in texts[path], f"{expected!r} not found")


class TestContextRule(unittest.TestCase):
    def test_test_figures_carry_their_scope_and_ap_carries_h1(self):
        final = _json("phase5_final_test_results.json")
        h1 = final["headline"]["H1_lr10_average_precision"]
        interval = f"[{h1['cbb_15_min_95'][0]:.3f}, {h1['cbb_15_min_95'][1]:.3f}]"
        ap = f"{h1['average_precision']:.3f}"
        for path in (README, EXECUTIVE):
            with self.subTest(document=path.name):
                text = path.read_text()
                self.assertTrue(any(_all(SCOPE, s) for s in sentences(text)), "full scope never stated")
                self.assertEqual(context_violations(text, ap, interval), [])

    def test_rule_helpers_on_synthetic_text(self):
        self.assertEqual(sentences("AP was 0.695 (95% interval [0.497, 0.860]). Next one."),
                         ["AP was 0.695 (95% interval [0.497, 0.860]).", "Next one."])
        ap, interval = "0.695", "[0.497, 0.860]"
        full = "On test (52 frauds, ~6 evening hours of one day, 2013 public dataset), recall was 71%."
        self.assertEqual(context_violations(full, ap, interval), [])
        self.assertEqual(context_violations("# R\nIntro.\nOn test (52 frauds), recall was 71%.", ap, interval), [])
        self.assertEqual(context_violations("# R\nRecall was 71%.", ap, interval), ["Recall was 71%."])
        scoped_section = f"# R\n{full}\nRecall was 79%.\n# Next\nRecall was 81%."
        self.assertEqual(context_violations(scoped_section, ap, interval), ["Recall was 81%."])
        self.assertEqual(context_violations(f"# R\n{full}\nAP was 0.695.", ap, interval), ["AP was 0.695."])


class TestStatedTestCount(unittest.TestCase):
    def test_documents_state_the_discovered_test_count(self):
        # same discovery as the documented command (tests/ is not a package)
        count = unittest.defaultTestLoader.discover(str(PROJECT_ROOT / "tests")).countTestCases()
        for path, pattern in ((README, r"(\d+) `unittest` tests"), (FINAL, r"(\d+) `unittest` tests"),
                              (REPRO, r"Ran (\d+) tests")):
            with self.subTest(document=path.name):
                stated = re.findall(pattern, path.read_text())
                self.assertTrue(stated)
                self.assertEqual({int(s) for s in stated}, {count})


if __name__ == "__main__":
    unittest.main()
