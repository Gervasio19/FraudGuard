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

import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from delivery_registry import EXECUTIVE, FINAL, PROJECT_ROOT, README, REPRO, _json, registry  # noqa: E402

TEST_FIGURES = (r"0\.695", r"0\.748", r"\+0\.053", r"\b71%", r"\b79%", r"\b81%", r"\b81–83%", r"\b37 of the 52",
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
