"""Environment manifest, freeze-manifest template and result-file policy (Phase 5B-0).

* **Environment manifest** (``reports/environment_manifest.json``): Python and
  package versions, dataset fingerprint, Git commit, frozen seeds and a hash of
  the pre-registered configuration. It records the environment in which it was
  generated; it does not certify any other environment.
* **Freeze-manifest template** (``docs/templates/phase5_freeze_manifest.template.json``):
  the structure of the manifest that protocol Section 4.2 step 9 commits before
  any test scoring. It separates the *pre-registered configuration* (fixed
  now) from *validation-stage decisions* (filled at step 9). It never holds
  results; those live in the result files it points to. Schema 2 (Phase 5B-5,
  decision D1) adds the ``conventions`` and ``test_evaluation_plan`` blocks
  (copied from ``src/models/phase5b5_plan.py``), the missing step-9 items, and
  the acknowledgment rules of decision D2 (:func:`acknowledgement_state`,
  :func:`differences_outside_acknowledgement`).
* **Result-file policy** (``docs/result_storage_policy.md``): strict JSON, no
  absolute paths, target <= 5 MB, hard limit 10 MB (1 MB = 1,000,000 bytes).

Usage, from the repository root::

    python -m src.reproducibility.manifest environment   # write reports/environment_manifest.json
    python -m src.reproducibility.manifest template      # rewrite the freeze-manifest template
    python -m src.reproducibility.manifest check-size reports/*.json

Nothing here fits a model, reads a label or computes a metric.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import re
import subprocess
import sys
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from src.config import PROJECT_ROOT
from src.evaluation.cost_thresholds import bayes_logit_threshold
from src.models.phase5_settings import RANKING_SCORE_METHOD, pre_registered_configuration
from src.models.phase5b5_plan import (
    PINNED_DEVELOPMENT_FILES, TEST_SCOPE_STATEMENT, conventions, test_evaluation_plan,
)
from src.reproducibility.dataset import EXPECTED_RELATIVE_PATH, EXPECTED_SHA256, verify_dataset

#: Environment-manifest schema (unchanged since Phase 5B-0).
ENVIRONMENT_SCHEMA_VERSION = 1
SCHEMA_VERSION = ENVIRONMENT_SCHEMA_VERSION  # backward-compatible name
#: Freeze-manifest schema. Version 2 (Phase 5B-5, decision D1) adds the conventions and
#: test_evaluation_plan blocks and the step-9 items missing from version 1.
FREEZE_SCHEMA_VERSION = 2
REQUIREMENTS_FILE = PROJECT_ROOT / "requirements.txt"
NOTEBOOK_REQUIREMENTS_FILE = PROJECT_ROOT / "requirements-notebook.txt"
ENVIRONMENT_MANIFEST_PATH = PROJECT_ROOT / "reports" / "environment_manifest.json"
FREEZE_TEMPLATE_PATH = PROJECT_ROOT / "docs" / "templates" / "phase5_freeze_manifest.template.json"
#: Packages not listed in requirements but relevant to scikit-learn's numerics.
TRANSITIVE_PACKAGES = ("joblib", "threadpoolctl")

RESULT_TARGET_BYTES = 5_000_000
RESULT_HARD_LIMIT_BYTES = 10_000_000

FREEZE_MANIFEST_TYPE = "fraudguard_phase5_freeze_manifest"
FREEZE_STATUSES = ("template", "frozen")
FREEZE_TOP_LEVEL_KEYS = (
    "manifest_type", "schema_version", "status", "notes", "protocol", "provenance",
    "environment", "dataset", "pre_registered_configuration", "validation_stage_decisions",
    "conventions", "test_evaluation_plan", "test_scope_acknowledgement",
)
MODEL_FAMILIES = ("logistic_regression", "hist_gradient_boosting")
#: The only fields that the step-10 commit may fill (decision D2). Everything else is frozen at step 9.
ACKNOWLEDGEMENT_FIELDS = (
    ("provenance", "approved_by"), ("provenance", "approval_date"),
    ("test_scope_acknowledgement", "acknowledged"), ("test_scope_acknowledgement", "acknowledged_by"),
    ("test_scope_acknowledgement", "date"),
)
TEST_K_EDGES_RULE = ("computed inside the guarded run from test scores alone (label-free stage, decision D3), "
                     "written to disk and hashed before the test labels are joined; never stored here")
NOT_AVAILABLE_UNCALIBRATED = "not available (no valid calibrator)"
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_GIT_SHA = re.compile(r"^[0-9a-f]{40}$")
_ISO_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

_REQUIREMENT_NAME = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)\s*(.*?)\s*$")
_WINDOWS_ABSOLUTE = re.compile(r"^[A-Za-z]:[\\/]")


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------

def json_safe(value):
    """Replace NaN/inf floats with None, recursively (strict JSON)."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    return value


def dumps_strict(obj) -> str:
    return json.dumps(json_safe(obj), indent=2, allow_nan=False) + "\n"


def find_absolute_paths(obj, location: str = "") -> list[str]:
    """Return the locations of strings that look like absolute or home-relative paths."""
    found: list[str] = []
    if isinstance(obj, dict):
        for key, value in obj.items():
            found += find_absolute_paths(value, f"{location}/{key}")
    elif isinstance(obj, list):
        for i, value in enumerate(obj):
            found += find_absolute_paths(value, f"{location}/{i}")
    elif isinstance(obj, str):
        if obj.startswith(("/", "~", "\\\\")) or _WINDOWS_ABSOLUTE.match(obj) or str(Path.home()) in obj:
            found.append(location or "/")
    return found


def canonical_sha256(obj) -> str:
    text = json.dumps(json_safe(obj), sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def parse_requirements(path: Path) -> dict[str, str]:
    """Map package name to its version specifier; skips blanks, comments and ``-r`` lines."""
    requirements: dict[str, str] = {}
    if not Path(path).is_file():
        return requirements
    for raw in Path(path).read_text().splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line or line.startswith("-"):
            continue
        match = _REQUIREMENT_NAME.match(line)
        if match:
            requirements[match.group(1)] = match.group(2)
    return requirements


def installed_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def git_state(root: Path = PROJECT_ROOT) -> dict:
    """``{"commit": <HEAD sha or None>, "dirty": <bool or None>}``; None when Git is unavailable."""
    def run(*args: str) -> str | None:
        try:
            completed = subprocess.run(["git", "-C", str(root), *args], capture_output=True,
                                       text=True, check=True, timeout=30)
        except (OSError, subprocess.SubprocessError):
            return None
        return completed.stdout.strip()

    commit = run("rev-parse", "HEAD")
    status = run("status", "--porcelain")
    return {"commit": commit or None, "dirty": None if status is None else bool(status)}


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


# ---------------------------------------------------------------------------
# Environment manifest
# ---------------------------------------------------------------------------

def environment_manifest(dataset_path: Path | None = None) -> dict:
    config = pre_registered_configuration()
    packages: dict[str, dict] = {}
    for file, role in ((REQUIREMENTS_FILE, "required"), (NOTEBOOK_REQUIREMENTS_FILE, "optional (notebook)")):
        for name, spec in parse_requirements(file).items():
            packages[name] = {"role": role, "specifier": spec or None, "installed": installed_version(name)}
    for name in TRANSITIVE_PACKAGES:
        packages.setdefault(name, {"role": "transitive (scikit-learn)", "specifier": None,
                                   "installed": installed_version(name)})
    dataset = verify_dataset(dataset_path) if dataset_path is not None else verify_dataset()
    return {
        "manifest_type": "fraudguard_environment_manifest",
        "schema_version": ENVIRONMENT_SCHEMA_VERSION,
        "generated_at_utc": utc_now(),
        "scope": ("Records the environment in which this file was generated. It does not certify "
                  "that any other environment reproduces the project's results."),
        "git": git_state(),
        "python": {"version": platform.python_version(), "implementation": platform.python_implementation()},
        "platform": {"system": platform.system(), "machine": platform.machine()},
        "packages": packages,
        "dataset": dataset,
        "seeds": config["seeds"],
        "configuration": {
            "ranking_score_method": RANKING_SCORE_METHOD,
            "pre_registered_configuration_sha256": canonical_sha256(config),
            "source": "src/models/phase5_settings.py",
        },
    }


# ---------------------------------------------------------------------------
# Freeze manifest
# ---------------------------------------------------------------------------

def freeze_manifest_template() -> dict:
    """The schema-2 freeze manifest with every step-9 field still unset (None).

    The pre-registered configuration, the conventions and the test-evaluation
    plan are already fixed in code, so the template carries them in full.
    """
    return {
        "manifest_type": FREEZE_MANIFEST_TYPE,
        "schema_version": FREEZE_SCHEMA_VERSION,
        "status": "template",
        "notes": [
            "Template only: no decision has been frozen and no experiment has been run.",
            "pre_registered_configuration is fixed before any model is fitted (protocol Revision 4 "
            "and Addendum C). validation_stage_decisions are filled at protocol Section 4.2 step 9.",
            "conventions and test_evaluation_plan are fixed in code (src/models/phase5b5_plan.py; owner and "
            "mentor decisions D1-D12, 2026-12-01) and must be copied unchanged.",
            "This manifest never stores metric values or predictions; it holds decisions and points to result "
            "files pinned by SHA-256.",
            "Only the acknowledgment and approval fields may change after the freeze commit (decision D2).",
            "Paths are repository-relative. A frozen copy is committed before any test scoring.",
        ],
        "protocol": {
            "document": "docs/phase_5a_experimental_protocol.md",
            "revision": 4,
            "clarification_addendum": "Addendum C (Phase 5B-0)",
        },
        "provenance": {
            "git_commit": None, "git_dirty": None, "created_at_utc": None, "frozen_at_utc": None,
            "approved_by": None, "approval_date": None,
        },
        "environment": {"python": None, "packages": None},
        "dataset": {"path": EXPECTED_RELATIVE_PATH, "expected_sha256": EXPECTED_SHA256, "observed_sha256": None},
        "pre_registered_configuration": pre_registered_configuration(),
        "validation_stage_decisions": {
            "selected_configurations": {family: None for family in MODEL_FAMILIES},
            "calibration": {family: {"status": None, "A": None, "B": None} for family in MODEL_FAMILIES},
            "champion": None,
            "champion_config_id": None,
            "challenger_config_id": None,
            "reliability_k_derived_edges": {"validation": None, "test": TEST_K_EDGES_RULE},
            "empirical_thresholds_per_cost_ratio": None,
            "bayes_thresholds_per_cost_ratio": None,
            "development_results_files": None,
        },
        "conventions": conventions(),
        "test_evaluation_plan": test_evaluation_plan(),
        "test_scope_acknowledgement": {"statement": TEST_SCOPE_STATEMENT, "acknowledged": None,
                                       "acknowledged_by": None, "date": None},
    }


def _nulls(obj, location: str) -> list[str]:
    if obj is None:
        return [location]
    if isinstance(obj, dict):
        return [n for k, v in obj.items() for n in _nulls(v, f"{location}/{k}")]
    if isinstance(obj, list):
        return [n for i, v in enumerate(obj) for n in _nulls(v, f"{location}/{i}")]
    return []


def _get(manifest: dict, path: tuple[str, ...]):
    value = manifest
    for key in path:
        if not isinstance(value, dict):
            return None
        value = value.get(key)
    return value


def acknowledgement_state(manifest: dict) -> str:
    """'empty' (all D2 fields unset), 'complete' (all set and well-formed) or 'partial'."""
    values = [_get(manifest, path) for path in ACKNOWLEDGEMENT_FIELDS]
    if all(v is None for v in values):
        return "empty"
    approved_by, approval_date, acknowledged, acknowledged_by, date = values
    complete = (isinstance(approved_by, str) and approved_by.strip() != ""
                and isinstance(approval_date, str) and bool(_ISO_DATE.match(approval_date))
                and acknowledged is True
                and isinstance(acknowledged_by, str) and acknowledged_by.strip() != ""
                and isinstance(date, str) and bool(_ISO_DATE.match(date)))
    return "complete" if complete else "partial"


def without_acknowledgement(manifest: dict) -> dict:
    """A deep copy with every D2 acknowledgment field set to None."""
    out = json.loads(json.dumps(manifest))
    for section, key in ACKNOWLEDGEMENT_FIELDS:
        if isinstance(out.get(section), dict):
            out[section][key] = None
    return out


def json_differences(a, b, location: str = "") -> list[str]:
    """Locations where two JSON values differ (keys, list lengths or leaf values)."""
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for key in sorted(set(a) | set(b)):
            if key not in a or key not in b:
                out.append(f"{location}/{key}")
            else:
                out += json_differences(a[key], b[key], f"{location}/{key}")
        return out
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [location or "/"]
        return [d for i, (x, y) in enumerate(zip(a, b)) for d in json_differences(x, y, f"{location}/{i}")]
    if type(a) is not type(b) or a != b:
        return [location or "/"]
    return []


def differences_outside_acknowledgement(frozen: dict, current: dict) -> list[str]:
    """Locations where ``current`` differs from ``frozen`` other than in the D2 acknowledgment fields."""
    return json_differences(without_acknowledgement(frozen), without_acknowledgement(current))


def _finite(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _frozen_decision_problems(decisions: dict) -> list[str]:
    problems: list[str] = []
    operations = pre_registered_configuration()["operations"]
    ks, r_grid = operations["fixed_k"], [float(r) for r in operations["review_cost_ratio_R"]]
    for key in ("selected_configurations", "champion", "champion_config_id", "challenger_config_id",
                "reliability_k_derived_edges", "bayes_thresholds_per_cost_ratio", "development_results_files"):
        problems += [f"unset field {loc}" for loc in _nulls(decisions.get(key), f"decisions/{key}")]
    # A None threshold is legitimate ("review none"); the per-row rule below checks it.
    if not isinstance(decisions.get("empirical_thresholds_per_cost_ratio"), dict):
        problems.append("unset field decisions/empirical_thresholds_per_cost_ratio")
    if problems:
        return problems
    selected = decisions["selected_configurations"]
    for family in MODEL_FAMILIES:
        entry = selected.get(family)
        if not (isinstance(entry, dict) and isinstance(entry.get("config_id"), str)
                and isinstance(entry.get("params"), dict) and isinstance(entry.get("effective_params"), dict)):
            problems.append(f"{family}: selected configuration needs config_id, params and effective_params")
    if problems:
        return problems
    champion = decisions["champion"]
    if champion not in MODEL_FAMILIES:
        return problems + [f"champion must be one of {MODEL_FAMILIES}"]
    challenger = next(f for f in MODEL_FAMILIES if f != champion)
    if decisions["champion_config_id"] != selected[champion]["config_id"]:
        problems.append("champion_config_id differs from the champion family's selected configuration")
    if decisions["challenger_config_id"] != selected[challenger]["config_id"]:
        problems.append("challenger_config_id differs from the challenger family's selected configuration")

    calibration = decisions.get("calibration", {})
    for family in MODEL_FAMILIES:
        c = calibration.get(family, {})
        if c.get("status") == "calibrated":
            if not (_finite(c.get("A")) and _finite(c.get("B")) and c["A"] > 0):
                problems.append(f"{family}: a calibrated model needs finite A > 0 and finite B")
        elif c.get("status") == "uncalibrated":
            if c.get("A") is not None or c.get("B") is not None:
                problems.append(f"{family}: an uncalibrated model has no A or B")
        else:
            problems.append(f"{family}: calibration status must be 'calibrated' or 'uncalibrated'")

    edges = decisions["reliability_k_derived_edges"]
    if edges.get("test") != TEST_K_EDGES_RULE:
        problems.append("reliability_k_derived_edges.test must state the label-free in-run rule (D3)")
    for family in MODEL_FAMILIES:
        rows = (edges.get("validation") or {}).get(family)
        if not isinstance(rows, list) or [r.get("k") for r in rows] != ks:
            problems.append(f"{family}: validation K-derived edges must cover K = {ks} in order")
            continue
        values = [r.get("score_at_k") for r in rows]
        if not all(_finite(v) for v in values) or any(b > a for a, b in zip(values, values[1:])):
            problems.append(f"{family}: validation K-derived edges must be finite and non-increasing in K")

    for family in MODEL_FAMILIES:
        rows = decisions["empirical_thresholds_per_cost_ratio"].get(family)
        if not isinstance(rows, list) or [r.get("R") for r in rows] != r_grid:
            problems.append(f"{family}: empirical thresholds must cover R = {r_grid} in order")
            continue
        for r in rows:
            t, none = r.get("threshold_decision_function"), r.get("review_none")
            if not ((none is True and t is None) or (none is False and _finite(t))):
                problems.append(f"{family}: R = {r.get('R')}: threshold must be finite, or None with review_none")
        bayes = decisions["bayes_thresholds_per_cost_ratio"].get(family)
        if calibration.get(family, {}).get("status") == "uncalibrated":
            if bayes != {"status": NOT_AVAILABLE_UNCALIBRATED}:
                problems.append(f"{family}: Bayes thresholds of an uncalibrated model must be 'not available'")
            continue
        if not isinstance(bayes, list) or [r.get("R") for r in bayes] != r_grid:
            problems.append(f"{family}: Bayes thresholds must cover R = {r_grid} in order")
            continue
        for r in bayes:
            if (r.get("probability_threshold") != 1.0 / r["R"]
                    or r.get("calibrated_logit_threshold") != bayes_logit_threshold(r["R"])):
                problems.append(f"{family}: R = {r['R']}: Bayes threshold differs from p* = 1/R")

    files = decisions["development_results_files"]
    if (not isinstance(files, list) or [f.get("path") for f in files] != [p for p, _ in PINNED_DEVELOPMENT_FILES]
            or any(not (isinstance(f.get("sha256"), str) and _SHA256.match(f["sha256"])) for f in files)):
        problems.append("development_results_files must pin every listed development file by SHA-256, in order")
    return problems


def validate_freeze_manifest(manifest: dict, require_acknowledgement: bool = False) -> list[str]:
    """Return a list of problems; an empty list means the manifest is valid for its status.

    A frozen manifest must have every step-9 field set and its acknowledgment
    fields either all empty (as committed at step 9) or all complete (after the
    step-10 commit). ``require_acknowledgement=True`` (the guarded test runner)
    also requires them complete.
    """
    problems: list[str] = []
    if not isinstance(manifest, dict):
        return ["manifest must be a JSON object"]
    missing = [k for k in FREEZE_TOP_LEVEL_KEYS if k not in manifest]
    extra = [k for k in manifest if k not in FREEZE_TOP_LEVEL_KEYS]
    problems += [f"missing key: {k}" for k in missing] + [f"unexpected key: {k}" for k in extra]
    if missing:
        return problems
    if manifest["manifest_type"] != FREEZE_MANIFEST_TYPE:
        problems.append("wrong manifest_type")
    if manifest["schema_version"] != FREEZE_SCHEMA_VERSION:
        problems.append("unsupported schema_version")
    if manifest["status"] not in FREEZE_STATUSES:
        problems.append(f"status must be one of {FREEZE_STATUSES}")
    if manifest["protocol"].get("revision") != 4:
        problems.append("protocol revision must be 4")
    if manifest["pre_registered_configuration"] != pre_registered_configuration():
        problems.append("pre_registered_configuration differs from src/models/phase5_settings.py")
    if manifest["conventions"] != conventions():
        problems.append("conventions differ from src/models/phase5b5_plan.py")
    if manifest["test_evaluation_plan"] != test_evaluation_plan():
        problems.append("test_evaluation_plan differs from src/models/phase5b5_plan.py")
    if manifest["dataset"].get("expected_sha256") != EXPECTED_SHA256:
        problems.append("dataset.expected_sha256 differs from the recorded fingerprint")
    if manifest["test_scope_acknowledgement"].get("statement") != TEST_SCOPE_STATEMENT:
        problems.append("test_scope_acknowledgement.statement differs from the Phase 3 test-scope statement")
    problems += [f"absolute path at {loc}" for loc in find_absolute_paths(manifest)]

    ack = acknowledgement_state(manifest)
    if ack == "partial":
        problems.append("acknowledgment fields are partly filled or malformed (all empty or all complete)")
    if manifest["status"] == "template":
        if ack != "empty":
            problems.append("a template carries no acknowledgment")
    if require_acknowledgement and ack != "complete":
        problems.append("the test-scope acknowledgment and approval (step 10) are missing")

    if manifest["status"] == "frozen":
        ack_paths = {f"{s}/{k}" for s, k in ACKNOWLEDGEMENT_FIELDS}
        for section in ("provenance", "environment", "dataset"):
            problems += [f"unset field {loc}" for loc in _nulls(manifest[section], section)
                         if loc not in ack_paths]
        provenance = manifest["provenance"]
        if provenance.get("git_dirty") is not False:
            problems.append("a frozen manifest must be built from a clean working tree (git_dirty false)")
        if provenance.get("git_commit") is not None and not _GIT_SHA.match(str(provenance["git_commit"])):
            problems.append("provenance.git_commit must be a full 40-character commit hash")
        if manifest["dataset"].get("observed_sha256") not in (None, EXPECTED_SHA256):
            problems.append("dataset.observed_sha256 does not match the expected fingerprint")
        problems += _frozen_decision_problems(manifest["validation_stage_decisions"])
    return problems

# ---------------------------------------------------------------------------
# Result files
# ---------------------------------------------------------------------------

def result_size_status(n_bytes: int) -> str:
    if n_bytes > RESULT_HARD_LIMIT_BYTES:
        return "over_hard_limit"
    if n_bytes > RESULT_TARGET_BYTES:
        return "over_target"
    return "ok"


def write_result_json(obj, path: Path, size_exception_reason: str | None = None) -> dict:
    """Write a result file under the storage policy.

    Strict JSON (NaN -> null), no absolute paths. Above the 5 MB target the
    write proceeds but returns ``over_target`` so the report can explain it.
    Above the 10 MB hard limit the write is refused unless an explicit
    ``size_exception_reason`` is given (it must then be stated in the report).
    """
    located = find_absolute_paths(obj)
    if located:
        raise ValueError(f"Result contains absolute paths at {located}.")
    text = dumps_strict(obj)
    n_bytes = len(text.encode("utf-8"))
    status = result_size_status(n_bytes)
    if status == "over_hard_limit" and not size_exception_reason:
        raise ValueError(f"Result is {n_bytes} bytes, above the {RESULT_HARD_LIMIT_BYTES}-byte hard limit.")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return {"path": path.name, "bytes": n_bytes, "status": status, "size_exception_reason": size_exception_reason}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="FraudGuard reproducibility manifests.")
    sub = parser.add_subparsers(dest="command", required=True)
    env = sub.add_parser("environment", help="Write the environment manifest.")
    env.add_argument("--output", type=Path, default=ENVIRONMENT_MANIFEST_PATH)
    tpl = sub.add_parser("template", help="Write the freeze-manifest template.")
    tpl.add_argument("--output", type=Path, default=FREEZE_TEMPLATE_PATH)
    size = sub.add_parser("check-size", help="Check result files against the size policy.")
    size.add_argument("paths", nargs="+", type=Path)
    args = parser.parse_args(argv)

    if args.command == "environment":
        manifest = environment_manifest()
        print(json.dumps(write_result_json(manifest, args.output)))
        print(f"dataset: {manifest['dataset']['status']}; git commit: {manifest['git']['commit']} "
              f"(dirty={manifest['git']['dirty']})")
        return 0
    if args.command == "template":
        template = freeze_manifest_template()
        problems = validate_freeze_manifest(template)
        if problems:
            print("\n".join(problems))
            return 1
        print(json.dumps(write_result_json(template, args.output)))
        return 0
    worst = 0
    for path in args.paths:
        n_bytes = path.stat().st_size
        status = result_size_status(n_bytes)
        worst = max(worst, {"ok": 0, "over_target": 1, "over_hard_limit": 2}[status])
        print(f"{status:<16} {n_bytes:>12,} bytes  {path.as_posix()}")
    return worst


if __name__ == "__main__":
    sys.exit(main())
