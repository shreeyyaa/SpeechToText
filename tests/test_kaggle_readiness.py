"""Pre-flight checks for the Kaggle full-training run (no GPU, no data needed).

Covers: notebook safety switches, Kaggle paths/config, the session time budget
and the code-build fingerprint. (Time-limit stop + resume: tests/test_training.py.)
"""

import ast
import json
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

NB = ROOT / "notebooks" / "kaggle_train.ipynb"


def code_cells():
    nb = json.loads(NB.read_text(encoding="utf-8"))
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def cell_with(text):
    hits = [c for c in code_cells() if text in c]
    assert hits, f"no notebook cell contains {text!r}"
    return hits[0]


# ---- notebook ---------------------------------------------------------------
def test_notebook_cells_are_valid_python():
    for src in code_cells():   # "!cmd" lines are shell escapes, not Python
        ast.parse("\n".join("pass" if l.lstrip().startswith("!") else l
                            for l in src.split("\n")))


def test_notebook_full_training_is_off():
    settings = code_cells()[0]
    assert "RUN_FULL_TRAINING = False" in settings
    assert 'RESUME_FROM = ""' in settings
    assert 'EPOCHS = "auto"' in settings                 # measured, never guessed
    assert 'TRAIN_CONFIG = "configs/train_kaggle_fast.yaml"' in settings
    full = cell_with("--epochs {epochs}")
    assert "if RUN_FULL_TRAINING:" in full and "{warm}" in full
    assert "epochs, warmup, why = choose_epochs(RUN_DIR, EPOCHS, ESTIMATE, TRAIN_CONFIG)" in full
    assert "--config {TRAIN_CONFIG}" in full and "--output-dir {RUN_DIR}" in full
    # resume files are copied BEFORE the epoch count is chosen (so it comes from last.pt)
    assert full.index("RESUME_FROM not found") < full.index("choose_epochs(")


def test_notebook_session_time_budget():
    settings = code_cells()[0]
    ns = {}
    exec(settings, ns)
    assert 0 < ns["SESSION_HOURS"] <= 11.0       # >= 1 h margin to Kaggle's 12 h
    assert "NOTEBOOK_START" in ns                  # clock starts in the first cell
    full = cell_with("budget_h")
    assert "--max-hours {budget_h}" in full and "SESSION_HOURS - used_h" in full
    assert "RESUME_FROM not found" in full         # a wrong resume path must not start fresh


def test_notebook_steps_use_latest_tools():
    assert "--warmup-steps 20" in cell_with("--output-dir /kaggle/working/runs/smoke")
    assert "diagnose_learning.py --device cuda" in cell_with("diagnose_learning.py")
    assert "BUILD_INFO.json" in cell_with("Code build")
    est = cell_with("estimate_time.py --config")
    assert "--target-hours {TARGET_TRAIN_HOURS}" in est and "--json {ESTIMATE}" in est
    assert 'EPOCHS == "auto" and not RESUMING' in est              # measured in the commit run
    assert "ESTIMATE.unlink(missing_ok=True)" in est                # no stale measurement
    assert "assert ESTIMATE.is_file()" in est


def test_notebook_checks_build_fingerprint():
    settings = code_cells()[0]
    assert 'EXPECTED_FINGERPRINT = "' in settings
    step1 = cell_with("BUILD_INFO.json")
    assert 'assert build["fingerprint"] == EXPECTED_FINGERPRINT' in step1
    # the step-1 check runs before anything else uses the code
    cells = code_cells()
    assert cells.index(step1) == 1


def gpu_marked_tests():
    """Node IDs of every test decorated with the 'no GPU (runs on Kaggle)' skip marker."""
    import re
    ids = []
    for f in sorted((ROOT / "tests").glob("test_*.py")):
        src = f.read_text(encoding="utf-8")
        for m in re.finditer(r"skipif\(not torch\.cuda\.is_available\(\)[^\n]*\n"
                             r"(?:@[^\n]*\n)*def (test_\w+)", src):
            ids.append(f"tests/{f.name}::{m.group(1)}")
    return ids


def test_training_run_gates_on_gpu_tests():
    gate = cell_with("GPU_TESTS = [")
    ns = {}
    exec(gate.split("if CHECKS:")[0], ns)                  # just the GPU_TESTS list
    marked = gpu_marked_tests()
    assert len(marked) >= 3
    assert sorted(ns["GPU_TESTS"]) == sorted(marked)      # every GPU test, nothing else
    # each test must individually report PASSED (a skip or failure blocks training)
    assert 'f"PASSED {t}" not in r.stdout' in gate and '"-rA"' in gate
    assert "assert r.returncode == 0 and not not_passed" in gate
    assert '"-k"' not in gate                              # no fuzzy name matching
    cells = code_cells()
    assert cells.index(gate) < cells.index(cell_with("--epochs {epochs}"))


def test_notebook_time_limit_follows_target():
    full = cell_with("budget_h")
    assert "min(SESSION_HOURS - used_h, TARGET_TRAIN_HOURS + 0.5)" in full
    ns = {}
    exec(code_cells()[0], ns)
    assert 1.0 <= ns["TARGET_TRAIN_HOURS"] <= 2.0 and ns["CHECKS"] is True


# ---- config and paths ---------------------------------------------------------
@pytest.fixture(scope="module")
def prep():
    """notebooks/kaggle_prepare_data.py as a module (it only defines paths at import)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "kaggle_prepare_data", ROOT / "notebooks" / "kaggle_prepare_data.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_kaggle_config_matches_data_prep(prep):
    from src.train import load_config
    cfg = load_config(ROOT / "configs" / "train_kaggle.yaml")   # unknown keys would raise
    d, t = cfg["data"], cfg["training"]
    man = prep.WORKING / "manifests"
    assert Path(d["train_manifest"]) == man / "train.csv"
    assert Path(d["val_manifest"]) == man / "val.csv"
    assert prep.TRAIN_SUBSET == "train-clean-100" and prep.VAL_SUBSET == "dev-clean"
    assert t["output_dir"].startswith("/kaggle/working/")      # saved as notebook output
    assert (ROOT / cfg["model_config"]).is_file()
    assert t["max_hours"] <= 11.0 and t["checkpoint_every_minutes"] <= 30
    assert d["limit_train"] is None and d["limit_val"] is None  # full data
    # ~100 h at <= 400 s per batch -> >= 900 steps/epoch; warmup must end in epoch 1-2
    assert t["warmup_steps"] <= 2 * (100 * 3600 / d["max_batch_seconds"])
    assert t["amp"] is True and t["early_stopping_patience"] >= 3


def test_fast_config(prep):
    """1-2 h T4 config: same model, training subset only, validation untouched."""
    from src.train import load_config
    full = load_config(ROOT / "configs" / "train_kaggle.yaml")
    cfg = load_config(ROOT / "configs" / "train_kaggle_fast.yaml")
    d, t = cfg["data"], cfg["training"]
    assert cfg["model_config"] == full["model_config"]             # same 3.37 M model
    assert d["train_manifest"] == full["data"]["train_manifest"]
    assert d["val_manifest"] == full["data"]["val_manifest"]        # all of dev-clean
    assert d["limit_val"] is None and d["limit_train"] is None
    assert 10 <= d["train_hours"] < 100 and d["subset_seed"] is not None
    assert t["output_dir"].startswith("/kaggle/working/")
    assert t["output_dir"] != full["training"]["output_dir"]         # no mixing of runs
    assert t["amp"] is True and t["max_hours"] <= 2.5 and t["checkpoint_every_minutes"] <= 15
    steps_per_epoch = d["train_hours"] * 3600 / d["max_batch_seconds"]
    assert t["warmup_steps"] <= 1.5 * steps_per_epoch                # warmup ends early


# ---- code build fingerprint ---------------------------------------------------
def test_package_contents_and_fingerprint(tmp_path):
    import package_for_kaggle as pk
    files = list(pk.files_to_pack())
    rel = {f.relative_to(ROOT).as_posix() for f in files}
    for need in ("notebooks/kaggle_train.ipynb", "scripts/diagnose_learning.py",
                 "scripts/train.py", "configs/train_kaggle.yaml", "src/train.py",
                 "configs/train_kaggle_fast.yaml", "scripts/estimate_time.py"):
        assert need in rel, need
    assert not any(r.endswith((".pt", ".flac", ".zip")) for r in rel)
    fp = pk.fingerprint(files)
    assert fp == pk.fingerprint(list(reversed(files)))             # order independent
    other = tmp_path / "x.py"
    other.write_bytes(b"x = 1\n")
    pk_root, pk.PROJECT_ROOT = pk.PROJECT_ROOT, tmp_path
    try:
        a = pk.fingerprint([other])
        other.write_bytes(b"x = 1\r\n")                            # CRLF -> same value
        b = pk.fingerprint([other])
        other.write_bytes(b"x = 2\n")
        c = pk.fingerprint([other])
    finally:
        pk.PROJECT_ROOT = pk_root
    assert a == b != c


def test_notebook_fingerprint_stamp(tmp_path):
    """The fingerprint written into the notebook must not change the fingerprint itself,
    but any other notebook change must."""
    import shutil
    import package_for_kaggle as pk
    nb = tmp_path / "notebooks" / "kaggle_train.ipynb"
    nb.parent.mkdir()
    shutil.copy(NB, nb)
    pk_root, pk.PROJECT_ROOT = pk.PROJECT_ROOT, tmp_path
    try:
        before = pk.fingerprint([nb])
        pk.stamp_notebook("0123456789abcdef", nb)
        assert 'EXPECTED_FINGERPRINT = \\"0123456789abcdef\\"' in nb.read_text(encoding="utf-8")
        assert pk.fingerprint([nb]) == before                         # stamp is not hashed
        assert not pk.stamp_notebook("0123456789abcdef", nb)          # idempotent
        nb.write_bytes(nb.read_bytes().replace(b"TARGET_TRAIN_HOURS = 1.5",
                                               b"TARGET_TRAIN_HOURS = 9.9"))
        assert pk.fingerprint([nb]) != before                         # real edits are hashed
    finally:
        pk.PROJECT_ROOT = pk_root
    ns = {}
    exec(code_cells()[0], ns)                                         # settings cell still valid
    assert isinstance(ns["EXPECTED_FINGERPRINT"], str)
