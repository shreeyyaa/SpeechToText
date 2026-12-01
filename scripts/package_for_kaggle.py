"""Zip the project code (no data, no checkpoints) for upload as a Kaggle Dataset.

    .\\.venv\\Scripts\\python.exe scripts\\package_for_kaggle.py
    -> dist/speechtotext_code.zip   (upload at kaggle.com/datasets -> New Dataset)

The zip contains a single top folder SpeechToText/ with src/, scripts/,
configs/, notebooks/, tests/, requirements.txt and README.md, plus
BUILD_INFO.json (build time + a fingerprint of all packed files).

The fingerprint is also written into notebooks/kaggle_train.ipynb
(EXPECTED_FINGERPRINT). Notebook step 1 stops if the imported notebook and the
uploaded code zip are not the same build. The value itself is left out of the
hash (otherwise writing it would change it).
"""

import hashlib
import json
import re
import sys
import time
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INCLUDE = ["src", "scripts", "configs", "notebooks", "tests", "requirements.txt", "README.md"]
SKIP_DIRS = {"__pycache__", ".ipynb_checkpoints", ".pytest_cache"}
SKIP_SUFFIXES = {".pyc", ".pt", ".pth", ".flac", ".wav", ".zip"}
NOTEBOOK = PROJECT_ROOT / "notebooks" / "kaggle_train.ipynb"
# EXPECTED_FINGERPRINT = "..." (plain or JSON-escaped quotes inside the .ipynb)
EXPECTED_RE = re.compile(rb'(EXPECTED_FINGERPRINT = \\?")[0-9a-f]*(\\?")')


def normalized(data):
    """File bytes as hashed: LF line endings, embedded fingerprint value blanked."""
    return EXPECTED_RE.sub(rb"\1\2", data.replace(bytes([13, 10]), bytes([10])))


def stamp_notebook(fp, path=None):
    """Write the fingerprint into the notebook's settings cell. True if it changed."""
    path = path or NOTEBOOK
    data = path.read_bytes()
    new, n = EXPECTED_RE.subn(lambda m: m.group(1) + fp.encode() + m.group(2), data)
    if n != 1:
        sys.exit(f"ERROR: expected one EXPECTED_FINGERPRINT line in {path}, found {n}")
    if new != data:
        path.write_bytes(new)
    return new != data


def files_to_pack():
    for name in INCLUDE:
        p = PROJECT_ROOT / name
        if p.is_file():
            yield p
            continue
        for f in sorted(p.rglob("*")):
            if f.is_file() and not (set(f.relative_to(PROJECT_ROOT).parts) & SKIP_DIRS) \
                    and f.suffix not in SKIP_SUFFIXES:
                yield f


def fingerprint(files):
    """sha256 over (relative path, contents) of every packed file - same code, same value.
    Line endings are normalised so a Windows checkout gives the same value."""
    h = hashlib.sha256()
    for f in sorted(files, key=lambda f: f.relative_to(PROJECT_ROOT).as_posix()):
        h.update(f.relative_to(PROJECT_ROOT).as_posix().encode() + bytes(1))
        h.update(normalized(f.read_bytes()) + bytes(1))
    return h.hexdigest()[:16]


def main():
    out = PROJECT_ROOT / "dist" / "speechtotext_code.zip"
    out.parent.mkdir(exist_ok=True)
    files = list(files_to_pack())
    fp = fingerprint(files)
    stamp_notebook(fp)                       # notebook carries the build it belongs to
    assert fingerprint(files) == fp          # stamping does not change the fingerprint
    info = {"fingerprint": fp, "files": len(files),
            "built": time.strftime("%Y-%m-%d %H:%M:%S")}
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(f, Path("SpeechToText") / f.relative_to(PROJECT_ROOT))
        z.writestr("SpeechToText/BUILD_INFO.json", json.dumps(info, indent=2))
    # sanity: the files the notebook needs are inside
    names = set(zipfile.ZipFile(out).namelist())
    for need in ("SpeechToText/configs/model_small.yaml", "SpeechToText/scripts/train.py",
                 "SpeechToText/notebooks/kaggle_prepare_data.py", "SpeechToText/src/model.py"):
        if need not in names:
            sys.exit(f"ERROR: {need} missing from zip")
    print(f"{out}  ({len(files)} files, {out.stat().st_size / 1024:.0f} KB)")
    print(f"fingerprint {info['fingerprint']}  built {info['built']}  "
          "(written into the notebook; step 1 checks it on Kaggle)")


if __name__ == "__main__":
    main()
