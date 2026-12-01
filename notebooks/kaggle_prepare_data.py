"""Phase 3 on Kaggle: get train-clean-100 + dev-clean and write manifests.

The 100-hour data never touches the laptop. In a Kaggle notebook (Internet ON
in the notebook settings, project code uploaded or cloned to /kaggle/working/SpeechToText):

    !python /kaggle/working/SpeechToText/notebooks/kaggle_prepare_data.py

Logic for each subset:
  1. If a dataset attached under /kaggle/input already contains the subset
     folder, use it in place (read-only is fine: LibriSpeech is already
     16 kHz mono FLAC, so nothing is copied).
  2. Otherwise download it from OpenSLR with download_librispeech.py into the
     local folder with the most free space (archive is deleted after extraction).

Output: /kaggle/working/manifests/{train,val,rejected}.csv + summary.json
"""

import shutil
import subprocess
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "scripts"))

from prepare_dataset import find_subset_dir  # noqa: E402

TRAIN_SUBSET = "train-clean-100"   # ~6.3 GB archive, ~6.3 GB extracted
VAL_SUBSET = "dev-clean"           # ~0.34 GB
KAGGLE_INPUT = Path("/kaggle/input")
WORKING = Path("/kaggle/working")
NEED_GB = 14                       # archive + extracted copy at peak


def download_root():
    """Pick a scratch folder for the raw audio.

    /kaggle/working is used only as a last resort: everything there is saved
    as notebook output (20 GB limit), and 6+ GB of raw audio does not belong there.
    """
    cands = [p for p in (Path("/kaggle/temp"), Path("/tmp")) if p.is_dir()
             and shutil.disk_usage(p).free / 1e9 >= NEED_GB]
    best = max(cands, key=lambda p: shutil.disk_usage(p).free) if cands else WORKING
    root = best / "librispeech_raw"
    root.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(root).free / 1e9
    print(f"Download folder: {root} ({free:.0f} GB free)")
    if free < NEED_GB:
        print(f"WARNING: less than {NEED_GB} GB free - download may fail")
    return root


def locate(subset, dl_root):
    """Return the folder that contains <subset> (attached dataset or download)."""
    if KAGGLE_INPUT.exists():
        try:
            d = find_subset_dir(KAGGLE_INPUT, subset, max_depth=5)
            print(f"Using attached Kaggle dataset for {subset}: {d}")
            return d.parent
        except FileNotFoundError:
            pass
    print(f"{subset} not attached - downloading from OpenSLR")
    subprocess.run([sys.executable, str(PROJECT / "scripts" / "download_librispeech.py"),
                    "--subset", subset, "--dest", str(dl_root), "--allow-large"],
                   check=True)
    return dl_root / "LibriSpeech"


def main():
    dl_root = download_root()
    train_root = locate(TRAIN_SUBSET, dl_root)
    val_root = locate(VAL_SUBSET, dl_root)

    # prepare_dataset.py takes one --root; link the val subset next to the
    # train subset when they live in different places.
    root = train_root
    if train_root.resolve() != val_root.resolve():
        root = WORKING / "librispeech_links"
        root.mkdir(exist_ok=True)
        for subset, src in ((TRAIN_SUBSET, train_root), (VAL_SUBSET, val_root)):
            link = root / subset
            if not link.exists():
                link.symlink_to(find_subset_dir(src, subset), target_is_directory=True)

    subprocess.run([sys.executable, str(PROJECT / "scripts" / "prepare_dataset.py"),
                    "--root", str(root), "--subsets", TRAIN_SUBSET,
                    "--val-subset", VAL_SUBSET,
                    "--val-max-dur", "40",      # validate on ALL of dev-clean (longest ~33 s)
                    "--processed-dir", str(WORKING / "processed"),
                    "--manifest-dir", str(WORKING / "manifests"),
                    "--workers", "8"], check=True)
    subprocess.run([sys.executable, str(PROJECT / "scripts" / "verify_dataset.py"),
                    "--manifest-dir", str(WORKING / "manifests")], check=True)


if __name__ == "__main__":
    main()
