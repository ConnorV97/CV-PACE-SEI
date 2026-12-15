#!/usr/bin/env python3
"""Selectively download Idea 05A cryo-SEI .dm4 cubes from STEM-Bank-26.

Uses direct HTTPS against Hugging Face bucket ``/resolve/`` URLs (bypassing
``hf-xet`` which can fail with ``xet-read-token`` middleware errors).
"""

from __future__ import annotations

import argparse
import shutil
import sys
import urllib.parse
import urllib.request
from pathlib import Path

BUCKET_RESOLVE_BASE = "https://huggingface.co/buckets/ghollyer/STEM-Bank-26/resolve/"

SMOKE_FILES: list[tuple[str, str, int]] = [
    (
        "id945_cryo_1M_LiTFSI_damage_30nm_EELS_HL.dm4",
        "data/22_11_04 10_27 sample cryo LITFSI 3hours revisiting/"
        "1M LITFSI vitirifcaiton/damage study/focus new area 0.02 6c 2cn 20K mag_30nm/"
        "EELS Spectrum Image (high-loss).dm4",
        6_780_000,
    ),
    (
        "id1385_cryo_4M_LiFSI_CKedge_EELS_HL.dm4",
        "data/24_02_27_4MLiFSI_old_newshuttle/9C/"
        "CKedge_9C_40um_20nmstepsize_10ms/EELS Spectrum Image (high-loss).dm4",
        13_750_000,
    ),
]

EXTRA_SESSION_FILES: list[tuple[str, str, int]] = [
    (
        "id936_cryo_FIB_1M_LiTFSI_CKedge_EELS_HL.dm4",
        "data/22_10_27 CRYO fib LItfsi 3HOURS/Region 3/"
        "C K edge 2cm 4C 0.02pixel time GIF/EELS Spectrum Image (high-loss).dm4",
        4_160_000,
    ),
    (
        "id964_cryo_1M_LiTFSI_add_electrolyte_CKedge_EELS_HL.dm4",
        "data/22_11_16 Jun cryo TEM 1M LITFSI addition of electrolyte/thin/"
        "electrolyte C K edge_3 0.02 20ms 025eV/EELS Spectrum Image (high-loss).dm4",
        17_180_000,
    ),
    (
        "id1422_cryo_Bisalt_SEI_CKedge_EELS_HL.dm4",
        "data/24_03_24_Bisalt_SEI_OWBS1_top_SEI EELS/Bottom/"
        "9C_10nm_Cl22_CKedge_20ms/SI data (29)/EELS Spectrum Image (high-loss).dm4",
        11_490_000,
    ),
]


def _resolve_url(remote_path: str) -> str:
    encoded = "/".join(urllib.parse.quote(part, safe="") for part in remote_path.split("/"))
    return BUCKET_RESOLVE_BASE + encoded


def download_file(url: str, dest: Path, timeout: int = 120) -> int:
    """Stream a single remote file atomically to ``dest`` and return byte count."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "mic-hackathon-3-smoke-downloader/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp, open(tmp_path, "wb") as fh:
            shutil.copyfileobj(resp, fh, length=1024 * 256)
        tmp_path.replace(dest)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return dest.stat().st_size


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download Idea 05A cryo-SEI .dm4 cubes from STEM-Bank-26."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data",
        help="Destination directory for downloaded .dm4 files (default: ./data).",
    )
    parser.add_argument(
        "--all-sessions",
        action="store_true",
        help="Download all 5 cryo-SEI sessions (IDs 936, 945, 964, 1385, 1422; ~53 MB total) instead of just the 2 smoke cubes.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download files even if they already exist and are non-empty.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=120,
        help="HTTP timeout in seconds per file (default: 120).",
    )
    args = parser.parse_args()

    out_dir = args.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    targets = list(SMOKE_FILES) + (EXTRA_SESSION_FILES if args.all_sessions else [])
    for local_name, remote_path, approx_bytes in targets:
        dest = out_dir / local_name
        if dest.exists() and dest.stat().st_size > 0 and not args.force:
            size_mb = dest.stat().st_size / 1e6
            print(f"skip {local_name} (already present: {size_mb:.2f} MB at {dest})")
            continue

        url = _resolve_url(remote_path)
        print(f"pull {local_name} (~{approx_bytes / 1e6:.2f} MB) ...")
        n_bytes = download_file(url, dest, timeout=args.timeout)
        print(f"ok   {local_name} ({n_bytes / 1e6:.2f} MB) -> {dest}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
