"""Build cryptographic SHA-256 provenance manifest for PACE-SEI_final_synthesis."""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WS = ROOT.parent

PREM_ROOT = WS / "ideas" / "05a-cryo-stem-battery-sei"
CONNOR_ROOT = WS / "team_repos" / "connor" / "20261217_v1_CV-Mick-Hack-26_1ac580c"
MOHA_ROOT = WS / "team_repos" / "moha" / "20261217_v2_pace-sei-final-research_6aa0d48"

IGNORE_PREFIXES = (".git/", ".venv/", "results/", "data/train/", "data/held_out/")
IGNORE_NAMES = {".DS_Store", "PROVENANCE_MANIFEST.json"}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def candidate_sources(rel: str, name: str) -> list[tuple[str, Path]]:
    cands: list[tuple[str, Path]] = []
    # Prém paths
    cands.append(("prem_3e03384_working", PREM_ROOT / rel))
    # Connor paths
    cands.append(("connor_1ac580c", CONNOR_ROOT / rel))
    if rel.startswith("plugins/edmore/"):
        cands.append(("connor_1ac580c", CONNOR_ROOT / "scripts" / name))
    # Moha paths
    cands.append(("moha_6aa0d48", MOHA_ROOT / "research" / "moha" / "final_release" / rel))
    if rel.startswith("scripts/moha_audits/"):
        cands.append(("moha_6aa0d48", MOHA_ROOT / "research" / "moha" / "upstream_dose_gate" / "scripts" / name))
        cands.append(("moha_6aa0d48", MOHA_ROOT / "research" / "moha" / "final_release" / "scripts" / name))
    if rel.startswith("docs/moha_audit/crossed/"):
        cands.append(("moha_6aa0d48", MOHA_ROOT / "research" / "moha" / "final_release" / "docs" / "moha" / "final_audit" / "crossed" / name))
    elif rel.startswith("docs/moha_audit/"):
        cands.append(("moha_6aa0d48", MOHA_ROOT / "research" / "moha" / "final_release" / "docs" / "moha" / "final_audit" / name))
        cands.append(("moha_6aa0d48", MOHA_ROOT / "research" / "moha" / "upstream_dose_gate" / "docs" / "moha" / name))
    return cands


def main() -> int:
    entries: list[dict] = []
    counts: Counter[str] = Counter()

    for path in sorted(ROOT.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(ROOT).as_posix()
        if any(rel.startswith(pref) for pref in IGNORE_PREFIXES):
            continue
        if "__pycache__" in path.parts or path.name in IGNORE_NAMES or path.suffix == ".pyc":
            continue

        digest = sha256(path)
        origin = "synthesized_3way"
        matched_source = None
        for tag, cand in candidate_sources(rel, path.name):
            if cand.is_file() and sha256(cand) == digest:
                origin = tag
                matched_source = cand.relative_to(WS).as_posix()
                break

        counts[origin] += 1
        entries.append({
            "path": rel,
            "bytes": path.stat().st_size,
            "sha256": digest,
            "origin": origin,
            "matched_source": matched_source,
        })

    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "package_root": "PACE-SEI_final_synthesis",
        "source_commits": {
            "prem_main": "3e03384 (+ local signed-PCA8 & read_noise_e edits)",
            "connor_main": "1ac580ce0cb4c9cf9b90c9e7e334de1c9622f6f2",
            "moha_final_research": "6aa0d48fab9fdc5a16e9b0f4566ba16961e581",
            "moha_prior_acquisition": "3dc29d8accf3cd2a131a89871260472dc8b1c5c9",
            "temview_upstream": "24edba1afa176b804c26f479ba1a11b149ae435e",
        },
        "file_counts_by_origin": dict(counts),
        "total_files": len(entries),
        "files": entries,
    }
    out = ROOT / "docs" / "audit" / "PROVENANCE_MANIFEST.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Manifest written: {out} ({len(entries)} files): {dict(counts)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
