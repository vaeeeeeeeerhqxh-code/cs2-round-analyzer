"""Freeze a new Mirage collection and split before downloading or parsing demos."""

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/position_dataset_70")
    parser.add_argument("--new-demos", type=int, default=20)
    parser.add_argument("--holdout-demos", type=int, default=5)
    args = parser.parse_args()
    if not 0 < args.holdout_demos < args.new_demos:
        parser.error("Need both new training and held-out demos")
    old_sources = json.loads((ROOT / "data/position_dataset_50/demo_sources.json").read_text(encoding="utf-8"))
    previous = json.loads((ROOT / "data/position_dataset_50/position_demos.json").read_text(encoding="utf-8"))
    original = pd.read_parquet(ROOT / "data/cs2-round-states.parquet", columns=["demo_filename", "demo_sha256"])
    excluded_hashes = set(original.demo_sha256) | {p["sha256"] for p in previous}
    excluded_names = set(original.demo_filename) | {p["file"] for p in previous}
    excluded_names |= {p.get("original_filename", "") for p in old_sources["demos"]}
    catalogue = json.loads(args.candidates.read_text(encoding="utf-8"))
    eligible, seen = [], set()
    for item in catalogue:
        path = item["path"]
        name = Path(path).name
        digest = item.get("lfs", {}).get("oid")
        meta = item.get("meta", {})
        if (not name.endswith("-mirage.dem") or len(str(digest)) != 64
                or name in excluded_names or digest in excluded_hashes or digest in seen
                or int(meta.get("stars", 0)) < 4):
            continue
        seen.add(digest)
        match_id = int(meta["match_id"])
        filename = f"{match_id}__{name}"
        eligible.append({"match_id": match_id, "filename": filename, "original_filename": name,
            "source_path": path, "url": f"{old_sources['mirror_url']}/resolve/{old_sources['revision']}/{path}",
            "source": "Hugging Face mirror of HLTV demo (Chimera pipeline)",
            "expected_bytes": int(item["size"]), "expected_sha256": digest,
            "team1": meta.get("team1"), "team2": meta.get("team2"), "event": meta.get("event"),
            "match_stars": int(meta.get("stars", 0)),
            "hltv_url": f"https://www.hltv.org/matches/{match_id}/{meta.get('slug', '')}"})
    eligible.sort(key=lambda item: (-item["match_id"], item["source_path"]))
    if len(eligible) < args.new_demos:
        raise ValueError(f"Only {len(eligible)} unique eligible demos, need {args.new_demos}")
    selected = eligible[:args.new_demos]
    ranking = sorted(selected, key=lambda item: hashlib.sha256(str(item["match_id"]).encode()).hexdigest())
    holdout = {item["expected_sha256"] for item in ranking[:args.holdout_demos]}
    for item in selected:
        item["split"] = "holdout" if item["expected_sha256"] in holdout else "train"
        item["cohort"] = "fresh_holdout_70" if item["split"] == "holdout" else "expansion_70_train"
    protocol = {"schema_version": 1, "dataset": old_sources["dataset"], "revision": old_sources["revision"],
        "provenance_url": old_sources["provenance_url"], "mirror_url": old_sources["mirror_url"],
        "metadata_license": old_sources["metadata_license"], "license_note": old_sources["license_note"],
        "base_dataset": "data/position_dataset_50", "previous_collection_demo_count": len(previous),
        "target_demo_count": len(previous) + args.new_demos, "new_demo_count": args.new_demos,
        "selection": "Pinned local catalogue; Mirage matches with stars >=4; exclude original271 and existing50 by SHA256/original name; unique SHA; newest numeric match_id first; no labels or model predictions read. Match stars do not guarantee team tier.",
        "split_policy": "Before decoding: five selected demos with lexicographically smallest SHA256(str(match_id)) reserved as holdout; other fifteen train. Existing 41 train and 9 monitoring test unchanged.",
        "holdout_policy": "No fitting, preprocessing, CV, epoch selection or UI forecasts from these five demos before all selected models are frozen; evaluate only at the end.",
        "candidate_catalogue_sha256": hashlib.sha256(args.candidates.read_bytes()).hexdigest(),
        "eligible_candidates": len(eligible), "new_download_bytes": sum(p["expected_bytes"] for p in selected),
        "demos": selected}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / "demo_sources.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != protocol:
        raise ValueError("Existing frozen source selection differs")
    path.write_text(json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.output_dir / "source_candidates.json").write_bytes(args.candidates.read_bytes())
    print(json.dumps({"eligible": len(eligible), "selected": len(selected), "new_train": len(selected) - len(holdout),
                      "new_holdout": len(holdout), "download_GB": protocol["new_download_bytes"] / 1e9,
                      "matches": [{k: item[k] for k in ("filename", "split", "expected_bytes")} for item in selected]}, indent=2))


if __name__ == "__main__":
    main()
