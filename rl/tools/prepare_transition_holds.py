"""Attach actual sustained movement/guard inputs to existing transition nodes."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import re
import time
import traceback

from sokurl_platform.command_input import DIRECTIONS, BUTTONS
from soku_rl.rl.source_stream import SourceChunkReader, atomic_json
from soku_rl.rl.settlement_labels import check_file, read_json, sha256

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "rl/runs/transition-bc-labels-20261105"
DATASET = ROOT / "rl/runs/settlement-labels720-20261027/dataset.json"
SCHEMA = "factual_transition_input_maintenance_v1"


def build(game, entry):
    path = BASE / game["path"]
    check_file(path, game["sha256"])
    data = read_json(path)
    manifest = ROOT / entry["game"]["source_manifest"]
    source = SourceChunkReader(manifest.parent, expected_sha256=entry["game"]["source_sha256"])
    spans = []
    counts = Counter()
    ordered = sorted(data["nodes"], key=lambda n: (n["frame"], n["seat"]))
    next_frames = {}
    for seat in (0, 1):
        nodes = [n for n in ordered if n["seat"] == seat]
        for i, node in enumerate(nodes):
            next_frames[node["id"]] = nodes[i + 1]["frame"] if i + 1 < len(nodes) else source.manifest["frames"]
    for node in ordered:
        if node["category"] not in ("defense", "movement"):
            continue
        counts["source_" + node["category"]] += 1
        if len(node["acceptable_commands"]) != 1:
            counts["original_multi_target_preserved_without_hold_extension"] += 1
            continue
        command = node["acceptable_commands"][0]
        match = re.fullmatch(r"([1-9])(move|D)", command)
        if match is None:
            counts["original_multistage_motion_preserved_without_hold_extension"] += 1
            continue
        seat, start = node["seat"], node["frame"]
        record = source.row(start)["record"]
        state = record["states"][seat]
        face, segment = state["facing"], state["segment"]
        horizontal, vertical = DIRECTIONS[int(match[1])]
        expected = [horizontal * face, vertical, 0, 0, 0, 0, 0, 0]
        if match[2] == "D":
            expected[BUTTONS["D"]] = 1
        if tuple(record["consumed"][seat]) != tuple(expected) or not record["proposal_consumed"][seat]:
            counts["original_event_preserved_without_matching_constant_input"] += 1
            continue
        stop = next_frames[node["id"]]
        end = start
        while end < stop:
            current = source.row(end)["record"]
            observed = current["states"][seat]
            if (observed["segment"] != segment or observed["facing"] != face
                    or tuple(current["consumed"][seat]) != tuple(expected)
                    or not current["proposal_consumed"][seat]):
                break
            end += 1
        span = dict(id=node["id"] + ":hold", source_node=node["id"], category=node["category"],
            seat=seat, start_frame=start, end_frame_exclusive=end,
            action=node["acceptable_actions"][0], command=command,
            consumed_keys=expected, facing=face,
            maintenance_start_frame=start + 1,
            maintenance_frames=max(0, end - start - 1),
            meaning="Maintain the source-proven input; not a new tactical decision")
        spans.append(span)
        counts["span_" + node["category"]] += 1
        counts["maintenance_frames_" + node["category"]] += span["maintenance_frames"]
    source.verify_unchanged()
    return dict(schema=SCHEMA, game_id=entry["game_id"], split=entry["split"], counts=counts,
        parent=str(path), parent_sha256=game["sha256"],
        source_manifest=str(manifest), source_manifest_sha256=entry["game"]["source_sha256"],
        source_chunks=source.touched, spans=spans,
        rules="No neutral defaults, no attack-animation relabels. Stop at input/face/segment change or next real choice.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    out = args.output.resolve()
    if not out.is_relative_to(ROOT / "rl/runs") or out.exists():
        raise ValueError("Fresh project-local output required")
    out.mkdir()
    base = read_json(BASE / "report.json")
    if base["status"] != "PASS" or len(base["games"]) != 643:
        raise ValueError("Complete transition corpus required")
    entries = {e["game_id"]: e for e in read_json(DATASET)["games"]
               if e["split"] in ("train", "validation")}
    games = base["games"][:3] if args.pilot else base["games"]
    report = dict(status="RUNNING", schema=SCHEMA, started=time.time(), games=[],
        target_games=len(games), base_report_sha256=sha256(BASE / "report.json"),
        script_sha256=sha256(Path(__file__)), counts={}, sealed_test_read=False, model_updates=0)
    totals = defaultdict(Counter)
    try:
        for game in games:
            data = build(game, entries[game["game_id"]])
            path = out / (game["game_id"] + ".json.gz")
            with gzip.open(path, "wt") as stream:
                json.dump(data, stream)
            totals[data["split"]].update(data["counts"])
            report["games"].append(dict(game_id=data["game_id"], split=data["split"],
                path=path.name, sha256=sha256(path)))
            report["counts"] = {k: dict(v) for k, v in totals.items()}
            atomic_json(out / "report.json", report)
        report.update(status="PASS", finished=time.time())
    except BaseException as error:
        report.update(status="FAIL", error=repr(error), traceback=traceback.format_exc())
        raise
    finally:
        atomic_json(out / "report.json", report)
    print(report["counts"], flush=True)


if __name__ == "__main__":
    main()
