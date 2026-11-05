"""Link existing first-stage choices into factual temporal interaction spans.

No new gameplay labels, hypothetical correct actions, or time-gap Combo rules.
Native outcomes verify chronology and remain outside policy observations.
"""
import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import time
import traceback

import numpy as np

from soku_rl.rl.source_stream import atomic_json
from soku_rl.rl.settlement_labels import check_file, read_json, sha256

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "rl/runs/settlement-labels720-20261027/dataset.json"
SUPPLEMENT = ROOT / "rl/runs/defense-credit-labels-20261105/corpus"
PREPARED = ROOT / "rl/runs/action-state-bc-20261103/prepared"
SCHEMA = "factual_choice_transition_segments_v1"
KINDS = {
    ("movement", "attack"): "movement_to_attack",
    ("movement", "defense"): "movement_to_defense",
    ("defense", "attack"): "defense_to_attack",
    ("attack", "movement"): "attack_to_movement",
}


def build(entry, supplement, sidecar):
    game = entry["game_id"]
    source = DATASET.parent / entry["labels"]
    check_file(source, entry["labels_sha256"])
    shard = read_json(source)
    check_file(Path(entry["native_settlement"]), entry["native_settlement_sha256"])
    ledger = read_json(entry["native_settlement"])
    extra = read_json(supplement)
    record_file = PREPARED / sidecar["sidecar"]
    check_file(record_file, sidecar["sha256"])
    with np.load(record_file) as archive:
        records = archive["records"]
    if (records.shape != (2, shard["frames"], 10) or extra["game_id"] != game
            or extra["labels_sha256"] != entry["labels_sha256"]
            or extra["settlement_sha256"] != entry["native_settlement_sha256"]):
        raise ValueError("First-stage source alignment mismatch")
    nodes = {}
    for index, label in enumerate(shard["labels"]):
        seat, frame = label["seat"], label["frame"]
        key = (seat, frame)
        if key in nodes:
            raise ValueError("Multiple original targets at one frame")
        attack = label["group"] == "attack"
        nodes[key] = dict(id=f"{game}:s{seat}:f{frame}", seat=seat, frame=frame,
            phase=frame % 4, phase_index=frame // 4,
            category="attack" if attack else "movement",
            acceptable_actions=label["acceptable_actions"],
            acceptable_commands=label["acceptable_commands"],
            original_label_index=index, supplement_index=None,
            current_facts=records[seat, frame].tolist(),
            native_activation_frame=label.get("native_activation_frame"),
            native_attack_root=label["attack_root"],
            execution=label["attack_context"]["execution"] if attack else None,
            native_damage_combo_roles=label["attack_context"]["damage_combo_roles"] if attack else [],
            native_hit_memberships=label["attack_context"]["hit_memberships"] if attack else [])
    for index, label in enumerate(extra["defense"]):
        seat, frame = label["seat"], label["frame"]
        key = (seat, frame)
        if key in nodes:
            if label["action"] not in nodes[key]["acceptable_actions"] or not label["already_labelled"]:
                raise ValueError("Defense overlaps another choice")
            node = nodes[key]
        else:
            if label["already_labelled"]:
                raise ValueError("Existing defense label missing")
            node = dict(id=f"{game}:s{seat}:f{frame}", seat=seat, frame=frame,
                phase=frame % 4, phase_index=frame // 4,
                acceptable_actions=[label["action"]], acceptable_commands=[label["command"]],
                original_label_index=None, native_activation_frame=None,
                native_attack_root=None, execution=None, native_damage_combo_roles=[],
                native_hit_memberships=[], current_facts=records[seat, frame].tolist())
            nodes[key] = node
        node.update(category="defense", supplement_index=index, confirmed_block=label["block"])
    counters = defaultdict(list)
    for evidence in extra["counter_evidence"]:
        counters[(evidence["seat"], evidence["frame"])].append(evidence)
    for key, node in nodes.items():
        node["counter_outcomes"] = counters[key]
    hits = []
    contacts = defaultdict(list)
    for chain in ledger["chains"]:
        for hit in chain["hits"]:
            segment, frame, order, attacker = hit["event"]
            if attacker != chain["attacker_seat"]:
                raise ValueError("Native chain owner mismatch")
            event = dict(frame=frame, seat=attacker, defender=1 - attacker, kind="HIT",
                hp_damage=hit["hp_damage"], native_event=hit["event"],
                native_chain_id=chain["chain_id"], native_hit_ordinal=hit["hit_ordinal"],
                native_attack_instance=hit["attack_instance"])
            hits.append(event)
            contacts[(segment, attacker, hit["attack_instance"])].append(event)
    for block in ledger["blocks"]:
        segment, frame, order, attacker = block["event"]
        contacts[(segment, attacker, block["attack_instance"])].append(
            dict(frame=frame, kind="BLOCK", native_event=block["event"]))
    runs = []
    transitions = []
    counts = Counter()
    for seat in (0, 1):
        ordered = sorted((node for key, node in nodes.items() if key[0] == seat), key=lambda n: n["frame"])
        seat_runs = []
        for node in ordered:
            counts["node:" + node["category"]] += 1
            if not seat_runs or seat_runs[-1]["category"] != node["category"]:
                seat_runs.append(dict(id=f"{game}:s{seat}:r{len(seat_runs)}",
                    seat=seat, category=node["category"], nodes=[]))
            seat_runs[-1]["nodes"].append(node)
        incoming = sorted((h for h in hits if h["defender"] == seat), key=lambda h: h["frame"])
        incoming_frames = [h["frame"] for h in incoming]
        for run in seat_runs:
            run["start_frame"] = run["nodes"][0]["frame"]
            run["last_decision_frame"] = run["nodes"][-1]["frame"]
        for index, (left, right) in enumerate(zip(seat_runs, seat_runs[1:])):
            kind = KINDS.get((left["category"], right["category"]))
            if kind is None:
                counts["other_boundary:" + left["category"] + "_to_" + right["category"]] += 1
                continue
            before = left["nodes"][-1]
            after = right["nodes"][0]
            target_frame = after["frame"]
            start = left["start_frame"]
            end = (seat_runs[index + 2]["start_frame"] if index + 2 < len(seat_runs)
                   else shard["frames"])
            lo = bisect_right(incoming_frames, before["frame"])
            hi = bisect_right(incoming_frames, target_frame)
            interruption = incoming[lo:hi]
            feedback = []
            for node in left["nodes"]:
                root = node["native_attack_root"]
                if root is None:
                    continue
                token = tuple(shard["attacks"][root]["token"])
                observed = [e for e in contacts[token] if e["frame"] <= target_frame]
                feedback.append(dict(node=node["id"], root=root,
                    contacts_observed_before_target=observed))
            confirmation = None
            if left["category"] == "defense":
                confirmation = before["confirmed_block"][1] <= target_frame
            activated = None
            if left["category"] == "attack":
                activated = before["native_activation_frame"] <= target_frame
            transition = dict(id=f"{game}:s{seat}:t{len(transitions)}", kind=kind,
                source_run=left["id"], target_run=right["id"], seat=seat,
                start_frame=start, target_start_frame=target_frame, end_frame_exclusive=end,
                source_last_node=before["id"], target_first_node=after["id"],
                source_phase=before["phase"], target_phase=after["phase"],
                same_boundary_phase=before["phase"] == after["phase"],
                received_hits_between_decisions=interruption,
                confirmed_defense_before_attack=confirmation,
                attack_activated_before_movement=activated,
                source_attack_feedback_before_target=feedback,
                input_prefix="Complete original episode prefix required for recurrent burn-in",
                supervision="Original node actions only, observed at their original frame/phase")
            transitions.append(transition)
            counts["transition:" + kind] += 1
            counts["same_phase_boundary" if transition["same_boundary_phase"] else "cross_phase_boundary"] += 1
            counts["boundary_with_received_hit"] += bool(interruption)
            if confirmation is False:
                counts["defense_not_yet_confirmed_at_attack"] += 1
            if activated is False:
                counts["movement_selected_before_attack_activation"] += 1
        runs.extend(seat_runs)
    if sum(counts["node:" + c] for c in ("attack", "defense", "movement")) != len(nodes):
        raise ValueError("Node coverage mismatch")
    counts["runs"] = len(runs)
    counts["transitions"] = len(transitions)
    return dict(schema=SCHEMA, game_id=game, split=entry["split"], counts=dict(counts),
        sources=dict(original_labels=str(source), original_labels_sha256=entry["labels_sha256"],
            supplement=str(supplement), supplement_sha256=sha256(supplement),
            native_ledger=entry["native_settlement"], native_ledger_sha256=entry["native_settlement_sha256"],
            features=extra["feature"], factual_records=str(record_file),
            factual_records_sha256=sidecar["sha256"]),
        nodes=sorted(nodes.values(), key=lambda n: (n["seat"], n["frame"])),
        runs=[dict(run, nodes=[n["id"] for n in run["nodes"]]) for run in runs],
        transitions=transitions)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    out = args.output.resolve()
    if not out.is_relative_to(ROOT / "rl/runs") or out.exists():
        raise ValueError("Fresh project-local output required")
    out.mkdir()
    report = dict(schema=SCHEMA, status="PREPARING", started=time.time(),
        games=[], counts={}, sealed_test_read=False, new_training=False,
        semantics="Chronological source choices linked with native facts; not proof of causal tactical purpose",
        recurrent_timing="Original 4F phase streams retained; never silently interleave phases as 1F LSTM steps",
        outcomes="Contact and Counter metadata never enter policy observations",
        grouping="Maximal category runs; no time threshold defines Combo or a successful transition")
    atomic_json(out / "report.json", report)
    try:
        entries = [e for e in read_json(DATASET)["games"] if e["split"] in ("train", "validation")]
        supplement_report = read_json(SUPPLEMENT / "report.json")
        sidecars = {g["game_id"]: g for g in read_json(PREPARED / "report.json")["games"]}
        extras = {Path(f["path"]).stem: f for f in supplement_report["files"]}
        if len(entries) != 643 or supplement_report["status"] != "PASS" or len(extras) != 643:
            raise ValueError("Incomplete first-stage sources")
        if args.pilot:
            entries = entries[:3]
        report.update(status="RUNNING", target_games=len(entries),
            dataset_sha256=sha256(DATASET), supplement_report_sha256=sha256(SUPPLEMENT / "report.json"),
            script_sha256=sha256(Path(__file__)))
        shutil.copyfile(Path(__file__), out / "prepare-source.py")
        totals = defaultdict(Counter)
        for entry in entries:
            extra = extras[entry["game_id"]]
            path = SUPPLEMENT / extra["path"]
            check_file(path, extra["sha256"])
            data = build(entry, path, sidecars[entry["game_id"]])
            destination = out / (entry["game_id"] + ".json.gz")
            with gzip.open(destination, "wt", encoding="utf-8") as stream:
                json.dump(data, stream)
            totals[entry["split"]].update(data["counts"])
            report["games"].append(dict(game_id=entry["game_id"], split=entry["split"],
                path=destination.name, sha256=sha256(destination), counts=data["counts"]))
            report["counts"] = {split: dict(values) for split, values in totals.items()}
            atomic_json(out / "report.json", report)
        if not args.pilot:
            if (totals["train"]["node:attack"], totals["train"]["node:defense"],
                    totals["train"]["node:movement"]) != (138978, 28664, 41979):
                raise ValueError("First-stage training targets lost or duplicated")
            if (totals["validation"]["node:attack"], totals["validation"]["node:defense"],
                    totals["validation"]["node:movement"]) != (18300, 3820, 5548):
                raise ValueError("First-stage validation targets lost or duplicated")
        report.update(status="PASS", finished=time.time())
    except BaseException as error:
        report.update(status="FAIL", error=repr(error), traceback=traceback.format_exc())
        raise
    finally:
        atomic_json(out / "report.json", report)
    print(report["counts"], flush=True)


if __name__ == "__main__":
    main()
