"""Bounded offline source-label completion; no game launch or data replacement."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import copy
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import time

from soku_rl.rl.attack_roles import classify_attacks
from soku_rl.rl.attack_sequences import execution_chains
from soku_rl.rl.chain_label_completion import SCHEMA, complete_labels, require


ROOT = Path(__file__).resolve().parents[2]
PARENT_SCHEMA = "source_operation_native_receipts_action63_v3_1_exact_hold_union_strict_roles_v1"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    path = Path(path)
    raw = path.read_bytes()
    return json.loads(gzip.decompress(raw) if path.suffix == ".gz" else raw)


def write(path, value):
    raw = json.dumps(value, ensure_ascii=True, separators=(",", ":")).encode()
    if Path(path).suffix == ".gz":
        raw = gzip.compress(raw, compresslevel=1, mtime=0)
    with Path(path).open("xb") as stream:
        stream.write(raw)


def local(path):
    path = Path(path).resolve()
    require(path.is_relative_to(ROOT), "PATH_OUTSIDE_WORKSPACE")
    return path


def chain_counts(execution, labels, prefix):
    targets = {row["attack_root"] for row in labels if row.get("attack_root") is not None}
    counts = Counter()
    for chain in execution["chains"]:
        if len(chain["roots"]) < 2:
            continue
        present = sum(root in targets for root in chain["roots"])
        state = "complete" if present == len(chain["roots"]) else "partial" if present else "no_labels"
        counts[prefix + "_chains_" + state] += 1
    return counts


def one(case, parent, output):
    source = local(Path(parent) / case["labels"])
    game = case["game"]
    native = local(ROOT / game["artifact_root"] / game.get("index_file", "decisions.json.gz"))
    require(sha(source) == case["labels_sha256"] and sha(native) == game["index_sha256"], "INPUT_HASH_MISMATCH")
    shard, index = read(source), read(native)
    require(shard["schema"] == PARENT_SCHEMA and shard["game_id"] == index["game_id"] == case["game_id"],
            "SOURCE_IDENTITY_MISMATCH")
    execution = execution_chains(index)
    completion = complete_labels(shard, index, execution)
    result = copy.deepcopy(shard)
    result["labels"].extend(completion["additions"])
    result["labels"].sort(key=lambda row: (row["frame"], row["seat"]))
    roles = classify_attacks(index, result["labels"])
    result["role_annotations"] = roles
    result["execution_annotations"] = execution
    result["completion"] = completion
    result["schema"] = SCHEMA
    result["parent"] = dict(path=str(source.relative_to(ROOT)), sha256=case["labels_sha256"])
    result["status"] = "PASS_OFFLINE_CHAIN_LABEL_COMPLETION_NOT_NATIVE_FEATURE_EXPORT"
    for label in result["labels"]:
        if label.get("attack_root") is not None:
            label["strict_attack_role"] = roles["roots"][label["attack_root"]]
    for row in result["native_attacks"]:
        row["labeled"] = roles["roots"][row["decision_id"]]["action_label_known"]
        row["strict_attack_role"] = roles["roots"][row["decision_id"]]
    counts = Counter(valid_labels=len(result["labels"]), native_attacks=len(result["native_attacks"]))
    for label in result["labels"]:
        counts[label["group"]] += 1
        counts["command:" + label["command"]] += 1
    counts["labeled_native_attacks"] = counts["attack"]
    result["counts"] = dict(counts)
    name = case["labels"]
    destination = local(Path(output) / name)
    require(destination.parent == Path(output), "UNEXPECTED_SHARD_PATH")
    write(destination, result)
    restored = read(destination)
    old_rows = {(row["frame"], row["seat"]): row for row in restored["labels"]}
    require(len(old_rows) == len(restored["labels"]), "DUPLICATE_LABEL_POSITION")
    require(all(old_rows[row["frame"], row["seat"]] == row for row in shard["labels"]),
            "EXISTING_LABEL_CHANGED")
    require(restored["operations"] == shard["operations"], "ORIGINAL_OPERATION_LEDGER_CHANGED")
    require(restored["execution_annotations"] == execution, "EXECUTION_TOPOLOGY_CHANGED")
    require(sha(source) == case["labels_sha256"] and sha(native) == game["index_sha256"], "INPUT_CHANGED_DURING_COMPLETION")
    report = Counter(added_labels=len(completion["additions"]), remaining_labels=len(completion["remaining"]),
                     attack_labels=counts["attack"], movement_labels=counts["movement"])
    report.update(chain_counts(execution, shard["labels"], "before"))
    report.update(chain_counts(execution, restored["labels"], "after"))
    for row in completion["additions"]:
        report["added_command:" + row["command"]] += 1
        report["added_evidence:" + row["evidence"]] += 1
    for row in completion["remaining"]:
        report["remaining_native:" + str(row["native_action"])] += 1
        for reason in row["reasons"]:
            report["remaining_reason:" + reason] += 1
    return dict(game_id=case["game_id"], number=case["number"], split=case["split"],
        labels=name, labels_sha256=sha(destination), parent_labels_sha256=case["labels_sha256"],
        counts=dict(counts), completion_counts=dict(report), game=game)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=3, choices=range(1, 5))
    args = parser.parse_args()
    dataset, output = local(args.dataset), local(args.output)
    require(output.is_relative_to(ROOT / "rl/runs") and not (output / "dataset.json").exists(), "FRESH_RUN_REQUIRED")
    if not output.exists():
        output.mkdir(parents=True)
    parent = read(dataset)
    require(parent["schema"] == PARENT_SCHEMA and len(parent["games"]) == 720, "EXPECTED_STRICT720_DATASET")
    parent_sha = sha(dataset)
    sources = [Path(__file__), ROOT / "rl/src/soku_rl/rl/chain_label_completion.py",
               ROOT / "rl/tests/test_chain_label_completion.py"]
    bindings = {str(path.relative_to(ROOT)): sha(path) for path in sources}
    for path in sources:
        target = output / ("source-" + path.name)
        require(not target.exists(), "PRESERVE_SOURCE_SNAPSHOT")
        shutil.copyfile(path, target)
    write(output / "identity.json", dict(parent=str(dataset.relative_to(ROOT)), parent_sha256=parent_sha,
          sources=bindings, workers=args.workers, replay=False, training=False, fallback=False, new_masks=False))
    started = time.perf_counter()
    cases = []
    try:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(one, case, dataset.parent, output) for case in parent["games"]]
            try:
                for future in as_completed(futures):
                    cases.append(future.result())
                    if len(cases) % 60 == 0:
                        print(json.dumps(dict(games=len(cases), seconds=time.perf_counter() - started)), flush=True)
            except Exception:
                for pending in futures:
                    pending.cancel()
                raise
        totals, counts = Counter(), Counter()
        for case in cases:
            totals.update(case["completion_counts"])
            counts.update(case["counts"])
        require(totals["added_labels"] + totals["remaining_labels"] == 9759 and
                totals["attack_labels"] == 167092 + totals["added_labels"], "FINAL_LABEL_CONSERVATION_FAILED")
        require(totals["before_chains_complete"] == 32439 and totals["before_chains_partial"] == 7755 and
                totals["before_chains_no_labels"] == 19, "BASELINE_CHAIN_COUNTS_CHANGED")
        require(sum(totals["after_chains_" + state] for state in ("complete", "partial", "no_labels")) == 40213,
                "CHAIN_PARTITION_CHANGED")
        require(sha(dataset) == parent_sha, "PARENT_DATASET_CHANGED")
        require(all(sha(ROOT / path) == value for path, value in bindings.items()), "CODE_CHANGED_DURING_RUN")
        write(output / "dataset.json", dict(schema=SCHEMA, status="PASS_LABEL_COMPLETION_NOT_FEATURE_EXPORT",
            games=sorted(cases, key=lambda row: row["number"]), counts=dict(counts),
            parent=str(dataset.relative_to(ROOT)), parent_sha256=parent_sha,
            fallback=False, new_masks=False, training="NOT_RUN"))
        report = dict(status="PASS", games=len(cases), seconds=time.perf_counter() - started,
            counts=dict(totals), dataset_sha256=sha(output / "dataset.json"),
            original_data_unchanged=True, original_labels_unchanged=True, source_operations_unchanged=True,
            replay=False, training=False, fallback=False, new_masks=False)
        write(output / "acceptance.json", report)
        print(json.dumps(report, indent=2), flush=True)
    except Exception as error:
        write(output / "failure.json", dict(status="FAIL", completed=len(cases), error=repr(error)))
        raise


if __name__ == "__main__":
    main()
