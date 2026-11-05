"""Create an immutable, hash-bound attack-role dataset from existing captures."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import time

from soku_rl.rl.attack_roles import ROLE_SCHEMA, checked_role, classify_attacks, require


ROOT = Path(__file__).resolve().parents[2]
SOURCE_SCHEMA = "source_operation_native_receipts_action63_v3_1_exact_hold_union"
DATASET_SCHEMA = SOURCE_SCHEMA + "_strict_roles_v1"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    path = Path(path)
    raw = path.read_bytes()
    return json.loads(gzip.decompress(raw) if path.suffix == ".gz" else raw)


def write(path, value):
    raw = json.dumps(value, ensure_ascii=True, separators=(",", ":")).encode("utf-8")
    path = Path(path)
    if path.suffix == ".gz":
        raw = gzip.compress(raw, compresslevel=1, mtime=0)
    with path.open("xb") as stream:
        stream.write(raw)


def local_path(path):
    resolved = Path(path).resolve()
    require(resolved.is_relative_to(ROOT), f"Path outside workspace: {resolved}")
    return resolved


def one(case, dataset_dir, output):
    source = local_path(Path(dataset_dir) / case["labels"])
    game = case["game"]
    # index_file is optional in the existing capture manifest contract.
    native = local_path(ROOT / game["artifact_root"] / game.get("index_file", "decisions.json.gz"))
    require(digest(source) == case["labels_sha256"], "Source shard SHA mismatch")
    require(digest(native) == game["index_sha256"], "Native index SHA mismatch")
    shard, index = read(source), read(native)
    require(shard["schema"] == SOURCE_SCHEMA, "Unsupported source shard schema")
    require(shard["game_id"] == index["game_id"] == case["game_id"], "Wrong game identity")
    require(shard["split"] == case["split"], "Split identity mismatch")
    require(shard["index_sha256"] == game["index_sha256"] and
            shard["source_sha256"] == game["source_sha256"], "Capture binding mismatch")
    annotations = classify_attacks(index, shard["labels"])
    native_rows = {row["decision_id"]: row for row in shard["native_attacks"]}
    require(set(native_rows) == set(annotations["roots"]) and
            len(native_rows) == len(shard["native_attacks"]), "Native root coverage mismatch")
    for row in shard["native_attacks"]:
        role = annotations["roots"][row["decision_id"]]
        require(row["labeled"] == role["action_label_known"] and row["action_id"] == role["native_action"],
                "Native row/label identity mismatch")
        row["strict_attack_role"] = role
    for label in shard["labels"]:
        if label.get("attack_root") is not None:
            label["strict_attack_role"] = annotations["roots"][label["attack_root"]]
            for axis in ("native_combo", "a_chain"):
                checked_role(label, axis=axis)
        else:
            label["strict_non_attack"] = dict(schema=ROLE_SCHEMA, status="NOT_ATTACK")
    shard["source_schema"] = shard["schema"]
    shard["schema"] = DATASET_SCHEMA
    shard["role_annotations"] = annotations
    shard["role_parent"] = dict(path=str(source.relative_to(ROOT)), sha256=case["labels_sha256"])
    destination = local_path(Path(output) / case["labels"])
    require(destination.parent == Path(output), "Shard must be directly inside output")
    write(destination, shard)

    # Check the serialized artifact, not just the in-memory classifier result.
    restored = read(destination)
    require(restored["role_annotations"] == annotations, "Role serialization mismatch")
    for label in restored["labels"]:
        if "strict_attack_role" in label:
            for axis in ("native_combo", "a_chain"):
                checked_role(label, axis=axis)
            del label["strict_attack_role"]
        else:
            del label["strict_non_attack"]
    for row in restored["native_attacks"]:
        del row["strict_attack_role"]
    restored["schema"] = restored.pop("source_schema")
    del restored["role_annotations"], restored["role_parent"]
    require(restored == read(source), "Original actions, receipts or chronology changed")
    require(digest(source) == case["labels_sha256"] and digest(native) == game["index_sha256"],
            "Original input changed during export")
    return dict(game_id=case["game_id"], number=case["number"], split=case["split"],
                labels=case["labels"], labels_sha256=digest(destination),
                parent_labels_sha256=case["labels_sha256"], game=game,
                counts=case["counts"], role_stats=annotations["stats"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3, choices=range(1, 5))
    parser.add_argument("--expected-games", type=int)
    args = parser.parse_args()
    dataset_path, output = local_path(args.dataset), local_path(args.output)
    require(not output.exists(), "Preserve existing run; choose a fresh output")
    require(output.is_relative_to(ROOT / "rl/runs"), "Output must be under rl/runs")
    dataset = read(dataset_path)
    require(dataset["schema"] == SOURCE_SCHEMA, "Unsupported dataset schema")
    cases = dataset["games"]
    require(cases and len({c["game_id"] for c in cases}) == len(cases), "Duplicate/empty games")
    require(len({c["labels"] for c in cases}) == len(cases), "Duplicate shard filenames")
    if args.expected_games is not None:
        require(len(cases) == args.expected_games, "Expected game count mismatch")
    output.mkdir(parents=True)
    started = time.perf_counter()
    parent_sha = digest(dataset_path)
    sources = {"exporter": Path(__file__),
               "classifier": ROOT / "rl/src/soku_rl/rl/attack_roles.py",
               "tests": ROOT / "rl/tests/test_attack_roles.py",
               "action_names": ROOT / "third_party/SokuMods/SokuLib/src/Action.hpp"}
    code_hashes = {key: dict(path=str(path.relative_to(ROOT)), sha256=digest(path))
                   for key, path in sources.items()}
    write(output / "identity.json", dict(parent=str(dataset_path.relative_to(ROOT)),
          parent_sha256=parent_sha, sources=code_hashes, workers=args.workers,
          argv=dict(dataset=str(dataset_path), output=str(output), expected_games=args.expected_games),
          evidence_scope="EXISTING_MARISA_MIRROR_CAPTURE_INDEX_AND_COMMUNITY_A_ENUM",
          native_changes=False, training=False, fallback=False))
    for key in ("exporter", "classifier", "tests"):
        shutil.copyfile(sources[key], output / (key + ".py"))
    completed = []
    totals = Counter()
    try:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(one, case, dataset_path.parent, output) for case in cases]
            for future in as_completed(futures):
                result = future.result()
                completed.append(result)
                totals.update(result["role_stats"])
                if len(completed) % 60 == 0:
                    print(json.dumps(dict(completed=len(completed), total=len(cases),
                                          seconds=time.perf_counter() - started)), flush=True)
        require(digest(dataset_path) == parent_sha, "Parent manifest changed during export")
        for key, path in sources.items():
            require(digest(path) == code_hashes[key]["sha256"], "Implementation/evidence changed during run")
        output_dataset = dict(dataset)
        output_dataset.update(schema=DATASET_SCHEMA, status="PASS_STRICT_ATTACK_ROLES_NOT_FEATURE_EXPORT",
            role_schema=ROLE_SCHEMA, games=sorted(completed, key=lambda c: c["number"]),
            parent_dataset=str(dataset_path.relative_to(ROOT)), parent_sha256=parent_sha,
            role_stats=dict(totals), fallback=False, training="NOT_RUN",
            role_contract=dict(axes=["native_combo", "a_chain"], neutral_opener="UNKNOWN",
                retrospective_only=True, unknown_is_not_starter=True,
                existing_bc_loader="NOT_ADAPTED_DO_NOT_FORCE_SCHEMA",
                legacy_group="ACTION_KIND_ONLY_NOT_COMBO_ROLE"))
        write(output / "dataset.json", output_dataset)
        acceptance = dict(status="PASS", games=len(completed), seconds=time.perf_counter() - started,
            parent_sha256=parent_sha, dataset_sha256=digest(output / "dataset.json"),
            stats=dict(totals), fallback=False,
            checks=["every source label/index SHA before and after",
                    "every exported shard reloaded and compared with complete original payload",
                    "all native attacks retained, including unmapped action labels",
                    "separate explicit damage-combo and structural-A role axes",
                    "native first-hit reset and complete counter sequence checked",
                    "legacy groups never used to infer roles"],
            not_tested=["new BC feature adapter", "role-aware training", "combat strength"])
        write(output / "acceptance.json", acceptance)
        print(json.dumps(acceptance, indent=2), flush=True)
    except Exception as error:
        write(output / "failure.json", dict(status="FAIL", completed=len(completed),
              error=repr(error), seconds=time.perf_counter() - started))
        raise


if __name__ == "__main__":
    main()
