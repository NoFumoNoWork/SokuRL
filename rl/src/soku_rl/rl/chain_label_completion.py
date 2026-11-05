"""Complete execution-chain labels from existing source-operation receipts.

No replay, inferred button history, source-time shifts or default commands.
Same-frame supervision identifies a real submitted teacher decision; it does
not claim exclusive ownership of an earlier buffered button event.
"""
from collections import defaultdict

from soku_rl.policy.action63 import ACTIONS, HAS_ATTACK, INDEX
from soku_rl.rl.event_command_receipts import semantic_candidates
from soku_rl.rl.event_dataset import native_target_matches


SCHEMA = "source_operation_same_frame_chain_completion_v1"
FINITE_HELPERS = {"key_event", "key_event2", "lvr66", "lvr44",
                  *("lvr" + motion for motion in ("236", "214", "623", "421", "22"))}


class CompletionConflict(ValueError):
    pass


def require(condition, reason):
    if not condition:
        raise CompletionConflict(reason)


def prestate_transition_proof(index, node, pre):
    """Bridge within-frame transitions explicitly, never shift the observation."""
    target = node["native_event"]
    if pre["action"] == target["action_before"]:
        return []
    prefix = sorted((e for e in index["transitions"]
        if e["frame"] == node["native_frame"] and e["segment"] == node["segment"]
        and e["attacker_seat"] == node["seat"] and e["order"] < target["order"]),
        key=lambda e: e["order"])
    current = pre["action"]
    proof = []
    for event in prefix:
        require(event["action_before"] == current, "PRESTATE_TRANSITION_PREFIX_BROKEN")
        current = event["action_after"]
        proof.append({key: event[key] for key in ("frame", "order", "action_before", "action_after")})
    require(proof and current == target["action_before"], "PRESTATE_ACTION_MISMATCH")
    return proof


def complete_labels(shard, index, execution):
    """Return additions and a concrete remaining-gap ledger; never drop a row."""
    nodes = {n["decision_id"]: n for n in index["decisions"] if n["category"] == "attack"}
    require(set(nodes) == set(execution["roots"]), "EXECUTION_ROOT_SET_MISMATCH")
    existing = {r["attack_root"] for r in shard["labels"] if r.get("attack_root") is not None}
    occupied = {(r["frame"], r["seat"]) for r in shard["labels"]}
    operations = defaultdict(list)
    for number, operation in enumerate(shard["operations"]):
        operations[operation["frame"], operation["seat"]].append((number, operation))
    additions, remaining = [], []
    for root, node in nodes.items():
        if root in existing:
            continue
        position = node["frame"], node["seat"]
        at_frame = operations[position]
        proposals, reasons = [], []
        for number, operation in at_frame:
            name = operation["source_command"]
            if operation["helper"] not in FINITE_HELPERS or "hold" in name:
                reasons.append("SOURCE_NOT_FINITE_SINGLE_COMMAND:" + name)
                continue
            receipt = operation.get("receipt")
            if receipt is None or receipt["valid"] is not True:
                reasons.append("SOURCE_RECEIPT_NOT_VERIFIED:" + name)
                continue
            if receipt["start_frame"] != node["frame"]:
                reasons.append("SOURCE_NOT_SUBMITTED_AT_NATIVE_INPUT_FRAME:" + name)
                continue
            require(receipt["end_frame"] > node["frame"] and receipt["frames"] > 0 and
                    receipt["input_sha256"], "INCOMPLETE_RECEIPT_PROOF")
            require(operation["source_sha256"] == shard["source_sha256"], "SOURCE_BINDING_MISMATCH")
            pre = operation["pre_operation_state"]
            require(pre["frame"] == node["frame"], "PRESTATE_FRAME_MISMATCH")
            transition_prefix = prestate_transition_proof(index, node, pre)
            choices = [a for a in semantic_candidates(operation, name)
                       if HAS_ATTACK[a] and "hold" not in ACTIONS[a]]
            matches = [a for a in choices if native_target_matches(a, node)]
            reason = "EXACT_FRAME_SOURCE_DECISION_AND_EXISTING_NATIVE_TARGET"
            # The source really submitted3A duringAAA; do not relabel it as5A.
            a_role = shard["role_annotations"]["roots"][root]["a_chain"]
            parent = execution["roots"][root]["parent_root"]
            contextual_fourth = (name in ("3A", "tap3A") and operation["helper"] == "key_event2"
                and INDEX["3A"] in choices and node["action_id"] == 322
                and node["native_event"]["action_before"] == 321 and pre["action"] == 321
                and a_role["status"] == "FOLLOWUP" and a_role["stage"] == 4
                and parent == a_role["parent_root"] and parent in nodes
                and nodes[parent]["action_id"] == 321)
            if contextual_fourth:
                require(not matches, "CONTEXTUAL_RULE_CONFLICTS_WITH_STANDARD_TARGET")
                matches = [INDEX["3A"]]
                reason = "CONSUMED_SOURCE_3A_AT_PROVEN_AAA_TO_FOURTH_TRANSITION"
            if len(matches) > 1:
                raise CompletionConflict("MULTIPLE_ACTION_TARGETS:" + root)
            if not matches:
                reasons.append("SOURCE_COMMAND_NOT_MATCHED_TO_CAPTURED_TARGET:" + name)
                continue
            action = matches[0]
            if operation.get("attack_root") is not None:
                require(operation["attack_root"] == root, "SOURCE_OPERATION_ALREADY_BINDS_OTHER_ROOT")
            proposals.append(dict(frame=node["frame"], seat=node["seat"], action=action,
                command=ACTIONS[action], group="attack", attack_root=root, native_root=root,
                native_activation_frame=node["native_frame"], receipt=receipt,
                source_operation=operation, source_operation_index=number,
                evidence=reason, policy_grid=4, policy_phase=node["frame"] % 4,
                future_metadata_policy_input=False,
                canonical_input_equality="NOT_REQUIRED_NOT_CLAIMED",
                canonical_counterfactual_acceptance="NOT_TESTED",
                exclusive_buffer_event_attribution="NOT_CLAIMED",
                same_frame_transition_prefix=transition_prefix,
                completion_schema=SCHEMA))
        if len(proposals) > 1:
            raise CompletionConflict("MULTIPLE_SAME_FRAME_SOURCE_OPERATIONS:" + root)
        if proposals:
            require(position not in occupied, "EXISTING_LABEL_AT_COMPLETION_POSITION:" + root)
            additions.append(proposals[0])
            occupied.add(position)
        else:
            remaining.append(dict(root=root, frame=node["frame"], seat=node["seat"],
                native_action=node["action_id"], chain_id=execution["roots"][root]["chain_id"],
                execution_role=execution["roots"][root]["role"],
                reasons=sorted(set(reasons)) if reasons else ["NO_SAVED_SOURCE_OPERATION_AT_NATIVE_INPUT_FRAME"],
                same_frame_operation_indices=[number for number, _ in at_frame]))
    require(len(existing) + len(additions) + len(remaining) == len(nodes), "ATTACK_COVERAGE_MISMATCH")
    return dict(schema=SCHEMA, additions=additions, remaining=remaining,
                filtering=False, fallback=False, new_masks=False)
