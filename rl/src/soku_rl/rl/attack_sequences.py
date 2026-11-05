"""Strict execution chains from already captured native action transitions.

An execution-chain opening is not necessarily a neutral opportunity, and an
execution followup is not necessarily a damaging combo. Hit-combo membership
remains separate. No sample filtering, loss masks or guessed command labels.
"""


SCHEMA = "captured_attack_execution_chains_v1"


class AttackSequenceError(ValueError):
    pass


def require(condition, reason):
    if not condition:
        raise AttackSequenceError(reason)


def attack_action(action):
    # Same P0/no-card range used by existing ActualExecution.append.
    return 300 <= action < 600


def execution_chains(index):
    """Partition every existing attack root, or fail on incomplete evidence.

    All captured transitions participate, including automatic phase changes and
    exits into movement/hitstun. A new attack must match its actual index event.
    Continuation requires a live predecessor through the transition history,
    not merely a previous attack within an arbitrary time window.
    """
    nodes = [n for n in index["decisions"] if n["category"] == "attack"]
    roots = {n["decision_id"]: n for n in nodes}
    require(len(roots) == len(nodes), "DUPLICATE_ATTACK_ROOT")
    by_event = {(n["segment"], n["native_frame"], n["native_event"]["order"]): n for n in nodes}
    require(len(by_event) == len(nodes), "DUPLICATE_ATTACK_EVENT")
    transitions = sorted(index["transitions"], key=lambda e: (e["frame"], e["order"]))
    rows, chains, active, seen = {}, {}, {}, set()
    for event in transitions:
        event_key = event["segment"], event["frame"], event["order"]
        require(event_key not in seen, "DUPLICATE_TRANSITION")
        seen.add(event_key)
        seat_key = event["segment"], event["attacker_seat"]
        before, after = event["action_before"], event["action_after"]
        previous = active.get(seat_key)
        origin = None
        if previous is not None and previous["action"] == before and attack_action(before):
            origin = previous["root"]
        node = by_event.get(event_key)
        if node is not None:
            root = node["decision_id"]
            require(node["native_event"] == event and event["accepted"] is True and
                    node["seat"] == event["attacker_seat"] and node["action_id"] == after and
                    attack_action(after), "NATIVE_ATTACK_EVENT_MISMATCH:" + root)
            if attack_action(before):
                require(origin is not None and origin in rows,
                        "MISSING_LIVE_ATTACK_PARENT:" + root + ":" + str(before))
                parent = rows[origin]
                chain_id, stage, role = parent["chain_id"], parent["stage"] + 1, "FOLLOWUP"
            else:
                require(origin is None, "NON_ATTACK_STATE_RETAINS_ATTACK_PARENT:" + root)
                chain_id, stage, role = root, 1, "OPENING"
                chains[chain_id] = dict(chain_id=chain_id, segment=seat_key[0], seat=seat_key[1], roots=[])
            rows[root] = dict(schema=SCHEMA, root=root, chain_id=chain_id, stage=stage,
                parent_root=origin, role=role, seat=seat_key[1], segment=seat_key[0],
                frame=node["frame"], native_frame=event["frame"], native_order=event["order"],
                action_before=before, action_after=after, future_metadata_policy_input=False)
            chains[chain_id]["roots"].append(root)
            origin = root
        elif not attack_action(after):
            origin = None
        active[seat_key] = dict(action=after, root=origin)
    require(set(rows) == set(roots), "ATTACK_ROOT_NOT_PRESENT_IN_TRANSITION_TIMELINE")
    require(sum(len(c["roots"]) for c in chains.values()) == len(nodes), "ATTACK_PARTITION_MISMATCH")
    return dict(schema=SCHEMA, roots=rows, chains=list(chains.values()),
                semantics="DIRECT_EXECUTION_SEQUENCE_NOT_DAMAGE_COMBO_OR_ALL_CANCEL_ROUTES",
                filtering=False, fallback=False)
