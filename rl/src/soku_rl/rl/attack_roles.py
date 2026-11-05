"""Evidence-bound attack roles, independent of command labels and time gaps.

Damage combos and native near-A strings are separate axes. Neither proves that
an attack was a neutral-game opener. These are retrospective training metadata,
never observations available to the actor before the attack.
"""
from collections import Counter, defaultdict


ROLE_SCHEMA = "native_damage_combo_and_a_chain_roles_v1"
A_PREDECESSOR = {320: 300, 321: 320, 322: 321, 323: 322}
UNRESOLVED_A_DERIVATIVES = {324, 325}


class RoleEvidenceError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise RoleEvidenceError(message)


def _combo_key(event):
    return event["segment"], event["attacker_seat"], event["native_combo_id"]


def _order(node):
    return node["frame"], node["native_event"]["order"]


def classify_attacks(index, labels):
    """Return roles for every native attack, including attacks without a label.

    Missing evidence is explicit UNKNOWN; contradictory identities or a corrupt
    native combo index raise. No default command, temporal joining or inferred
    neutral opener is permitted.
    """
    nodes = [node for node in index["decisions"] if node["category"] == "attack"]
    by_root = {node["decision_id"]: node for node in nodes}
    require(len(by_root) == len(nodes), "Duplicate native attack root")
    targets = {}
    for label in labels:
        root = label.get("attack_root")
        if root is None:
            require(label["group"] != "attack", "Attack label has no native root")
            continue
        require(root in by_root and root not in targets, "Missing or duplicate label root")
        require(label["seat"] == by_root[root]["seat"], "Wrong label seat")
        require(label["native_activation_frame"] == by_root[root]["native_frame"],
                "Wrong native activation frame")
        targets[root] = label

    roles = {}
    for root, node in by_root.items():
        event = node["native_event"]
        require(event["accepted"] is True and event["action_after"] == node["action_id"],
                "Attack root is not an accepted native transition")
        require(event["attacker_seat"] == node["seat"] and event["segment"] == node["segment"],
                "Native root identity mismatch")
        roles[root] = dict(schema=ROLE_SCHEMA, root=root, seat=node["seat"],
            segment=node["segment"], native_action=node["action_id"],
            native_frame=node["native_frame"],
            action63=targets[root]["action"] if root in targets else None,
            command=targets[root]["command"] if root in targets else None,
            action_label_known=root in targets,
            native_combo=dict(status="NO_DAMAGE_COMBO", role_known=False,
                              memberships=[], unknown_reasons=[]),
            a_chain=dict(status="NOT_A_CHAIN", role_known=False),
            contacts=dict(hit=0, block=0, hit_hp_damage=0, block_hp_damage=0),
            neutral_opener=dict(status="UNKNOWN", reason="NO_NEUTRAL_OPENING_PROOF"),
            future_metadata_policy_input=False)

    contact_groups = defaultdict(list)
    for contact in index["contacts"]:
        event = contact["event"]
        root = contact["activation_id"]
        kind = event["hit_or_block"]
        require(kind in ("HIT", "BLOCK"), "Unknown contact kind")
        require(contact["damage"] == max(event["hp_before"] - event["hp_after"], 0),
                "Contact HP damage mismatch")
        if root is not None:
            require(root in roles, "Contact references an absent native root")
            require(by_root[root]["seat"] == event["attacker_seat"] and
                    by_root[root]["segment"] == event["segment"], "Wrong contact owner")
            counters = roles[root]["contacts"]
            counters[kind.lower()] += 1
            counters[kind.lower() + "_hp_damage"] += contact["damage"]
        if kind != "HIT" or contact["damage"] <= 0:
            continue
        if event.get("native_combo_id") is None:
            if root is not None:
                roles[root]["native_combo"]["unknown_reasons"].append("HIT_WITHOUT_NATIVE_COMBO_ID")
            continue
        contact_groups[_combo_key(event)].append(contact)

    combos = []
    seen_keys = set()
    for combo in index["combos"]:
        key = combo["segment"], combo["seat"], combo["native_combo_id"]
        require(key not in seen_keys and key in contact_groups, "Duplicate or missing combo contacts")
        seen_keys.add(key)
        contacts = sorted(contact_groups.pop(key),
                          key=lambda c: (c["event"]["frame"], c["event"]["order"]))
        roots = list(dict.fromkeys(c["activation_id"] for c in contacts
                                   if c["activation_id"] is not None))
        require(roots == combo["attack_activation_ids"], "Native combo root order mismatch")
        require(len(contacts) == combo["hits"] and
                sum(c["damage"] for c in contacts) == combo["damage"], "Native combo totals mismatch")
        reasons = []
        if contacts[0]["event"].get("combo_count_after") != 1:
            reasons.append("FIRST_HIT_COUNTER_RESET_NOT_PROVEN")
        if any(c["event"].get("combo_count_after") != n
               for n, c in enumerate(contacts, 1)):
            reasons.append("NATIVE_HIT_COUNTER_SEQUENCE_NOT_PROVEN")
        memberships = []
        first_seen = set()
        unknown_root_seen = False
        for ordinal, contact in enumerate(contacts, 1):
            root = contact["activation_id"]
            if root is None:
                unknown_root_seen = True
                continue
            if root in first_seen:
                continue
            first_seen.add(root)
            membership = dict(segment=key[0], seat=key[1], native_combo_id=key[2],
                role="UNKNOWN" if reasons else "STARTER" if ordinal == 1 else "FOLLOWUP",
                role_known=not reasons, first_hit_ordinal=ordinal,
                distinct_attack_ordinal=None if unknown_root_seen else len(first_seen),
                unknown_reasons=list(reasons),
                first_hit_frame=contact["event"]["frame"],
                first_hit_order=contact["event"]["order"], root=root)
            roles[root]["native_combo"]["memberships"].append(membership)
            memberships.append(membership)
        combos.append(dict(segment=key[0], seat=key[1], native_combo_id=key[2],
            hits=len(contacts), damage=combo["damage"], roots=roots,
            first_frame=contacts[0]["event"]["frame"],
            last_frame=contacts[-1]["event"]["frame"],
            counter_sequence_verified=not reasons, unknown_reasons=reasons,
            unknown_root_hits=sum(c["activation_id"] is None for c in contacts),
            memberships=memberships))
    require(not contact_groups, "Unindexed native combo contacts")

    for row in roles.values():
        combo = row["native_combo"]
        known = {m["role"] for m in combo["memberships"] if m["role_known"]}
        unknown = combo["unknown_reasons"] or any(not m["role_known"] for m in combo["memberships"])
        if unknown:
            combo["status"] = "UNKNOWN"
        elif known:
            combo["status"] = ("STARTER_AND_FOLLOWUP" if len(known) == 2 else
                               "STARTER_ONLY" if "STARTER" in known else "FOLLOWUP_ONLY")
            combo["role_known"] = True

    chains = []
    chain_by_root = {}
    for seat in (0, 1):
        previous = None
        for node in sorted((n for n in nodes if n["seat"] == seat), key=_order):
            root, action = node["decision_id"], node["action_id"]
            before = node["native_event"]["action_before"]
            if action == 300:
                chain = dict(chain_id=root, seat=seat, segment=node["segment"], roots=[root])
                chains.append(chain)
                chain_by_root[root] = chain
                roles[root]["a_chain"] = dict(status="FIRST_STAGE", role_known=True,
                    chain_id=root, stage=1, parent_root=None, action_before=before)
            elif action in A_PREDECESSOR:
                linked = (previous is not None and before == A_PREDECESSOR[action] and
                          previous["action_id"] == before and previous["segment"] == node["segment"] and
                          previous["decision_id"] in chain_by_root)
                if linked:
                    parent = previous["decision_id"]
                    chain = chain_by_root[parent]
                    chain["roots"].append(root)
                    chain_by_root[root] = chain
                    roles[root]["a_chain"] = dict(status="FOLLOWUP", role_known=True,
                        chain_id=chain["chain_id"], stage=len(chain["roots"]),
                        parent_root=parent, action_before=before)
                else:
                    roles[root]["a_chain"] = dict(status="UNKNOWN", role_known=False,
                        reason="NO_PROVEN_NATIVE_A_PREDECESSOR", action_before=before)
            elif action in UNRESOLVED_A_DERIVATIVES:
                roles[root]["a_chain"] = dict(status="UNKNOWN", role_known=False,
                    reason="A_VARIANT_PREDECESSOR_NOT_VERIFIED", action_before=before)
            previous = node
    for chain in chains:
        rows = [roles[root] for root in chain["roots"]]
        chain["native_actions"] = [row["native_action"] for row in rows]
        chain["action63"] = [row["action63"] for row in rows]
        chain["fully_labeled"] = all(row["action_label_known"] for row in rows)
        chain["hit"] = any(row["contacts"]["hit"] for row in rows)
        chain["block"] = any(row["contacts"]["block"] for row in rows)

    views = {axis: defaultdict(list) for axis in ("native_combo", "a_chain")}
    for number, label in enumerate(labels):
        root = label.get("attack_root")
        if root is None:
            continue
        for axis in views:
            views[axis][roles[root][axis]["status"]].append(number)
    stats = Counter(native_attacks=len(nodes), attack_labels=len(targets),
                    labels=len(labels), native_combos=len(combos),
                    hit_events=sum(c["hits"] for c in combos),
                    multi_attack_combos=sum(len(c["roots"]) >= 2 for c in combos),
                    multi_hit_combos=sum(c["hits"] >= 2 for c in combos),
                    combo_counter_unknown=sum(not c["counter_sequence_verified"] for c in combos),
                    a_chains_ge2=sum(len(c["roots"]) >= 2 for c in chains))
    for row in roles.values():
        stats["root_combo:" + row["native_combo"]["status"]] += 1
        stats["root_a_chain:" + row["a_chain"]["status"]] += 1
        if not row["action_label_known"]:
            stats["unlabeled_a_chain:" + row["a_chain"]["status"]] += 1
    for label in labels:
        root = label.get("attack_root")
        if root is None:
            continue
        for axis in views:
            state = roles[root][axis]["status"]
            stats["label_" + axis + ":" + state] += 1
            if label["command"] == "5A":
                stats["5A_" + axis + ":" + state] += 1
    return dict(schema=ROLE_SCHEMA, roots=roles, combos=combos, a_chains=chains,
                label_views={axis: dict(v) for axis, v in views.items()}, stats=dict(stats))


def checked_role(label, *, axis):
    """Explicit-axis consumer; legacy flat labels cannot silently be starters."""
    require(axis in ("native_combo", "a_chain"), "Explicit role axis required")
    role = label["strict_attack_role"]
    require(role["schema"] == ROLE_SCHEMA, "Unsupported or missing role schema")
    require(role["root"] == label["attack_root"] and role["seat"] == label["seat"],
            "Role/label identity mismatch")
    return role[axis]
