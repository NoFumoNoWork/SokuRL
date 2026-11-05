"""Move Actor-side HP credit to the unique recorded input program that earned it."""

from collections import defaultdict

import numpy as np


def record_matched_roots(bindings, lane, feedback):
    segment = feedback["segment"]
    for check in feedback["acceptance_checks"]:
        if check["status"] == "MATCHED" and type(check.get("root")) is int and check["root"] > 0:
            key = (lane, segment, check["root"])
            bindings[key].add((feedback["start_frame"], check["frame"]))


def relocate_hit_credit(rewards, rows, bindings, scale, *, include_counters=False):
    """Keep every original reward unless its settled hit has a unique earlier source."""
    source_steps = {}
    for step, lanes in enumerate(rows):
        for lane, row in enumerate(lanes):
            if not row["forced"]:
                source_steps[lane, row["segment"], row["frame_start"]] = step
    hp_rewards = rewards.astype(np.float64) * scale
    rounded = np.rint(hp_rewards)
    if not np.allclose(hp_rewards, rounded, rtol=0, atol=.005):
        raise ValueError("Actor credit relocation requires integral HP reward units")
    adjusted = rounded.astype(np.int64)
    credited = np.zeros(rewards.shape, dtype=bool)
    seen = set()
    moved, hp, counters, counter_hp = 0, 0, 0, 0
    active = {}
    for step, lanes in enumerate(rows):
        for lane, row in enumerate(lanes):
            segment = row["segment"]
            for event in row["events"]:
                if event["kind"] == "ACTION_TRANSITION" and event["attacker_seat"] == row["seat"]:
                    active.pop((lane, segment), None)
                    if (event.get("accepted") is True and event.get("native_input_scope")
                            and event.get("lineage") == "DIRECT"
                            and 300 <= event.get("action_after", -1) < 700):
                        active[lane, segment] = event
                if event.get("hit_or_block") != "HIT":
                    continue
                incoming = event.get("defender_seat") == row["seat"]
                if incoming:
                    entry = active.get((lane, segment))
                    if (not include_counters or event.get("counter_hit_first") is not True
                            or entry is None or entry["action_after"] != event["defender_action_before"]):
                        continue
                    root = entry.get("attack_instance")
                elif event["attacker_seat"] == row["seat"]:
                    root = event.get("attack_instance")
                else:
                    continue
                candidates = bindings.get((lane, segment, root), ())
                if len(candidates) != 1:
                    continue
                start, activation = next(iter(candidates))
                if not start < activation <= event["frame"]:
                    continue
                if incoming and activation != entry["frame"]:
                    continue
                origin = source_steps.get((lane, segment, start))
                damage = event["hp_before"] - event["hp_after"]
                if origin is None or origin >= step or damage <= 0:
                    continue
                key = (lane, segment, event["frame"], event["order"])
                if key in seen:
                    raise ValueError("Duplicate settled hit in Actor credit")
                seen.add(key)
                if type(damage) is not int:
                    raise ValueError("Native damage must be recorded in integer HP")
                amount = -damage if incoming else damage
                adjusted[step, lane] -= amount
                adjusted[origin, lane] += amount
                credited[origin, lane] = True
                if incoming:
                    counters += 1
                    counter_hp += damage
                else:
                    moved += 1
                    hp += damage
    return (adjusted / scale).astype(rewards.dtype), credited, dict(
        relocated_hits=moved, relocated_hp=hp, relocated_counters=counters, relocated_counter_hp=counter_hp)
