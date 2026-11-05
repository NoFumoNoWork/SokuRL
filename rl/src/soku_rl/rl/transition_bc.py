"""Continuous factual observations, sparse new choices and proven input holds."""
from pathlib import Path

import numpy as np

from .settlement_labels import check_file, read_json


class TransitionData:
    """Provide all 4F observations; keep each phase in an independent history.

    New-choice and input-maintenance targets have separate roles/group IDs.
    Consumers must normalize shared nodes and long holds before taking a loss.
    """
    def __init__(self, factual, segments, holds):
        self.factual = factual
        self.segments, self.holds = Path(segments), Path(holds)
        segment_report = read_json(self.segments / "report.json")
        hold_report = read_json(self.holds / "report.json")
        if segment_report["status"] != "PASS" or hold_report["status"] != "PASS":
            raise ValueError("Incomplete stage2 sources")
        self.cases = {g["game_id"]: g for g in segment_report["games"]}
        self.hold_cases = {g["game_id"]: g for g in hold_report["games"]}
        if not set(self.hold_cases) <= set(self.cases):
            raise ValueError("Hold source differs from transition source")

    def records(self, game):
        case, hold = self.cases[game], self.hold_cases[game]
        path, hold_path = self.segments / case["path"], self.holds / hold["path"]
        check_file(path, case["sha256"])
        check_file(hold_path, hold["sha256"])
        segments, holds = read_json(path), read_json(hold_path)
        if holds["parent_sha256"] != case["sha256"]:
            raise ValueError("Input holds belong to another transition corpus")
        return segments, holds

    def episodes(self, game):
        data, holds = self.records(game)
        nodes = {(n["seat"], n["frame"]): n for n in data["nodes"]}
        for original in self.factual.episodes(game):
            obs = original["obs"]
            frames = original["phase"] + 4 * np.arange(len(obs))
            targets = np.zeros((len(obs), 63), bool)
            roles = np.full(len(obs), "unlabelled", dtype="<U16")
            categories = np.full(len(obs), "unlabelled", dtype="<U12")
            groups = [None] * len(obs)
            actions = np.full(len(obs), -1, dtype=np.int64)
            for i, frame in enumerate(frames):
                node = nodes.get((original["seat"], int(frame)))
                if node is not None:
                    targets[i, node["acceptable_actions"]] = True
                    roles[i], categories[i], groups[i] = "new_choice", node["category"], node["id"]
                    actions[i] = node["acceptable_actions"][0]
            for span in holds["spans"]:
                if span["seat"] != original["seat"]:
                    continue
                selected = ((frames >= span["maintenance_start_frame"])
                            & (frames < span["end_frame_exclusive"]))
                for i in np.flatnonzero(selected):
                    if roles[i] != "unlabelled":
                        raise ValueError("Maintenance overlaps a new decision")
                    targets[i, span["action"]] = True
                    roles[i], categories[i], groups[i] = "maintain_input", span["category"], span["id"]
                    actions[i] = span["action"]
            yield dict(original, obs=obs, frames=frames, acceptable_actions=targets, actions=actions,
                valid=targets.any(1), supervision_roles=roles, supervision_categories=categories,
                supervision_group_ids=groups,
                observation_rule="Every actual 4F observation including animation, hitstun and guard")

    def clips(self, game):
        data, _ = self.records(game)
        runs = {r["id"]: r for r in data["runs"]}
        for episode in self.episodes(game):
            for segment in data["transitions"]:
                if segment["seat"] != episode["seat"]:
                    continue
                begin = int(np.searchsorted(episode["frames"], segment["start_frame"]))
                end = int(np.searchsorted(episode["frames"], segment["end_frame_exclusive"]))
                if end <= begin:
                    continue
                yield dict(transition=segment, source_run=runs[segment["source_run"]],
                    target_run=runs[segment["target_run"]], phase=episode["phase"],
                    burn_in_obs=episode["obs"][:begin], obs=episode["obs"][begin:end],
                    frames=episode["frames"][begin:end],
                    acceptable_actions=episode["acceptable_actions"][begin:end],
                    roles=episode["supervision_roles"][begin:end],
                    categories=episode["supervision_categories"][begin:end],
                    group_ids=episode["supervision_group_ids"][begin:end],
                    episode_start=begin == 0)
