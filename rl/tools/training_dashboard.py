"""Serve PPO telemetry on localhost, with an optional fixed-validation probe."""

import argparse
import csv
import hashlib
from collections import Counter
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
from threading import Thread
import time


ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "rl/runs"
PAGE = Path(__file__).with_suffix(".html")


@lru_cache(maxsize=8)
def _json_at(path, mtime):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def read_json(path):
    return _json_at(str(path),path.stat().st_mtime_ns)


def is_slot_ppo(report):
    return report.get('oge') is False and type(report.get('quota')) is int and isinstance(report.get('games'), list)


def read_report(run, *, current_stage_only=False):
    report=dict(read_json(run/'report.json'))
    if is_slot_ppo(report):
        report['training_games'] = report['games']
        report['student_games_target'] = report['quota']
    if 'additional_games' in report:
        # Completed episodes are published immediately; report.json flushes every ten games.
        recorded = []
        for folder in sorted(run.glob('phase-*'), key=lambda path: int(path.name.split('-')[-1])):
            ledger = folder / 'student-episodes.jsonl'
            if not ledger.is_file():
                continue
            for line in ledger.read_text(encoding='utf-8').splitlines():
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    break  # Ignore a final line that is still being written.
                recorded.append(dict(row, phase=int(folder.name.split('-')[-1])))
        saved = report['additional_games']
        if len(recorded) > len(saved) and report.get('status') != 'VERIFIED_CHECKPOINT_HANDOFF':
            if recorded[:len(saved)] != saved:
                raise ValueError('Completed episode ledger differs from the published report')
            report['additional_games'] = recorded
        if current_stage_only:
            report['training_games'] = report['additional_games']
            report['student_games_target'] = report['cumulative_budget'] - report['parent_games']
            return report
        parent=Path(report['parent']);source=read_report(parent)
        if len(source['training_games'])!=report['parent_games']:
            raise ValueError('Continuation parent game count differs')
        report['training_games']=source['training_games']+report['additional_games']
        report['student_games_target']=report['cumulative_budget']
        report['resume_at']=report['parent_games']
        report['scalar_parents']=source.get('scalar_parents',[])+[str(parent)]
    if report.get('source_checkpoint') and report.get('status') == 'VERIFIED_CHECKPOINT_HANDOFF':
        source_run = Path(report['source_checkpoint']).parents[1]
        report.setdefault('scalar_parents', []).append(str(source_run))
    if report.get('original_run'):
        report['scalar_parents']=[report['original_run']]
    return report


def scalar(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def card_metrics(row):
    """Explicit confirmed-use telemetry only; absent/invalid never becomes zero."""
    result = {'card_use_metric': row.get('card_use_metric')}
    damage_keys = ('casts', 'bound_casts', 'damaging_casts', 'hit_damage', 'chip_damage')
    for actor in ('teacher', 'student'):
        key = f'{actor}_card_uses'
        value = row.get(key)
        result[key] = value if type(value) is int and value >= 0 else None
        kinds = row.get(key+'_by_kind')
        valid = (isinstance(kinds, dict) and set(kinds) == {'system', 'skill', 'battle_spell'}
                 and all(type(v) is int and v >= 0 for v in kinds.values())
                 and result[key] is not None and sum(kinds.values()) == result[key])
        result[key+'_by_kind'] = dict(kinds) if valid else None
        damage_key = f'{actor}_spell_damage'
        damage = row.get(damage_key)
        result[damage_key] = None
        if (row.get('spell_damage_metric') == 'native_spell_root_damage_lower_bound_v1'
                and isinstance(damage, dict)
                and all(type(damage.get(k)) is int and damage[k] >= 0 for k in damage_keys)
                and damage['damaging_casts'] <= damage['bound_casts'] <= damage['casts']
                and valid and damage['casts'] == kinds['battle_spell']):
            result[damage_key] = {k: damage[k] for k in damage_keys}
    return result


def _is_bo3_final(scores):
    return (isinstance(scores, (list, tuple)) and len(scores) == 2
            and all(type(n) is int for n in scores)
            and tuple(scores) in ((2, 0), (2, 1), (0, 2), (1, 2)))


def bo3_result_metrics(row):
    """Full-match outcomes come from native scores; timeout belongs to rounds."""
    scores, seat = row.get('scores'), row.get('learner_seat')
    final = _is_bo3_final(scores)
    win = int(scores[seat] == 2) if final and type(seat) is int and seat in (0, 1) else None
    rounds = row.get('rounds')
    timeout = None
    if isinstance(rounds, list):
        if any(isinstance(r, dict) and r.get('reason') == 'timeout' for r in rounds):
            timeout = True
        elif (final and len(rounds) == sum(scores)
              and all(isinstance(r, dict) and r.get('reason') in ('ko', 'double_ko') for r in rounds)):
            timeout = False
    # Final HP includes forced zero and is not an advantage/deficit at timeout.
    return dict(win=win, timeout=timeout, timeout_margin=None)


def bo3_match_detail(row):
    """Expose native settlements in student/opponent order for the BO3 panel."""
    seat, scores = row.get('learner_seat'), row.get('scores')
    detail = dict(student_seat=seat + 1 if type(seat) is int and seat in (0, 1) else None,
                  score=None, rounds=None)
    if detail['student_seat'] is None or not _is_bo3_final(scores):
        return detail
    detail['score'] = [scores[seat], scores[1-seat]]
    rounds = row.get('rounds')
    if not isinstance(rounds, list) or len(rounds) != sum(scores):
        return detail

    native_score = [0, 0]
    settled = []
    previous_frame = -1
    for index, item in enumerate(rounds):
        if not isinstance(item, dict):
            return detail
        winner, reason, frame = item.get('winner'), item.get('reason'), item.get('frame')
        if (type(winner) is not int or winner not in (0, 1)
                or reason not in ('ko', 'double_ko', 'timeout')
                or type(frame) is not int or frame <= previous_frame or 2 in native_score):
            return detail
        native_score[winner] += 1
        if item.get('scores') != native_score:
            return detail
        previous_frame = frame
        # Older receipts lack these measurements. Never subtract match frames
        # or use synthetic post-forfeit match HP to invent round telemetry.
        duration = item.get('duration_frames')
        duration = duration if type(duration) is int and duration > 0 else None
        hp = item.get('hp_at_settlement')
        hp = list(hp) if (isinstance(hp, (list, tuple)) and len(hp) == 2
                         and all(type(v) is int and 0 <= v <= 10000 for v in hp)) else None
        margin = hp[seat]-hp[1-seat] if hp is not None and reason == 'timeout' else None
        marker = None
        if reason == 'timeout':
            marker = ('opponent_one_hp' if margin is not None and margin > 0 and hp[1-seat] == 1
                      else 'unknown' if margin is None else 'lead' if margin > 0
                      else 'deficit' if margin < 0 else 'tie')
        measured = {}
        for key in ('damage_dealt', 'damage_taken', 'reward'):
            value = item.get(key)
            value = scalar(value) if type(value) in (int, float) else None
            measured[key] = value if value is not None and (key == 'reward' or value >= 0) else None
        settled.append(dict(round=index+1, won=winner == seat, reason=reason, match_frame=frame,
                            scores=[native_score[seat], native_score[1-seat]],
                            duration_frames=duration, hp_at_settlement=hp,
                            student_hp=hp[seat] if hp is not None else None,
                            opponent_hp=hp[1-seat] if hp is not None else None,
                            timeout_margin=margin, timeout_marker=marker, **measured))
    if native_score == list(scores):
        detail['rounds'] = settled
    return detail


def scalars(run):
    points = {}
    raw=read_json(run/'report.json')
    if is_slot_ppo(raw):
        steps = {}
        for cycle in raw['cycles']:
            if cycle.get('update_seconds', 0) > 0:
                steps.setdefault((cycle['phase'], cycle['updates']), cycle['transitions'])
        for path in run.glob('scalars-*/progress.csv'):
            phase = int(path.parent.name.split('-')[-1])
            with path.open(encoding='utf-8', newline='') as stream:
                for row in csv.DictReader(stream):
                    updates = scalar(row.get('train/n_updates'))
                    step = steps.get((phase, updates))
                    if step is None:
                        continue
                    point = {'step': step}
                    for key in ('approx_kl', 'explained_variance', 'value_loss', 'clip_fraction'):
                        value = scalar(row.get(f'train/{key}'))
                        if value is not None:
                            point[key] = value
                    if len(point) > 1:
                        points[step] = point
        return [points[step] for step in sorted(points)]
    if raw.get('schema') == 'bo3_cards_ppo_v1':
        # The cycle ledger survives logger-directory changes when lanes retire.
        # Partial rollouts can retain metrics from the previous update.
        for cycle in raw.get('cycles', []):
            if cycle.get('full_rollout') is not True:
                continue
            step = cycle.get('transitions')
            if type(step) is not int or step < 0:
                continue
            row = cycle.get('scalars')
            if not isinstance(row, dict):
                continue
            point = {'step': step}
            for key in ('approx_kl', 'explained_variance', 'value_loss', 'clip_fraction'):
                value = scalar(row.get(f'train/{key}'))
                if value is not None:
                    point[key] = value
            if len(point) > 1:
                points[step] = point
        return [points[step] for step in sorted(points)]
    # Reduced-write runs omit SB3's per-rollout time dump. Their declared flush
    # boundaries are reconstructed exactly from the saved cycle ledger.
    flush=[];previous=raw.get('parent_games',0)//raw.get('summary_games',10)
    if 'additional_games' in raw:
        for cycle in raw['cycles']:
            bucket=cycle['games']//raw.get('summary_games',10)
            if bucket>previous or not cycle['full_rollout']:flush.append(cycle['transitions'])
            previous=bucket
    flush_at=0
    for path in sorted(run.glob("phase-*/scalars/progress.csv"),key=lambda p:int(p.parts[-3].split('-')[-1])):
        last_step = None
        with path.open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                step = scalar(row.get("time/total_timesteps"))
                if step is not None:
                    last_step = int(step)
                elif 'time/total_timesteps' not in row and 'additional_games' in raw:
                    if flush_at>=len(flush):break  # CSV is published before its matching report.
                    last_step=flush[flush_at];flush_at+=1
                if last_step is None:
                    continue
                point = points.setdefault(last_step, {"step": last_step})
                for key in ("approx_kl", "explained_variance", "value_loss", "clip_fraction",
                            "grounding_loss", "grounding_geometry", "grounding_hp",
                            "grounding_spirit", "grounding_danger", "grounding_scale",
                            "grounding_cosine", "grounding_valid_fraction"):
                    value = scalar(row.get(f"train/{key}"))
                    if value is not None:
                        point[key] = value
    return [points[step] for step in sorted(points)]


def draw_weights(run, phase, openings, completed):
    """Replay the pinned trainer's draws from its chronological opening log."""
    script = run / 'train.py'
    versions = {
        'ec1c89a38866c45b344d1c2c89915fa5ad748d5759b615ba40e833ee8ab24d63': ((1, 0, 5, 16), (.4, .2, .2, .2), 202611084, True),
        '599ab3f284aabab1521dff359d14b31afb8b7ee0bf6fe08ecb6165cff29fa6f5': ((1, 5), (.4, .6), 202611085, False),
    }
    version = versions.get(hashlib.sha256(script.read_bytes()).hexdigest()) if script.is_file() else None
    if version is None:
        return None
    chars, ratios, seed, include_parent = version

    import numpy as np

    report = read_json(run / 'report.json')
    parent = read_json(Path(report['parent']) / 'report.json')
    prior = (parent['additional_games'] if include_parent else []) + [
        row for row in report['additional_games'] if row['phase'] < phase
    ]
    ratios = np.array(ratios)
    counts = Counter()
    for row in prior:
        seat = row['learner_seat']
        counts[row['context']['match'][f'player_{1-seat}']['character']] += 1
    allocated = np.array([counts[char] for char in chars])
    rng = np.random.default_rng(seed + phase + 101)
    planned = {}
    observed = {(row['lane'], row['context']['world_seed']):
                row['context']['match'][f"player_{1-row['learner_seat']}"]['character']
                for rows in completed.values() for row in rows}

    def probabilities():
        deficit = allocated.sum() * ratios - allocated
        weights = ratios * np.exp(np.clip(deficit / 5, -4, 4))
        urgent = deficit >= 5
        if urgent.any():
            weights[~urgent] = 0
        return weights / weights.sum()

    def draw():
        index = int(rng.choice(len(chars), p=probabilities()))
        allocated[index] += 5
        return index, 5

    for opening in openings:
        slot = opening['slot']
        if slot in planned:
            index, left = planned[slot]
        else:
            index, left = draw()
            if phase > 0:  # The trainer's final phase uses a single lane.
                rng.integers(2)
        key = (slot, opening['world_seed'])
        if key in observed and observed[key] != chars[index]:
            return None
        planned[slot] = (index, left - 1) if left > 1 else draw()
    return dict(zip(chars, probabilities().tolist())) if openings else None


def lane_matchups(run, phase):
    """Join the live Bridge snapshot to the worker's existing per-lane logs."""
    report = read_report(run, current_stage_only=True)
    if report.get('schema') in ('grounded_four_role_course_v1', 'grounded_fixed_seat_course_v1', 'bo3_cards_ppo_v1'):
        lanes = []
        for row in report.get('lanes', []):
            current = 'passive_marisa' if row.get('profile') == 'evasive_keepaway' else row.get('current')
            if row.get('role') in ('MarisaGod', 'MarisaPassive'):
                current = 'passive_marisa' if row['role'] == 'MarisaPassive' else 1
            previous = row.get('previous')
            if isinstance(previous, dict):
                previous = 'passive_marisa' if previous.get('profile') == 'evasive_keepaway' else previous.get('character')
            lane = dict(slot=row['slot'], current=current, previous=previous)
            if report.get('schema') == 'bo3_cards_ppo_v1':
                seat = row.get('learner_seat')
                lane['student_seat'] = seat+1 if type(seat) is int and seat in (0, 1) else None
            lanes.append(lane)
        return lanes, None
    import psutil
    from sokurl_platform.bridge_shared import BridgeClient, BridgeUnavailable

    weather_files = list(run.glob('weather-records/*/weather.jsonl'))
    if not weather_files:
        return [], None
    weather = max(weather_files, key=lambda path: path.stat().st_mtime_ns)
    starts = {}
    openings = []
    for line in weather.read_text(encoding='utf-8').splitlines():
        if '"SEGMENT_START"' in line:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            openings.append(row)
            starts[row['slot']] = row
    ledger = run / f'phase-{phase}' / 'student-episodes.jsonl'
    completed = {}
    if ledger.is_file():
        for line in ledger.read_text(encoding='utf-8').splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue  # The worker may be appending the final line.
            completed.setdefault(row['lane'], []).append(row)
    lanes = []
    expected_exe = (run / 'game/th123.exe').resolve()
    for slot, start in sorted(starts.items()):
        previous = None
        current = None
        rows = completed.get(slot, [])
        for row in reversed(rows):
            context = row.get('context') or {}
            if context.get('world_seed') != start['world_seed']:
                seat = row['learner_seat']
                previous = context['match'][f'player_{1-seat}']['character']
                break
        if rows:
            seat = rows[-1]['learner_seat']
            try:
                if Path(psutil.Process(start['pid']).exe()).resolve() == expected_exe:
                    with BridgeClient(start['pid']) as client:
                        raw = client.snapshot().latest
                        if (raw.segmentId, raw.randomSeed) == (start['segment'], start['world_seed']):
                            current = (raw.p2 if seat == 0 else raw.p1).characterId
            except (BridgeUnavailable, psutil.Error, OSError):
                pass  # A lane can be between processes while switching opponents.
        lanes.append(dict(slot=slot, current=current, previous=previous))
    return lanes, draw_weights(run, phase, openings, completed)


def snapshot(run, probe, *, current_stage_only=False, after_game=0):
    report = read_report(run, current_stage_only=current_stage_only)
    bo3 = report.get('schema') == 'bo3_cards_ppo_v1' or is_slot_ppo(report)
    games = []
    for index, row in enumerate(report["training_games"], 1):
        parts = row.get("reward_parts") or {}
        dealt, taken = (scalar(parts.get(k)) for k in ("damage_dealt", "damage_taken"))
        outcome = row.get("outcome")
        seat = row.get("learner_seat")
        win = int(outcome == f"p{seat + 1}_win") if outcome and seat in (0, 1) else None
        match = (row.get("context") or {}).get("match") or {}
        opponent = (match.get(f"player_{1 - seat}") or {}).get("character") if seat in (0, 1) else None
        if str((row.get('context') or {}).get('opponent', '')).startswith('passive:'):
            opponent = 'passive_marisa'
        if row.get('role') in ('MarisaGod', 'MarisaPassive'):
            opponent = 'passive_marisa' if row['role'] == 'MarisaPassive' else 1
        elif row.get('role') in ('YoumuGod', 'CirnoGod'):
            opponent = (row.get('context') or {}).get('opponent_character')
        games.append(dict(game=index, opponent=opponent, reward=scalar((row.get("episode") or {}).get("r")),
                          dealt=dealt, taken=taken,
                          net=dealt - taken if dealt is not None and taken is not None else None,
                          win=win, hits=scalar(parts.get("hits")), frames=scalar(row.get("frame")),
                          timeout=outcome == "time_limit",
                          timeout_margin=(row['hp'][seat] - row['hp'][1-seat]
                                          if outcome == "time_limit" and seat in (0, 1)
                                          and len(row.get('hp', [])) == 2 else None),
                          role=row.get('role'), **card_metrics(row)))
        if bo3:
            games[-1].update(bo3_result_metrics(row))
            games[-1]['bo3'] = bo3_match_detail(row)
            games[-1]['net'] = scalar(row.get('signed_net_hp'))
    cycles = report["cycles"]
    pressure = []
    for row in cycles:
        audit = row.get("pressure_churn") or {}
        if audit.get("sampled", 0):
            pressure.append(dict(step=row["transitions"], violations=audit.get("violations"),
                                 penalty=audit.get("mean_minibatch_penalty")))
    validation = {}
    if probe and probe.is_file():
        validation.update({row["step"]: row for row in json.loads(probe.read_text(encoding="utf-8"))})
    final = report.get("fixed_validation") or {}
    for key, step, game in (("before", 0, 0),
                            ("after", cycles[-1]["transitions"] if cycles else 0, len(games))):
        group = (final.get(key) or {}).get("groups", {}).get("hit_combo")
        if group:
            validation[step] = dict(step=step, game=game, accuracy=group["accuracy"],
                                    labels=group["labels"], nll=group["nll"], source=key)
    current={};stamp=(run/'report.json').stat().st_mtime
    progress=run/'progress.json'
    if progress.exists() and progress.stat().st_mtime>=stamp:
        current=read_json(progress);stamp=progress.stat().st_mtime
    history_points={}
    scalar_parents = [] if current_stage_only else report.get('scalar_parents',[])
    for folder in scalar_parents+[str(run)]:
        for point in scalars(Path(folder)):history_points[point['step']]=point
    completed = current.get('cumulative_completed', report.get('cumulative_completed'))
    if completed is None:
        completed = len(games)
    elif current_stage_only and 'additional_games' in report:
        completed -= report['parent_games']
    completed = max(completed, len(games))
    if after_game:
        boundary = report
        while boundary.get('parent_games', 0) > after_game:
            boundary = read_json(Path(boundary['parent']) / 'report.json')
        if boundary.get('parent_games') != after_game:
            raise ValueError('Chart start must match a recorded continuation boundary')
        cutoff = boundary.get('initial_transitions')
        if cutoff is None:
            parent = read_json(Path(boundary['parent']) / 'report.json')
            if parent.get('cumulative_completed') != after_game:
                raise ValueError('Parent does not match the chart boundary')
            cutoff = parent['cycles'][-1]['transitions']
        history_points = {step: point for step, point in history_points.items() if step > cutoff}
        games = games[after_game:]
    lanes, weights = lane_matchups(run, current.get('phase', report.get('phase', 0)))
    return dict(name=run.parent.name if run.name=='train' else run.name,path=str(run),
                status=current.get('status',report['status']),pid=report.get('pid'),
                target=report.get('student_games_target',report.get('budget')),games=games,pressure=pressure,
                match_format='bo3' if bo3 else None,
                round_limit_frames=report.get('round_limit_frames') if bo3 else None,
                completed=completed, lanes=lanes, draw_weights=weights,
                phase=report.get('phase'), role=report.get('role'),
                resume_at=report.get('resume_at'),summary_games=report.get('summary_games',1),
                scalars=[history_points[s] for s in sorted(history_points)],
                validation=[validation[s] for s in sorted(validation)],report_mtime=stamp,
                steps=current.get('transitions',cycles[-1]['transitions'] if cycles else 0))


def probe_loop(run, output, every):
    """Load completed checkpoint writes only, with the trainer's own holdout contract."""
    from train_factual_churn_audit import Data, FactualData, PREP, FactualHistoryPPO, score, sha, torch

    torch.set_num_threads(1)
    rows = json.loads(output.read_text(encoding="utf-8")) if output.is_file() else []
    data = None
    while True:
        try:
            report = read_report(run)
            if report["status"] in {"PASS", "FAIL", "ANALYZING"}:
                return  # The trainer publishes its own final validation.
            cycles = report["cycles"]
            games = len(report["training_games"])
            baseline = not any(row["step"] == 0 for row in rows)
            due = games // every > max((row["game"] // every for row in rows), default=0)
            if report.get("observation_width") != 1547:
                raise ValueError("Checkpoint probe requires the factual 1547 PPO report")
            if report.get("heldout_games") and (baseline or due and cycles and cycles[-1]["full_rollout"]):
                step, updates = (0, 0) if baseline else (
                    cycles[-1]["transitions"], cycles[-1]["updates"])
                path = run / ("initial.zip" if baseline else f"phase-{report['phase']}/latest.zip")
                if data is None:
                    raw = Data()
                    if sha(PREP / "report.json") != report["factual_report_sha256"]:
                        raise ValueError("Factual validation features differ from the trainer's")
                    if not set(report["heldout_games"]) <= set(raw.validation):
                        raise ValueError("Probe games are outside the fixed validation split")
                    data = FactualData(raw, PREP)
                stamp = path.stat().st_mtime_ns
                model = FactualHistoryPPO.load(path, device="cpu")
                if (stamp == path.stat().st_mtime_ns
                        and (model.num_timesteps, model._n_updates) == (step, updates)):
                    metrics, _ = score(model.policy, data, report["heldout_games"], "cpu")
                    group = metrics["groups"]["hit_combo"]
                    rows.append(dict(step=step, game=0 if baseline else games, source="checkpoint", **group))
                    temp = output.with_suffix(".tmp")
                    temp.write_text(json.dumps(rows, allow_nan=False), encoding="utf-8")
                    temp.replace(output)
        except (OSError, ValueError, KeyError, EOFError) as error:
            print(f"Validation probe waiting: {error}", flush=True)
        time.sleep(15)


def serve(run, port, probe, *, current_stage_only=False, after_game=0, follow_controller=None):
    cache={}
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            nonlocal run
            if follow_controller is not None:
                active = read_json(follow_controller).get("active")
                if active:
                    selected = Path(active).resolve()
                    if not selected.is_relative_to(follow_controller.parent.resolve()):
                        self.send_error(503, "Controller run escaped its directory")
                        return
                    if (selected / "report.json").is_file():
                        run = selected
            if self.path == "/":
                body, content_type, status = PAGE.read_bytes(), "text/html; charset=utf-8", 200
            elif self.path == "/api/metrics":
                content_type = "application/json"
                try:
                    paths=[run/'report.json',run/'progress.json']+list(run.glob('phase-*/scalars/progress.csv'))
                    paths.extend(run.glob('scalars-*/progress.csv'))
                    paths.extend(run.glob('weather-records/*/weather.jsonl'))
                    paths.extend(run.glob('phase-*/student-episodes.jsonl'))
                    if probe:paths.append(probe)
                    stamp=tuple((str(p),p.stat().st_mtime_ns) for p in paths if p.exists())
                    if cache.get('stamp')!=stamp or time.monotonic()-cache.get('checked_at', 0)>2:
                        cache['body']=json.dumps(snapshot(run,probe,current_stage_only=current_stage_only,after_game=after_game),
                                                 allow_nan=False).encode()
                        cache['stamp']=stamp
                        cache['checked_at']=time.monotonic()
                    body=cache['body']
                    status = 200
                except (OSError, ValueError, KeyError) as error:
                    body = json.dumps({"error": str(error)}).encode()
                    status = 503
            else:
                self.send_error(404)
                return
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path, help="PPO run with a report.json")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--current-stage-only", action="store_true",
                        help="Display only games and metrics produced by this run")
    parser.add_argument("--probe-output", type=Path, help="Optional JSON output outside the monitored run")
    parser.add_argument("--probe-every", type=int, default=10, help="Completed games between probes")
    parser.add_argument("--after-game", type=int, default=0, help="Plot only after this continuation boundary")
    parser.add_argument("--follow-controller", type=Path, help="Follow active stages from an existing local controller status")
    args = parser.parse_args()
    if args.after_game < 0 or (args.after_game and args.current_stage_only):
        parser.error("--after-game requires a nonnegative boundary and full lineage")
    run = args.run.resolve()
    if not any(run.is_relative_to(p.resolve()) for p in (RUNS,Path('P:/SokuRL/runs'))) or not (run / "report.json").is_file():
        parser.error("--run must identify a project or P-storage run report")
    probe = args.probe_output.resolve() if args.probe_output else None
    if probe and (not probe.is_relative_to(RUNS) or probe.is_relative_to(run)
                  or probe.suffix != ".json" or args.probe_every <= 0):
        parser.error("Use a separate JSON output under rl/runs and a positive probe interval")
    with serve(run, args.port, probe, current_stage_only=args.current_stage_only, after_game=args.after_game, follow_controller=args.follow_controller) as server:
        if probe:
            probe.parent.mkdir(parents=True, exist_ok=True)
            Thread(target=probe_loop, args=(run, probe, args.probe_every), daemon=True).start()
        print(f"http://127.0.0.1:{server.server_port}/", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
