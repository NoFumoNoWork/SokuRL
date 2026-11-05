"""Serve PPO telemetry on localhost, with an optional fixed-validation probe."""

import argparse
import csv
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
from threading import Thread
import time


ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "rl/runs"
PAGE = Path(__file__).with_suffix(".html")


def read_report(run):
    return json.loads((run / "report.json").read_text(encoding="utf-8-sig"))


def scalar(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def scalars(run):
    points = {}
    for path in sorted(run.glob("phase-*/scalars/progress.csv")):
        last_step = None
        with path.open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                step = scalar(row.get("time/total_timesteps"))
                if step is not None:
                    last_step = int(step)
                if last_step is None:
                    continue
                point = points.setdefault(last_step, {"step": last_step})
                for key in ("approx_kl", "explained_variance", "value_loss", "clip_fraction"):
                    value = scalar(row.get(f"train/{key}"))
                    if value is not None:
                        point[key] = value
    return [points[step] for step in sorted(points)]


def snapshot(run, probe):
    report = read_report(run)
    games = []
    for index, row in enumerate(report["training_games"], 1):
        parts = row.get("reward_parts") or {}
        dealt, taken = (scalar(parts.get(k)) for k in ("damage_dealt", "damage_taken"))
        outcome = row.get("outcome")
        seat = row.get("learner_seat")
        win = int(outcome == f"p{seat + 1}_win") if outcome and seat in (0, 1) else None
        games.append(dict(game=index, reward=scalar((row.get("episode") or {}).get("r")),
                          dealt=dealt, taken=taken,
                          net=dealt - taken if dealt is not None and taken is not None else None,
                          win=win, hits=scalar(parts.get("hits"))))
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
    return dict(name=run.name, status=report["status"], pid=report.get("pid"),
                target=report.get("student_games_target"), games=games, pressure=pressure,
                scalars=scalars(run), validation=[validation[s] for s in sorted(validation)],
                report_mtime=(run / "report.json").stat().st_mtime,
                steps=cycles[-1]["transitions"] if cycles else 0)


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


def serve(run, port, probe):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/":
                body, content_type, status = PAGE.read_bytes(), "text/html; charset=utf-8", 200
            elif self.path == "/api/metrics":
                content_type = "application/json"
                try:
                    body = json.dumps(snapshot(run, probe), allow_nan=False).encode()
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
    parser.add_argument("--probe-output", type=Path, help="Optional JSON output outside the monitored run")
    parser.add_argument("--probe-every", type=int, default=10, help="Completed games between probes")
    args = parser.parse_args()
    run = args.run.resolve()
    if not run.is_relative_to(RUNS) or not (run / "report.json").is_file():
        parser.error("--run must identify a report under rl/runs")
    probe = args.probe_output.resolve() if args.probe_output else None
    if probe and (not probe.is_relative_to(RUNS) or probe.is_relative_to(run)
                  or probe.suffix != ".json" or args.probe_every <= 0):
        parser.error("Use a separate JSON output under rl/runs and a positive probe interval")
    with serve(run, args.port, probe) as server:
        if probe:
            probe.parent.mkdir(parents=True, exist_ok=True)
            Thread(target=probe_loop, args=(run, probe, args.probe_every), daemon=True).start()
        print(f"http://127.0.0.1:{server.server_port}/", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
