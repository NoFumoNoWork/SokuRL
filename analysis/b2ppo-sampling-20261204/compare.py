"""Recompute the published steady-state rates, or compare two benchmark directories."""
import argparse
import io
import json
import math
from pathlib import Path
import zipfile


def read(path):
    return json.loads(path.read_bytes())


def rates(rows):
    if len(rows) != 4:
        raise ValueError("Expected four batches including warm-up")
    sample = sum(row[0] for row in rows[1:])
    wall = sum(map(sum, rows[1:]))
    n = 6 * 256 * 3
    return dict(sample_rate=n/sample, rate=n/wall, per_game_fps=n*4/6/wall)


def check_model(a, b):
    import torch

    def identical(x, y):
        if type(x) is not type(y):
            return False
        if isinstance(x, torch.Tensor):
            return x.dtype == y.dtype and torch.equal(x, y)
        if isinstance(x, dict):
            return x.keys() == y.keys() and all(identical(v, y[k]) for k, v in x.items())
        if isinstance(x, (tuple, list)):
            return len(x) == len(y) and all(identical(u, v) for u, v in zip(x, y))
        return x == y

    with zipfile.ZipFile(a) as left, zipfile.ZipFile(b) as right:
        for key in ("policy.pth", "policy.optimizer.pth"):
            x, y = [torch.load(io.BytesIO(z.read(key)), map_location="cpu", weights_only=True)
                    for z in (left, right)]
            if not identical(x, y):
                raise ValueError(f"Different checkpoint contents in {key}")


def compare(solo, dual):
    rates_by_run = []
    models = []
    initial = []
    for folder in (solo, dual):
        report = read(folder / "report.json")
        if not (report["bridge_verified"] and report["native_closed"] and report["cycle_limit_reached"]):
            raise ValueError(f"Incomplete benchmark in {folder}")
        initial.append(report["initial_checkpoint"]["sha256"])
        models.append(read(Path(report["checkpoint"]["path"]))["model"])
        rates_by_run.append(rates([[c[k] for k in ("sample_seconds", "update_seconds", "refresh_seconds")]
                                   for c in report["cycles"]]))
    if initial[0] != initial[1]:
        raise ValueError("Initial checkpoints differ")
    for lane in range(6):
        a, b = [read(folder / f"lane-{lane}.json") for folder in (solo, dual)]
        if len(a) != 4 or a[-1]["submitted"] != 4096 or b[0]["stats"]["verified_native"] != 1025:
            raise ValueError(f"Incomplete trajectory in lane {lane}")
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            if any(x[k] != y[k] for k in ("submitted", "decisions", "actions", "obs", "rewards", "frames")):
                raise ValueError(f"Trajectory mismatch in lane {lane}, batch {i+1}")
    check_model(*models)
    return rates_by_run


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="*")
    args = parser.parse_args()
    if len(args.folders) == 2:
        solo, dual = compare(*args.folders)
    elif not args.folders:
        summary = read(Path(__file__).with_name("comparison.json"))
        solo, dual = [rates(summary[k]["timings_s"]) for k in ("solo", "dual")]
        for name, values in (("solo", solo), ("dual", dual)):
            for field, value in values.items():
                if not math.isclose(summary[name][field], value, rel_tol=1e-8):
                    raise ValueError(f"Unexpected {name} {field}")
    else:
        parser.error("Supply both run directories or neither")
    for k, v in solo.items():
        print(f"{k}: {v:.3f} -> {dual[k]:.3f} ({dual[k]/v-1:+.2%})")
