"""Bounded benchmark launcher. Only this process tree installs the experiment."""
import os
from pathlib import Path
import runpy


def run():
    root = Path(__file__).resolve().parents[2]
    runpy.run_path(str(root / "rl/run.py"))["configure"]()
    import train_target_card_bo3 as trainer
    import dual_probe

    if not __debug__:
        raise RuntimeError("This diagnostic requires Python assertions")
    dual_probe.par.serve = dual_probe.serve
    dual_probe.b2ppo.ReadySampler = dual_probe.Probe
    if __name__ != "__main__":
        return
    parser = trainer.build_parser()
    parser.add_argument("--compare-with", type=Path, help="Verify against the solo output directory")
    args = parser.parse_args()
    baseline = vars(args).pop("compare_with")
    if (args.resume or args.initial_checkpoint is None or args.split_seat_readers
            or (args.lane_count, args.sampler_workers, args.b2ppo_stage, args.learner_device,
                args.max_cycles, args.single_role, args.passive_profile, args.seed, args.matches)
            != (6, 6, 2, "cuda", 4, "MarisaGodToPassive", "responsive_keepaway", 2026120404, 12)):
        parser.error("Use the fixed four-cycle configuration in the experiment README")
    if baseline is not None:
        for lane in range(6):
            if not (baseline / f"lane-{lane}.json").is_file():
                parser.error(f"Missing baseline trace for lane {lane}")
        os.environ["DUAL_BASELINE"] = str(baseline.resolve())
    args.profile_sampling = True
    os.environ.update(DUAL_MODE="verify" if baseline is not None else "solo",
                      DUAL_PATH=str(args.output.resolve()),
                      DUAL_INITIAL=str(args.initial_checkpoint.resolve()))
    trainer.run(args)


if __name__ in ("__main__", "__mp_main__") and os.environ.get("SOKURL_DUAL_HELPER") != "1":
    run()
