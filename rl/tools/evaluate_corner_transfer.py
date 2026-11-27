"""Play full-health frozen BO3s with a specialist for naturally reached corners."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from unittest.mock import patch

import train_target_card_bo3 as trainer
from soku_rl.rl.corner_finisher import CornerFinisher
from soku_rl.rl.source_stream import atomic_json
from soku_rl.rl.target_card_ppo import SHARED_TARGET_CARD_ARCHITECTURE, SharedTargetCardPolicy, TargetCardPPO


def main(run=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("named_model", "bridge", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--initial-checkpoint", type=Path, required=True)
    parser.add_argument("--corner-checkpoint", type=Path, required=True)
    parser.add_argument("--corner-checkpoint-sha", required=True)
    parser.add_argument("--bridge-sha", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--single-role", choices=("MarisaPassive", "MarisaGod"), required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh evaluation directory")
    manifest = json.loads((args.named_model / "manifest.json").read_bytes())
    if manifest["architecture"] != SHARED_TARGET_CARD_ARCHITECTURE:
        parser.error("A shared target-card general policy is required")
    receipt = args.corner_checkpoint.read_bytes()
    if sha256(receipt).hexdigest() != args.corner_checkpoint_sha:
        parser.error("Corner checkpoint receipt hash mismatch")
    checkpoint = json.loads(receipt)
    weights = Path(checkpoint["model"])
    if sha256(weights.read_bytes()).hexdigest() != checkpoint["model_sha256"]:
        parser.error("Corner checkpoint model hash mismatch")
    specialist = TargetCardPPO.load(weights, device="cpu").policy
    if type(specialist) is not TargetCardPPO.policy_type:
        parser.error("The corner checkpoint requires the ordinary target-card policy")
    finisher = CornerFinisher(specialist, args.seed)
    original_init = trainer.SlotAudit.__init__
    normal_forward = SharedTargetCardPolicy.forward
    vector = None

    def bind(audit, world, raw, *other, **kwargs):
        nonlocal vector
        vector = raw
        original_init(audit, world, raw, *other, **kwargs)

    def forward(policy, obs, recurrent, starts, deterministic=False):
        actions, values, logp, following = normal_forward(policy, obs, recurrent, starts, deterministic)
        finisher.apply(vector.slots, obs, starts, actions, logp)
        return actions, values, logp, following

    arguments = [sys.argv[0], str(args.named_model), str(args.bridge), str(args.output),
                 "--initial-checkpoint", str(args.initial_checkpoint), "--bridge-sha", args.bridge_sha,
                 "--seed", str(args.seed), "--single-role", args.single_role, "--matches", "6",
                 "--lane-count", "6", "--round-limit", "7200", "--passive-profile", "responsive_keepaway",
                 "--frozen", "--forward-buffer-guard"]
    try:
        with patch.object(sys, "argv", arguments), patch.object(trainer.SlotAudit, "__init__", bind), \
                patch.object(SharedTargetCardPolicy, "forward", forward):
            (run or trainer.main)()
    finally:
        if args.output.is_dir():
            atomic_json(args.output / "corner-transfer.json", {
                "corner_checkpoint": str(args.corner_checkpoint.resolve()),
                "corner_checkpoint_sha256": args.corner_checkpoint_sha,
                "corner_model_sha256": checkpoint["model_sha256"],
                "general_checkpoint_sha256": sha256(args.initial_checkpoint.read_bytes()).hexdigest(),
                "seed": args.seed, "counts": dict(finisher.counts),
            })


if __name__ == "__main__":
    main()
