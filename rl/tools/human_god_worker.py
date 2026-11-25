"""Original Marisa Lua controller for a private MATCH session."""
import argparse
from contextlib import redirect_stdout
import hashlib
import json
from pathlib import Path
import runpy
import sys
import traceback
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = '01_marisa_main.ai'


def load_policy():
    runpy.run_path(str(ROOT/'rl/run.py'))['configure']()
    from omegaconf import OmegaConf
    from soku_rl.policy.god.package import ScriptPackage
    from soku_rl.policy.god.runtime import GodPolicy

    source = OmegaConf.load(ROOT/'rl/config/rules/original.yaml').god
    package = ScriptPackage(ROOT/source.package, ROOT/source.api_source)
    episode = SimpleNamespace(observation_mode='privileged_state', decision_frames=1, latency_frames=0)
    return GodPolicy('god_ai', package, SCRIPT, episode)


class Match:
    def __init__(self, policy, seed, pid, seat):
        from game_runtime.privileged import ProcessMemory, SharedCurrentReader
        from sokurl_platform.bridge_shared import BridgeClient
        from soku_rl.policy.god.runtime import GodActor
        from soku_rl.policy.god.shared_native import SharedNativeAPI

        if seat not in (0, 1):
            raise ValueError('An explicit AI seat is required')
        self.seat = seat
        self.actor = GodActor(policy, seed, api_type=SharedNativeAPI)
        self.bridge = BridgeClient(pid)
        try:
            self.reader = SharedCurrentReader(ProcessMemory(pid))
        except BaseException:
            self.bridge.close()
            raise

    def snapshot(self, frame, segment):
        state = self.bridge.snapshot()
        if (state.run_state_name != 'PAUSED' or state.game_frame != frame
                or state.latest.segmentId != segment):
            raise RuntimeError('God AI requires the exact paused MATCH frame')
        return state.latest

    def frame(self, frame, segment):
        from soku_rl.env.encoding import decode_action
        from soku_rl.env.observation.shared_native import sanitize_native

        raw = self.snapshot(frame, segment)
        current = sanitize_native(self.reader.observe(raw, self.bridge)[self.seat])
        command = self.actor.act_observation(current)
        return dict(keys=list(decode_action(command).inputs), decision=True, action=command,
                    frame=frame, segment=segment)

    def close(self):
        try:
            self.reader.close()
        finally:
            self.bridge.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=20261109)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()

    with redirect_stdout(sys.stderr):
        policy = load_policy()
    info = dict(policy='god_ai', script=SCRIPT, policy_sha256=policy.fingerprint,
                decision_frames=1, action_encoding='logical_keys')
    if args.check:
        print(json.dumps(info))
        return

    match = None
    seed = args.seed
    try:
        for line in sys.stdin:
            request = json.loads(line)
            kind = request['kind']
            try:
                with redirect_stdout(sys.stderr):
                    if kind == 'describe':
                        result = dict(info, bridge_sha256=hashlib.sha256(Path(request['bridge']).read_bytes()).hexdigest())
                    elif kind == 'begin_match':
                        if match is not None:
                            raise RuntimeError('Previous Lua match was not released')
                        match = Match(policy, seed, request['pid'], request['seat'])
                        result = dict(attached=True, fresh_memory=True, seed=seed)
                        seed += 1
                    elif kind == 'frame':
                        result = match.frame(request['frame'], request['segment'])
                    elif kind == 'end_match':
                        if request.get('settle', True):
                            match.snapshot(request['frame'], request['segment'])
                        match.close()
                        match = None
                        result = dict(released=True)
                    elif kind == 'close':
                        result = dict(closed=True)
                    else:
                        raise ValueError(f'Unsupported God AI request: {kind}')
                print(json.dumps(dict(id=request['id'], ok=True, result=result)), flush=True)
                if kind == 'close':
                    break
            except Exception:
                print(json.dumps(dict(id=request['id'], ok=False, error=traceback.format_exc())), flush=True)
                raise
    finally:
        if match is not None:
            match.close()


if __name__ == '__main__':
    main()
