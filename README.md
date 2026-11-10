# SokuRL

CPU-based control of the original Touhou Hisoutensoku 1.10a engine. Platform
provides native Bridge state/events, frame input and stepping, multi-instance
process control, reset, replay/image facilities and reusable worker transport.
It is not an independent game simulator or GPU implementation.

This repository maintains two modules in one checkout:

- `platform/`: the original-engine Bridge, processes, input, state/events,
  stepping, Reset and replay services. It remains independent of RL libraries.
- `rl/`: observations, policies, BC/PPO, opponents and evaluation. See
  [the learning module README](rl/README.md) for current training and results.

The dependency is `rl -> sokurl_platform -> Bridge -> TH123`. The folders remain
separate; legacy `platform` and `RL` branches are retained as historical source
lines. Current integrated development is on `codex/unified-platform-rl`.
Game installations, datasets, weights and local evidence do not belong in Git.

## Platform Layout

| Path | Purpose |
| --- | --- |
| `platform/src/sokurl_platform/` | Canonical Python SDK implementation |
| `platform/native/` | Win32 Bridge and optional x64 HostBench source |
| `platform/tools/` | Compatibility CLI/import facades and deployment helper |
| `platform/scripts/` | Existing build/bootstrap/verification entries |
| `platform/config/`, `patches/`, `scenarios/` | Runtime contracts and reusable setup |
| `platform/tests/` | Offline tests and small self-contained fixtures |
| `platform/build/` | Local CMake workspaces and retained DLLs; not source |
| `platform/runs/`, `logs/`, `reports/` | Local diagnostic evidence and collection metadata |

The current Bridge is `platform/build/bridge/Release/SokuRLBridge.dll`.
Generated outputs, private games and local documents are excluded from Git.
Historical replay-selection metadata stays at the paths used by its audit tools;
cleanup does not move runtime dependencies or introduce directory links.

## Requirements

- Windows and a legally supplied TH123 1.10a installation.
- Python3.11 x64; the existing local environment uses .venv/python.exe.
- MSVC, a Windows SDK and CMake for native builds; injected DLLs are Win32/x86.
- SokuMods/SokuLib and the pinned dependencies in platform/config/dependencies.lock.json.

Game files, third-party packages, compiled DLLs, private configuration and local
evidence are external resources, not included in this repository's source release.
Original th123.exe MD5: DF35D1FBC7B583317ADABE8CD9F53B2E.
Do not overwrite the original EXE or DAT files to install the Bridge.

## Python Setup

Prepare a Python3.11 x64 virtual environment first. A standard Windows venv may
use .venv/Scripts/python.exe; substitute its actual interpreter below. Do not
recreate an existing working environment merely to match the example path.

```powershell
.\.venv\python.exe -m pip install -e "./platform[dev]"
# Optional learning dependencies:
.\.venv\python.exe -m pip install -e "./rl[ppo,god,dev]"
```

Platform's package is sokurl_platform, not platform; it does not depend on
PyTorch, Gymnasium, SB3 or the RL package. Source-only tools also work through
platform/tools entries. No change to a global editable registration is needed.
Clean-machine installation has not been independently certified by the local
migration tests; dependency versions and native resources must still be prepared.

## Native Build And Resources

Review platform/config/dependencies.lock.json and the existing bootstrap/verify
scripts before preparing third-party sources. The bootstrap can clone/check
submodules and apply a pinned patch: do not run it against modified assets blindly.

```powershell
.\platform\scripts\build_bridge.cmd
.\platform\native\BridgeTools\build_host.cmd
.\.venv\python.exe -B -m pytest platform/tests -q -p no:cacheprovider
```

Build outputs: platform/build/bridge/Release/SokuRLBridge.dll (x86), and the
optional platform/native/BridgeTools/build/HostBench.dll (x64 Python-side helper).
Building is separate from deployment. MSVC/CMake paths can be supplied through
the existing build script's environment overrides.

Default runtime resources are th123_jp/ and third_party/ in the workspace root.
SOKURL_GAME_DIR can select another prepared game installation. Match the game,
loader and module versions; simply compiling a DLL does not install a working
runtime. Use platform/tools/BridgeDeployment.psm1 for controlled temporary Bridge
deployment: backup, hash check and finally restoration. It refuses existing game
processes and evidence collisions; verify recovery after interruption.

## Public Interfaces

- sokurl_platform.bridge_shared: Bridge state, frame/control interface and ABI types.
- sokurl_platform.command_input: shared input programs and command execution.
- sokurl_platform.native_batch.NativeGameBatch: raw multi-instance state/step/reset.
- sokurl_platform.batch.EngineBatch: shared scheduler with caller-supplied adapters.
- sokurl_platform.transport.WorkerConnection: generic worker transport.
- Native readers, combat events, replay codecs, images and resource locators live
  in the same package. Legacy tools entries delegate rather than copy their bodies.

A raw batch caller must explicitly configure the required runtime switches.
In particular, fresh-reset validation requires SOKURL_FRESH_RESET=1 at game
startup as well as Clear/cards-disabled configuration; a Python flag cannot
retroactively enable a DLL capability. No normal simulation falls back to an
approximate rewritten engine.

## Local Human vs Policy

Copy `MATCH/config.example.toml` to `MATCH/config.toml` on a fresh checkout.
Set `model.checkpoint`, the matching `model.environment`, and model seat `P1`
or `P2`. Double-click `MATCH/start_match.cmd` to play. Run
`start_match.cmd --check` to validate configuration without opening a game.
The checkpoint, TH123 assets and environment are local dependencies.

The launcher opens normal local character selection. The model's seat confirms
Marisa automatically; the player chooses their own character, deck, stage and
music. `game.human_character` sets the player's initial character. The actual
model-side character is checked at every match entry; a mismatch displays a
Chinese warning and releases takeover without closing the game.

Focus the game during battle: arrows move, Z/X/C are A/B/C, and A is D movement.
S/D are card change/use. Native menus use the game's profile bindings.
`game.disable_cards = true` disables both sides' card inputs; `false` permits
them. The current 63-command model has no card-casting actions, even when cards
are enabled for the human. F6 pauses/resumes takeover; F10 closes the session.
Losing window focus pauses model-controlled battle simulation.

A small-round KO does not stop takeover. The native engine's round scores
determine the whole-match result. At the deciding frame the worker consumes
the final observation, releases both input leases and restores the original
game loop. Postmatch dialogue, replay saving and return to selection then belong
to TH123. The game remains open. Starting the next match creates a fresh worker
session at real frame zero, clearing LSTM memory, command execution and history.

Platform owns process/input/lifecycle transport and has no Torch dependency.
The external `rl/tools/human_policy_worker.py` owns current factual-history
1547D observations, 63 commands and frozen model inference. Histories/execution
advance every native frame; the Actor LSTM advances once per 4F. Slow inference
slows simulation instead of skipping observations. Normal background rendering
and audio remain enabled; observation capture uses the existing state-only path
and does not require an RGB readback on every frame.

This flow requires the opt-in human-session Bridge built from
`platform/native/SokuRLBridge`. Its lifecycle mapping is separate from ABI12;
training uses the existing default-off path. On this machine the dedicated DLL
is `P:/SokuRL/runtime-assets/human-match-bridge/SokuRLBridge.dll`. Build with the
existing Win32 Bridge build entry and pass `--bridge` to select another build:

```powershell
.\.venv\python.exe -B platform/tools/human_vs_policy.py --checkpoint P:/SokuRL/models/PPO5000_261110/model.zip --environment P:/SokuRL/runs/<source-run>/environment.yaml --ai-seat 1 --bridge P:/SokuRL/runtime-assets/human-match-bridge/SokuRLBridge.dll
```

Game copies and reports are under `P:/SokuRL/runs/human-match-*`; source models
and the original installation are preserved. The completion cleaner removes
owned immutable archive links. Closing a session closes only its own game and
worker. `--direct-battle` retains the earlier bounded transport test mode;
`--smoke-inputs`, `--headless` and `--smoke-round-frames` require that explicit
mode and a bounded `--max-frames`. These commands never train a model.

## Verification And Limits

An opt-in original CPU launch is available through Platform's existing
`sokurl._launch_vs_group_from_title(..., native_cpu=True)`. It selects native
VS COM with the externally controlled player on the left and original CPU on
the right. Controlled steps never overwrite the CPU player's inputs. The
default remains VS Player. Original REP recording remains disabled for CPU.
Snapshot-free CPU resource-reuse reset has a separate opt-in:
`SOKURL_NATIVE_CPU_FRESH_RESET=1` together with `SOKURL_FRESH_RESET=1`,
headless non-image observations, cards disabled, Marisa-left/Reimu-right.
The Bridge and launcher reject unsupported combinations; rebuild the Win32
Bridge before using this capability. It reuses the existing native arena
exit/start path, not a frame-zero snapshot. Two-instance tests cover alternating
seeds, RNG and 1024-frame new-process parity, neighbor isolation, and KO reset.
These are bounded validation results, not all-character or unbounded-run proof.
With cards disabled, this mode supplies empty decks for both players, rather
than assuming physical key suppression constrains the CPU. CPU difficulty is
inherited from the game configuration; no highest-difficulty claim is made.
RL's dedicated native CPU worker exposes the scoped reset. See `rl/README.md`
for the takeover configuration; ordinary VS Player defaults are unchanged.

Native REP recording is an explicit, separate mode. EngineBatch recording adapters
launch with `SOKURL_ORIGINAL_REPLAY_RECORDING=1`; ABI12 capability mask `0x2` confirms
the protection is active. Until the original input record deque becomes nonempty,
controlled requests remain neutral. The engine, not early direct player-key
overwrites, then performs input latching and release-edge calculation. Ordinary
training/control defaults remain unchanged. Use the matching card/weather setup
for playback; file export alone is not a fidelity verdict. RL checkpoint review
orchestration and its reversible deployment entry are documented in `rl/README.md`.

Offline tests cover layouts, codecs, command programs, interfaces and dependency
boundaries. Native verification requires an installed game and reversible DLL
deployment; no game is started by the offline command above.

Known tested scope includes state-only same-seed reset, partial new-seed reset,
same-PID reuse and four-instance isolation. These bounded cases do not prove every
character, weather, replay or hidden-state path. Fresh-reset RGB parity and
official recording across fresh reset are not verified. NativeGameBatch's raw
adapter explicitly rejects recording; learning-specific adapters are separate.

When reporting results, record the Platform commit, dirty state, Bridge ABI,
game/resources and input/configuration. Do not equate a successful build or short
PPO smoke test with gameplay coverage or policy improvement.

### Opt-In Compact Observation

The x86 Bridge can expose a separate Compact Observation ABI 2 mapping through
`sokurl_platform.compact_observation.CompactClient`. Set
`SOKURL_COMPACT_OBSERVATION=32` or `48` before launch; leave it unset for the
unchanged diagnostic path. `SOKURL_COMPACT_FAST=1` additionally decimates hashes
and ring records only where full checkpoint history, tracing or recording does
not require them. Full snapshots can be requested while paused; validity is
explicit and an omitted hash is never the previous frame's hash.

This bounded capture covers the existing Reimu/Marisa fields, complete object
lists up to 1024, and current geometry. Student capacity overflow is reported;
the original 64-object RawFrameState/ABI 12 is unchanged. Other characters are
not supported by this compact schema. Consumers must reject stale/version-mismatched
captures and unsupported combinations. No new Hook sites or unknown offsets
are introduced. Default 0/4/8F maps are current/past-motion coverage estimates,
not complete native projectile or collision execution semantics.
