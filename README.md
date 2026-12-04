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

Double-click `MATCH/start_match.cmd` to open the launcher. Select the original
TH123 1.10a `th123.exe`, choose a model and seat, and click **Launch game**.
The panel shows startup errors and the paths to session logs and replays.
**Verify configuration** checks the original executable's pinned SHA-256,
the adjacent game archives, the selected model bundle and the patch files.

Place a checkpoint and its matching environment in `MATCH/models/<name>/`.
Use `model.zip` and `environment.yaml`. **God AI (Marisa)** is also available
in the same list. It uses the original Lua strategy from the community assets
listed in `rl/config/rules/original.yaml` and needs no checkpoint. It runs every
game frame, so the **Sample model actions** switch applies only to checkpoints.
The launcher refreshes the list with
**Refresh**. **Save configuration** writes English settings to `MATCH/config.toml`.
Use `config.example.toml` as a template for editing settings by hand.
`MATCH/start_match.cmd --check` runs the same preflight without the panel.

At the original title screen choose **VS PLAYER**. Use the game's controls to
select both characters, decks, stage and music. Select Marisa in the configured
model seat. The model takes over that seat at frame zero. A character mismatch
shows a warning and returns both seats to native control for that match.
The original postmatch flow starts after two small-round wins, and the model
starts the next local VS match with fresh LSTM state for PPO or a new Lua
controller for God AI.

During model-controlled play, use arrows to move, Z/X/C to attack, A for D
movement, and S/D to change or use cards. **Disable cards** suppresses card
inputs during takeover. PPO5000 and PPO2900 have no card-casting actions;
aBC20800 and aPPO800 use cards. The model catalog restricts each option to
its supported card mode. F6 pauses or resumes takeover. F10 closes the session.

MATCH runs a private copy in the configured session directory. It enables only
the MATCH Bridge and stores replays and reports alongside the copy. It uses the
project Python environment and the existing frozen RL inference worker. The
source game installation and training deployment are separate. If the patch
files are missing, run `MATCH/build_patch.cmd` with the supported SWRSToys
`d3d9.dll` path as its optional argument. The build requires the project's
existing Win32 MSVC, CMake and SokuLib setup and installs into `MATCH/patch/`.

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

### Parallel seat reads for paused games

The four-lane mixed BO3 trainer can opt into `--split-seat-readers`.
The existing sampler reads P1 and a dedicated process reads P2. Each seat
includes its own objects and previous-frame state. The sampler checks the
response sequence, segment and frame before merging the shared buffer.
It owns game stepping and drains combat events once. The default reader
remains single-process. This mode requires full shared observations and
does not support branch restoration or compact transport.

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
