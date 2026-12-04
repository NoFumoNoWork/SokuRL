# SokuRL Learning Module

## Overview

Set `SOKURL_STORAGE_ROOT` to an absolute directory for private game copies,
immutable game-archive caches, datasets and run output. The mixed BO3 trainer
writes under its `runs` subdirectory. On Windows, an existing legacy
`P:/SokuRL` directory remains the default. Otherwise the default is
`rl/runs/storage` in this checkout. Set `SOKURL_GAME_TEMPLATE` to a complete
game template inside this checkout or the configured storage root. The template
must include TH123 and the six archives used by the private runtime.

SokuRL trains fighting-game policies in the original **TH123 1.10a** engine.
This module owns observations, rewards, opponents, BC/PPO, evaluation and model
contracts. `sokurl_platform` owns game processes, native state/events, input
execution, Reset and replay. The dependency direction is
`rl -> sokurl_platform -> Bridge -> TH123`; RL does not contain another engine.

## Short corner-break task

From the repository root, use a fresh directory under the configured storage
root's `runs` directory. This example requests 12 episodes across six lanes.

```powershell
.\.venv\python.exe -B rl/run.py train_corner_break NAMED_MODEL BRIDGE OUTPUT `
    --bridge-sha BRIDGE_SHA256 --initial-checkpoint CHECKPOINT_JSON --matches 12
```

The reactive defender starts at either wall with 10,000 HP and 1,000 spirit.
The learner starts 600 units away. Its actor and critic see a constant 10,000
for opposing HP. The first 600 native frames begin at verified placement.
A blocked attack instance that removes more than 200 spirit earns 0.0025
once. More than 50 spirit regenerated between depleting blocks revokes all
outstanding attack awards. The first confirmed spirit crush earns 0.05.
A crush on the deadline qualifies. Surviving credits at the deadline follow
the same recovery rule as earlier frames.

After the crush the same episode continues for up to 600 more frames,
rewarding actual opposing HP loss divided by 10,000. KO ends the episode.
`report.json` records the opening, per-episode `corner_break_task`, and
`corner_break_summary` with first-break rate, first-combo damage, total
post-break damage and repeated breaks. Add `--frozen` for evaluation.
Use `--resume` and the same inputs to recover an interrupted run.

For phase-specific policy guidance, supply both `--before-break-reference CHECKPOINT_JSON`
and `--after-break-reference CHECKPOINT_JSON`. Each frozen reference follows the learner's
masked observations from episode start with its own recurrent state. Once placement is
confirmed, the first reference guides decisions through the action that breaks guard.
The next decision uses the second reference for the rest of the episode. PPO adds 0.1
times the mean teacher-to-student joint-action KL for each phase represented in the
minibatch. For autonomous evaluation, pass only `--frozen` and the student checkpoint.

For a frozen full-health Marisa BO3 with a shared target-card policy and a
trained corner specialist, run the following from the repository root.
Choose a fresh output directory under the configured storage root's
`runs` directory. The evaluator plays three paired worlds from both seats.

```powershell
.\.venv\python.exe -B rl/run.py evaluate_corner_transfer NAMED_MODEL BRIDGE OUTPUT `
    --initial-checkpoint GENERAL_JSON --corner-checkpoint SPECIALIST_JSON `
    --corner-checkpoint-sha SPECIALIST_JSON_SHA256 --bridge-sha BRIDGE_SHA256 `
    --single-role MarisaPassive --seed 2026112782
```

`MarisaGod` is also supported. At 1–500 opposing HP, within 100 units of the
edge and 160 units of the learner, the specialist starts a fresh recurrent
state for that lane. It selects actions until the opposing HP leaves that
range or a new episode starts. The general policy keeps its own history
throughout. Both use the general policy's pending-236 executor. The output
contains the native BO3 ledger and a `corner-transfer.json` with source
hashes and intervention counts. The checkpoints saved by the underlying
trainer contain the general policy weights. Replaying the combination
requires the specialist receipt as well.

To play the original Marisa God AI and the responsive passive opponent in one
full-health BO3, use `train_target_card_bo3` with
`--single-role MarisaGodToPassive --passive-profile responsive_keepaway --round-limit 7200`.
Each world seed picks one integer threshold from 4000 through 6000 inclusive.
Each round begins with God AI. Once cumulative damage to the opponent exceeds
the threshold while both fighters are alive, the passive script takes control
for the rest of the round. Healing preserves the damage already counted.
The per-match `god_to_passive` record contains the threshold, each handoff,
and the live frames controlled by each script. Add `--frozen` with an initial
checkpoint to measure coverage with a fixed student.

Training with `--passive-corner-break-credit` masks the visible opposing HP to
10000 while the passive opponent is within 100 units of either wall and within
160 of the learner. Both passive reward presets count confirmed blocks
anywhere on the stage, regardless of the current directional input.
An attack instance that removes more than 200 spirit registers one pending
entry with zero immediate reward. Regenerating more than 50 spirit between
positive spirit losses costs 0.0025 per pending entry and clears the entries.
A confirmed guard break pays +0.05 plus 0.0025 per pending entry and clears
them. Unresolved entries expire at round end without a payout.
The ordinary match clock, HP rewards and win/loss accounting still apply.
Use `--mask-passive-corner-hp` on frozen pure-passive evaluations to reproduce
the training observation. Pure God AI uses the original observation.

For the same mixed BO3 course with visible HP, train with
`--passive-no-chip-visible-hp`. During passive control, actual HP lost on a
confirmed block anywhere on the stage gives zero HP reward. True hits, armor
hits, learner damage taken, timeouts and BO3 win/loss keep their ordinary
values. The same stage-wide guard rules apply during passive control.
The round ledger records physical `signed_net_hp`, excluded
`passive_block_chip_hp` and its normalized `passive_block_chip_adjustment`.
Evaluate both pure opponents with the ordinary full-health frozen settings.

### Synchronous CPU sampling

For six full-health `MarisaGodToPassive` training lanes with visible opponent
HP, add `--sampler-workers 6 --learner-threads 4` to `train_target_card_bo3`.
Each worker handles one lane in this configuration. Each lane advances four
native frames per decision unless its own match ends earlier. Finished lanes
wait for a fresh action before the next match advances. Workers coordinate
restart quotas once per decision. One learner
runs batched inference, recurrent teacher targets and PPO updates in slot
order. For four lanes use `--lane-count 4 --sampler-workers 4`.
The sampler count can be 0 (the default in-process path), 2, 3, 4 or 6,
up to the number of lanes.
Each worker adds startup time and consumes memory.

For four `MarisaGodToPassive` training lanes with `--sampler-workers 4`,
add `--split-seat-readers` to have each sampler read one seat and start
one extra process for the other seat. This plans eight readers across
four matches. The learner still coordinates four samplers. The option
defaults to off. When enabled, `report.json` records `split_seat_readers`,
`seat_reader_processes` and `extra_reader_processes` in both `execution`
and `inputs.cpu_execution`. These counts describe the planned configuration
before any lanes retire. Use the same option when resuming.

`--learner-threads` controls PyTorch intra-op parallelism during optimization
and recurrent history refresh. Sampling uses one thread per process.
Changing this value can change floating-point results. For a bounded trial,
`--max-cycles 3` stops after three rollouts and saves a checkpoint. The
default of zero runs to the match quota. Resume checks the execution
settings and source hashes. Compare equal-sized rollouts after startup
using `sample_seconds + update_seconds + refresh_seconds` in `report.json`.

### b2PPO sampling

See the [six-lane sampling report and experimental runner](../analysis/b2ppo-sampling-20261204/README.md)
for the local-policy and dual-process benchmarks. The runner is isolated from the training defaults.

The original BC4200 policy trained through PPO5000. Two successive card
behavior-cloning architectures produced aBC and then bBC. bPPO descends
from bBC. b2PPO keeps the bPPO policy and loss and changes scheduling.

For four full-health `MarisaGodToPassive` lanes with visible opponent HP, use
`--lane-count 4 --sampler-workers 4 --b2ppo-stage 1` to batch whichever lanes
are ready. For six lanes, use `--lane-count 6 --sampler-workers 6` with
the same stage options. Each lane runs its own four-frame decisions. The learner commits
results in logical step and slot order. A fast lane can have up to eight
uncommitted decisions. Restarts share the existing match budget. After a
retirement, surviving lanes keep any ahead-of-row decisions for the next
rollout under the same weights. Every full rollout drains all lanes before
the PPO update. Batch composition depends on timing and can change sampled
actions even with identical seeds.

Use `--b2ppo-stage 2` with `--passive-corner-reference` to also run the
frozen teacher on a separate thread. The learner waits for all targets
before optimization and for pending teacher work before lane retirement.
Stage 0 (default) uses synchronous sampling. Keep the stage when resuming.
`--profile-sampling` records worker and barrier timing for the synchronous
baseline or batch counts and queue depths for b2PPO. Stage 2 also reports
teacher work and waiting time. Overlapping times are included in sampling.

For a six-lane CUDA learner add
`--lane-count 6 --sampler-workers 6 --b2ppo-stage 2 --learner-device cuda`
to a mixed training command with a passive corner reference. The default
learner device is `cpu`. Keep the same learner device for a resume. CUDA
requires a compatible PyTorch build and an accessible GPU. There is no
automatic fallback.

The sampler and frozen teacher stay on CPU. Each completed rollout transfers
teacher targets once. PPO updates and recurrent history replay run on CUDA.
The learner resets only the initial states flagged by each recurrent sequence.
An internal reset uses the standard recurrent loop. Updated weights and Adam
state return to CPU before checkpointing or the next rollout. Checkpoints
retain the existing CPU model format. Floating-point and sampling differences
can change trajectories. The cycle's `update_seconds` includes publication.
`cuda_update` records publication time and peak PyTorch allocation for the
update. The initial CUDA setup contributes to process wall time.

### Pressure trajectories

Add `--pressure-chain-credit passive` to `train_target_card_bo3` for the
passive part of MarisaGodToPassive or for MarisaPassive. Use
`--pressure-chain-credit all` for the entire BO3, including normal opponents.
Omit the flag for existing training behavior. This option replaces the guard
reward in either passive preset and leaves its HP and observation settings
unchanged. Keep it off during frozen evaluation.

Confirmed blocking starts a chain at the first positive spirit loss. A break
pays 0.05 once. More than 50 spirit regenerated between effective contacts
ends the chain and costs 0.0025 once if cumulative loss exceeded 200.
A damaging unblocked hit or round end closes open pressure without a bonus
or penalty. Normal HP and match rewards remain separate.

For the actor, the break window ends at the last contributing attack launch.
Half the reward goes to the finishing launch when writable. The rest is
shared across eligible decisions, including linked starters and movement.
A gap penalty applies only to decisions made after the last confirmed
loss. Decisions that launch another attack are excluded, including launches
accepted during a forced continuation in the same rollout. When windows
overlap in one rollout, decisions credited for a break are exempt from gap penalties.
The guard trace propagates within those decision windows. Forced primary
continuations receive no share. Value targets retain the actual settlements.
At a rollout boundary only the current suffix is writable. The cycle report
counts clipped prefixes and cases without a writable action.

Each phase writes `pressure-chains-N.jsonl` with sampled actions, accepted
transitions, attack instances, contacts, allocation weights and pre-normalization
advantages. An attack maps to the latest free decision at its accepted launch,
with unlinked contacts marked separately and ineligible as finishers. This is a temporal
estimate. The log does not establish causal responsibility for each input.

For archived single-round Lua teachers, run
`./.venv/python.exe -B rl/run.py extract_guard_demonstrations <archive> <new-output.json>`.
The output indexes the original 4-frame observation history. Use the complete
history for recurrent inference and score only the paired `steps` and `targets`
in each episode. The first successful pressure chain supplies targets.
Earlier gaps remain in the segment list for audit. A high jump can resolve
a conflicting movement label only with the corresponding native transition
and a matching directional D command at submission.

To evaluate independent six-match batches concurrently on Windows, start a
separate trainer process for each batch. Use `--frozen --lane-count 6 --matches 6`
with its original checkpoint, opponent and master seed. Add
`--frozen-cohort-scope GAME_PATH --frozen-cohort-manifest MANIFEST.json`.
All processes use the same manifest with schema `frozen_evaluation_cohort_v1`
and a `jobs` array. Each job pairs an absolute `output` directory directly
under the storage root's `runs` directory with an absolute private `game`
directory. Concurrent batches need distinct game directories. Finished slots
can be reused. Keep all six lanes of a batch together to preserve its action
sampling sequence. Each process verifies the ownership of other active games,
records the manifest digest, and checks that its own native games closed.

For a pool that assigns the next batch to whichever slot finishes first,
use schema `frozen_evaluation_pool_v2`. Its `outputs` array lists the
individual batch output directories and its `games` array lists the private
runtime directories. When dispatching a batch, pass the available directory
as `--frozen-cohort-scope`. Resuming a started batch reuses its recorded slot.

For a KL warm start on this course, add `--passive-corner-reference CHECKPOINT.json`.
The frozen teacher receives the student's decision history with opponent HP set
to 10000. The student sees the real HP. When passive control is active and the
opponent holds back within 100 of either wall and 160 of the student, PPO adds
the forward KL over the complete packed action distribution, including cards.
After a real guard break, the reference resumes on the next successful block
or resets at the next small round. `--passive-corner-reference-coef` defaults
to 0.1 when a checkpoint is supplied. Each cycle records the sampled gates,
eligible training rows by wall and summed KL in `passive_corner_reference_kl`.
An independent continuation from the saved student can omit the reference.

To finish a partially played six-lane course, start a new no-reference output
with the original seed and total quota. Pass the
stopped run's `report.json` to `--fixture-prefix-report` and its exact
checkpoint to `--initial-checkpoint`. The new game ledger includes the
inherited matches and continues each lane's actual match ordinal. The
new cycle and reset logs cover only the continuation. The `fixture_prefix`
receipt identifies the source run, its teacher configuration, the starting
student, the model and RNG at the boundary, and all six inherited lane counts.

The current research question is how to retain useful recorded combat skills
while PPO learns better timing, positioning and damage exchange. Two related
investigations remain distinct:

- **BC-to-PPO transfer:** completed PPO/reference experiments improved damage
  temporarily, then showed selective choice/spacing drift and weaker combat.
- **Explicit position history:** BC experiments add past positions through either
  a pre-LSTM feature connection or an Actor residual. These test representation
  and supervised learning; their offline results do not establish combat gains.

The current BC run uses **1547 observations, 63 command actions and Actor/Critic
LSTM-256 modules**, with choices on 4F streams. It adds factual position and
native animation history to the 1481D current-state baseline. The 1511D/1506D
position-only variants below are completed historical comparisons, not active
training jobs. Existing PPO variants have explicit contracts; a `.pt` history
Actor must not be loaded as a generic SB3 ZIP.

**Source and artifacts.** Formal BC/PPO, reference, data and sequence helpers are
tracked in the source snapshot. TH123, pinned Lua/community dependencies,
datasets, trained models and local experiment records remain external. Source
availability is not a claim that a clean machine can train without those assets.

## Current Architecture

### Current-state observation: 1481 floats

`DangerLayout(special_slots=0, combat_state=True, current_only=True)` defines:

| Component | Dimensions |
| --- | ---: |
| Current facing/animation summary | 8 |
| Two fighter records, 142 each | 284 |
| World frame/time/weather/stage/music | 7 |
| Input-executor context | 4 |
| Object/coverage status | 4 |
| Combat-state indicators | 22 |
| Danger field: 3 horizons x 16 rows x 24 columns | 1152 |
| **Total** | **1481** |

Each fighter record contains 20 numeric fields, four category values, 64 explicit
flag bits and 54 card/skill/special array values. The numeric fields include world
position, velocity, HP, spirit, hitstop/timestop and native Combo/resource values.
The 22 indicators describe observed reaction, guard, tech, attack, air, hitstop,
time stop and Combo hints for both players, plus executor activity. They are
descriptive features, not an exact FREE/CANCEL or remaining-recovery oracle.

The student has **no individual projectile slots** in this profile. Projectile
attack geometry contributes to the facing-relative danger field at 0/4/8F.
Future channels project observed motion and swept rectangles; they are coverage
estimates, not damage probabilities or exact projectile simulation. Omitting
student object tokens does not mean the runtime or Lua opponent stops reading
objects. The current-only profile also omits the older explicit 8F input-history
array; its recurrent policy maintains memory across the actual episode instead.

Implementation: `rl/danger_contract.py`, `rl/danger_tokens.py`,
`rl/combat_context.py`, and `env/observation/danger_field.py` under `src/soku_rl/`.

### Spatial encoder, recurrent policy and current-state bypass

The shared `DangerTokenFeatures` encoder produces one context token, two fighter
tokens and 24 danger-patch tokens. Each 4x4 patch spans all three horizons.
Tokens have width 64; a two-layer, four-head spatial Transformer with feedforward
width 128 and zero Dropout produces a 128D state feature through Linear/Tanh.

Actor and Critic then use **independent single-layer LSTM-256 modules**, followed
by their own `[128, 128]` MLPs. They share spatial features, not recurrent state.
Each environment lane has separate hidden/cell states, reset at episode starts.
The Actor emits 63 logits; the Critic emits one value.

An existing Actor-only `NormalizedCurrentStateBranch` bypasses the Transformer
and LSTM. Its 240 inputs combine normalized fighter variables, action/character
embeddings, flags, relative geometry and executor/combat context. Its network is
`240 -> 128 -> 64 -> 63`, with GELU and a 64D LayerNorm before the final Linear.
Its logits are added to the main Actor logits before masking. This is the
current-state BC residual; it is separate from the new position-history branch.

Implementation: `rl/recurrent_action63.py`, `rl/state_residual.py`;
configuration: `config/action63_lstm256.yaml`.

### Current factual-history Actor: 1547D

The input is `1481 + 6 * 10 + 6 = 1547`. At native offsets
`0, -6, -12, -24, -36, -60F`, each record stores both players' **actual**
`x, y, act, act_block, animation frame`, plus one validity bit per time.
These are observed animation states, not past policy decisions. The 2048-entry
native action vocabulary has 16D embeddings; normalized coordinates/stages and
validity produce 246 features. A `246 -> 64 -> 128` MLP with GELU adds to the
Actor MLP's 128D output before the original 63-action head. The existing
current-state logit residual remains a separate path. Missing pre-bout history
is zero with validity false; all used frames are causal and seat-aligned.

The spatial encoder and Critic-exclusive parameters are frozen for this BC.
Actor LSTM/MLP/head, history encoder and current-state branch are trainable.
`action_state_history_bc.py` owns the independent
`factual_action_history_actor_bc1547_v1` checkpoint schema. Loading also verifies
the recorded BC1600 architecture/source hash; saving the small Actor wrapper
alone does not remove that dependency. `factual_history_ppo.py` supplies the typed
live-history PPO adapter; rollout and checkpoint contracts must match explicitly.

### Historical position-only BC variants

Let `T(s)` be the 128D spatial feature, `M` the Actor MLP, `W` the 63-action head
and `R(s)` the existing current-state logit residual:

```text
Control:
  h = ActorLSTM(T(s) + H30(position history))
  logits = W(M(h)) + R(s)

Actor residual:
  h = ActorLSTM(T(s))
  logits = W(M(h) + H25(past positions)) + R(s)
```

| Variant | Time offsets, native frames | Added input | History encoder | Connection |
| --- | --- | ---: | --- | --- |
| Pre-LSTM control | 0, -6, -12, -24, -36, -60 | 24 coordinates + 6 validity bits = 30 | 30 -> 64 -> 128 | Add before Actor LSTM |
| Actor residual | -6, -12, -24, -36, -60 | 20 coordinates + 5 validity bits = 25 | 25 -> 64 -> 128 | Add after Actor MLP-128, before action head |

Each time contributes both players' world x/y. Both encoders are **two Linear
layers with GELU between them**, and a zero-output final layer preserves the
source policy at initialization. The new Actor residual excludes current
coordinates entirely; existing current-state paths remain unchanged. It bypasses
both Transformer and LSTM, so its output can affect the current choice directly
without changing the LSTM transition for that observation.

The control totals **1511D**; the Actor-residual version totals **1506D**. No new
LayerNorm, gate or regularization loss is added to either history encoder.
Their Critic keeps the original observation path. Because one branch includes
0F and the other does not, this comparison changes both connection location and
duplicate-current input; it is not a pure connection-location ablation.

Implementation: [position_history.py](src/soku_rl/rl/position_history.py),
[position_history_encoder.py](src/soku_rl/rl/position_history_encoder.py),
[position_history_bc.py](src/soku_rl/rl/position_history_bc.py), and
[position_actor_residual_bc.py](src/soku_rl/rl/position_actor_residual_bc.py).

### Commands and native execution

The fixed vocabulary contains **15 attacks + 10 skills + 19 holds + 19 movements
= 63 actions**. It includes `66A/B/C`, ordinary directional attacks, motion skills,
24/48F holds, directional movement/D and `66/44`; the old tap catalog and selectable
0..3F trigger delays are absent. Reimu has 50 character-enabled choices and Marisa
58. Masks are character-specific, not ground/air or complete cancel-legality masks.

PPO chooses a command, not a hardcoded whole combo. The shared Platform input
compiler/`CommandPlayer` executes its native-frame program with facing-aware
inputs. Holds retain the last direction and attack key for their specified
duration, then release. Attack-bearing programs keep exclusive input ownership;
movement can be replaced. During protected attack input the policy has only a
forced continuation, with no autonomous Actor choice. A command may take longer
than four frames. Input-program completion does not wait for animation recovery
and does not prove the intended native move was accepted.

The repaired `reaction_transition_v2` mode allows a finite program submitted
during an already-existing reaction to finish its inputs; a new reaction/contact
can interrupt it. Actual native feedback remains distinct from submission and
matching input. The underlying game still advances every frame, including the
opponent and rewards. A terminal may shorten a four-frame decision, so actual
durations are recorded rather than assumed.

Implementation: `policy/action63.py`, `rl/action63.py`, `env/v3c.py` and
`rl/frame_decisions.py` under `src/soku_rl/`.

### Opt-in scripted opponent styles

Five handwritten **Marisa** opponents provide controlled tactical variation.
They are separate from the unchanged community God-AI scripts and are not
automatically attached to existing PPO jobs:

- `counter_guard`: hold finite standing/crouching guard choices and attempt
  close counters after observed attacks or guard recovery. It does not initiate
  attacks against an idle target.
- `spacing_shooter`: choose a seeded midrange spacing band, initiate B/C
  projectiles, then retreat, reposition or escape a corner.
- `feint`: approach, pause and step back to draw a response; a finite feint
  sequence can end in a committed approach/attack rather than waiting forever.
- `pressure`: initiate close combat, distinguish observed hit/guard motion
  feedback for bounded follow-ups, then reset its pressure.
- `air_ground`: alternate ground setup, jump/flight approach, air attacks and
  landing; use existing air-resource and height information.

[style_opponents.py](src/soku_rl/rl/style_opponents.py) exposes
`StyleOpponent(profile)` with the existing `spawn(seed)` opponent interface.
[style_common.lua](config/opponents/styles/style_common.lua) and the five `.ai`
entry scripts own the plans. Each match gets an independent Lua coroutine and
random stream; the existing `OriginalGodPolicy` transport executes it every
native frame, with key/data delay zero. Plans use finite held inputs and
explicit attack release edges, not reinitialization every student 4F choice.
Direction choices use the original API's relative front/back variables.
Typhoon guard choices become evasion; the high-altitude scorching-sun branch
attempts to land. These are policy heuristics, not new legality/Counter/Combo
definitions. Phase/reason logs describe controller intent, not trusted BC labels.

The bounded [probe](tools/probe_style_opponents.py) loads a frozen **1547D PPO
ZIP** and runs each selected style on both seats using a fresh P-drive private
game. It records source fingerprints, seeds, phase transitions, held attack/D
key frames, HP and checkpoint identity. Example from the project root:

```powershell
.\.venv\python.exe -B rl/run.py probe_style_opponents `
  --checkpoint P:/SokuRL/runs/<completed-run>/final.zip `
  --output P:/SokuRL/runs/<fresh-style-probe> --weather clear --frames 768
```

`--profiles pressure feint` selects a subset; `--weather typhoon` selects fixed
Typhoon. The checkpoint's matching `environment.yaml` is used by default.
An existing compatible template, Platform Bridge and original `api.ai` remain
external prerequisites. This tool performs no PPO update.

Validation on 2026-11-09: **39 regression tests passed**; all five styles on
both seats passed 768F Clear and 512F Typhoon runs (**20 bounded cases, 12,800
native frames**). Clear runs exhibited distinct phase/input patterns, including
pressure hit/guard follow-ups and air-to-ground cycles. The patient-guard cases
did not initiate attacks. Frozen model parameters/counters, source ZIP and
private DLL identity were preserved. This establishes execution and behavioral
variation, not full-match strength or improved student initiative; the current
training opponent schedule remains unchanged. Local receipts are under
`P:/SokuRL/runs/style-opponents-20261109/`.

### Defensive retreat opponents

[passive_opponents.py](src/soku_rl/rl/passive_opponents.py) provides two separate
Marisa controllers: `evasive_keepaway` never presses attack keys;
`evasive_peck` additionally permits rare isolated far-range B inputs with no
follow-up. They use an independent [Lua package](config/opponents/passive/passive_common.lua),
so the original five style packages/fingerprints and their six-way training
population are preserved.

Defense composes the exact reviewed2011 `def_clc.lua` and
`function_command.txt` in memory and wraps the defensive clauses from
`01_marisa_main.ai` lines1440–1515. The original character/startup tables,
standing/crouching guard branches, reaction timing and native-frame calculation
coroutine remain in use. The source object predictor uses tracked object
identity, attack boxes, motion and estimated acceleration; original Marisa
landing/graze height bands and movement commands inform evasion. Source SHA256
checks reject different assets. This does not execute the full attacking AI and
then suppress its buttons, and it does not add a native reader or legality oracle.

The surrounding controller prefers retreat and resource-aware flight/landing.
A corner escape receives a finite opportunity to improve space; two failures
switch to patient defense. Repeated HP loss or resource pressure during defense
can trigger another movement attempt. Successful defense can persist indefinitely:
there is no forced periodic corner escape. Remaining in a corner, holding back,
crouching or repeatedly choosing a safe backward jump is permitted. HP cost is
feedback, not an assertion that every loss was a wrong block or Counter Hit.

The existing frozen probe accepts `--profiles evasive_keepaway evasive_peck`,
`--frames` through7200 and an optional existing `--bridge` path. Reports include
mode switches, source intent, separation and observed graze-state frames; graze
frames are not a count of independently evaded projectiles. See the local
`P:/SokuRL/runs/passive-opponents-20261110/acceptance.json` for the matched
Clear/two-seat comparison, unchanged-model receipts and48 passing tests.

`rl/run.py train_passive_curriculum --parent <completed-PPO3500-stage>
--output <fresh-P-run>` is the explicit bounded training entry: four shared-policy
lanes,300 `evasive_keepaway` games followed by100 original Marisa God-AI games,
up to three cycles (3500→3800→3900→4200→4300→4600→4700). Each stage preserves
PPO/Adam, natural weather and the inherited HP/terminal reward, starts fresh
matches/LSTM/buffers, and verifies exact game budgets/source/DLL state before
handoff. BC/Churn and the previously stopped3871 branch are not used.

The opt-in `queue_passive_extension` entry follows a running4700 controller
without changing its pinned source. Use `--parent-controller <controller-status.json>`
and a fresh `--output` inside that controller run. It waits for exact4700
completion and owner exit, then uses the verified final checkpoint/Adam for
another300/100 three-cycle sequence through5900. It fails closed on parent
failure, incomplete counts, identity/source/checkpoint mismatch or finite12-hour
wait expiry. The combined `extended-controller-status.json` can be passed to the
dashboard's `--follow-controller`. A waiting queue does not imply the4700 model
already exists or prove improved combat performance.

## Current Training Pipeline

### Recorded native games and causal supervision

The current corpus consists of **720 accepted native-KO Marisa mirror recordings**
generated by two independently seeded original-source Lua God-AI actors. This is
the full Lua host, not execution inside the historical AI DLL and not proof of
DLL equivalence. The same Lua controller family is also the fixed PPO opponent.
Human REP experiments are a different, earlier dataset route.

The corpus split is by complete recording: **569 train / 74 validation / 77 sealed
test**. The original pool contains 180,957 trusted labels; validation has 23,849.
The active first-stage supplement brings these to **209,621 train / 27,668
validation nodes**: train has 138,978 attacks, 28,664 defense onsets and 41,979
movements; validation has 18,300 attacks, 3,820 defense and 5,548 movements.
Defense is source-proven backward input confirmed by native BLOCK, not every
backward movement. One existing validation movement is reclassified as defense.
The feature export retains every native frame in four chronological phases per
seat, with SHA-256-bound source/replay, input-consumption and parity receipts.
Position sidecars rejoin these eight planes at exact native-frame indices. The
643 train/validation sidecars occupy 74,808,367 bytes; the sealed split is not
needed for history preparation, tuning or checkpoint selection.

Labels retain original command/input provenance and distinguish the operation's
onset from native acceptance. Native attack animations do not manufacture new
command targets. Actual settlement membership defines damage Combo roles;
execution chains and blocked strings are separate axes. A natural link that
continues the native Combo is a followup even without a cancel. Blocked attacks
are retained as useful supervision, not labelled negative because HP damage is
zero. Single-move multi-hit, distinct attack roots and native hit counts remain
separate statistics. No fixed time-gap rule joins hits into a Combo.

Three disjoint BC loss groups retain every original valid label exactly once:

| Loss group | Meaning | Train labels | Validation labels |
| --- | --- | ---: | ---: |
| `decision` | General attack and recorded movement choices | 132084 | 17476 |
| `hit_combo` | Native damage-Combo followups | 8333 | 1033 |
| `guard_anchor` | Own attack continuation after its predecessor was already blocked | 40540 | 5340 |
| **Total** | | **180957** | **23849** |

`guard_anchor` is **blocked-string continuation**, not a measurement of general
defensive skill. It takes precedence where classifications overlap. Native
contact categories are also reported separately: the training set includes
41,979 movement, 58,370 no-contact attacks, 58,642 blocked-contact attacks,
13,558 damaging starters and 8,408 damaging followups. Those diagnostic categories
and the three loss groups answer different questions and need not have identical
individual counts.

BC predicts an acceptable action set with
`L_g = mean[-log(sum(pi(a|history) for a in trusted_targets))]` on valid rows of
group `g`. Allowed 24F/48F charge alternatives can share target mass. Each group
uses its own normalized SGD step; this is not one simultaneous sum-gradient step.
Unlabelled time steps still update causal history. No neutral target, reward or
return is invented for them, and missing supervision never compresses time.

Implementation: `rl/settlement_labels.py`, `rl/event_feature_store.py`,
`rl/combat_branch_bc.py`, and `tools/train_hit_guard.py`. The earlier
execution-head-only selector deferred many valid followup/skill labels; it is
not the objective used by the present three-group trainer.

### Active first-stage balanced BC and second-stage preparation

`train_first_stage_bc` starts from protected `BC_261104_3680.pt`, retaining its
factual-history weights. It visits every labeled node once in each of two
569-recording passes. A fresh Adam uses Actor/history LR `1e-3`, current-state
branch LR `5e-4`, epsilon `1e-8` and separate gradient-norm caps of `0.5`.
The class coefficients are fixed by the frozen training inventory:
attack `0.502767824`, defense `2.437680249`, movement `1.664490976`.
Summed node NLL is divided by the fixed mean `4.391624` labels per nonempty
256-step window, equalizing total full-pass class coefficients. There is no
extra attack-only replay or time-based loss decay. The full causal prefix is
rebuilt under current weights before each window; label sparsity does not skip
observations or reset recurrent history.

Model selection uses actual lowest fixed74 mean class NLL, including the initial
model. There is no validation early stopping or new regularizer. Native Counter
records are diagnostic metadata, not a negative imitation target. The sealed77
recordings are not used. The current run is still training; no new native
strength claim follows from its defense accuracy.

`prepare_transition_bc` and `transition_bc.py` prepare stage-two chronological
movement-to-attack/defense, defense-to-attack and attack-to-movement sequences.
They retain multiple consecutive movements, pressure attacks and original native
hit-combo relations. Every 4F observation after a choice remains available,
including execution, hitstun and guard. `prepare_transition_holds` separately
marks source-proven maintained direction/D inputs until the next real choice,
input/facing change or bout boundary. Maintained inputs are not fresh tactical
choices; an ongoing attack animation is not relabeled as a new attack.
Full prefix burn-in, original phase streams and per-node/hold group IDs are
retained. Stage-two overlap/maintenance-normalized optimization is **not yet
implemented or trained**; the sequence adapter is not an end-to-end result.

### Historical position-only BC training

Both variants start afresh from the protected **BC2100** source, SHA-256
`a5396922bac9b19e9ecd6111ae8d016b0573e035875c03029df74c22d4b0abd0`.
They do not initialize from the later PPO/C checkpoints.

Positions are normalized by 1280. A bout beginning without sufficient past frames
has zero padding plus explicit validity bits, never frames borrowed from another
bout, interpolated timestamps or future information. The full episode prefix is
recomputed under current weights before each 256-row training window; stored
hidden states from older weights are not silently reused.

The shared protocol is:

- Pass one: train only the history MLP over all 569 recordings.
- Pass two: train the history MLP plus original Actor LSTM, Actor MLP and action
  head over the same 569 recordings in the paired seeded order.
- Keep the spatial encoder, existing current-state residual and all Critic
  parameters frozen throughout both passes.
- Use fresh SGD without momentum: history LR **0.003**, Actor LR **0.0001**,
  gradient norm cap **0.5**; retain the original target-set loss and masks.
- Use seed **20261102**, one CPU thread and CUDA per learner. Evaluate fixed 74
  validation recordings and 16 fixed training probes at recording 20, each 100
  and the end of each pass. Checkpoint selection uses the lowest actual mean NLL
  across the three loss groups, including initialization as a candidate.
- Run **two full passes without validation early stopping or a minimum improvement
  threshold**. Save final as well as best; add no Dropout, weight decay or new loss.

An earlier attempt stopped after 100 recordings while training only the new
channel, selecting the unchanged initialization. Its weak updates and early
stopping do not establish that position history is useless or that it overfit.
The two-pass rerun removes that early-stop restriction. It does not add waiting
labels, change the reward or start a new PPO campaign.

Drivers: [train_position_history_bc.py](tools/train_position_history_bc.py) and
[train_position_actor_residual_bc.py](tools/train_position_actor_residual_bc.py).
Preparation: [prepare_position_history.py](tools/prepare_position_history.py).

### PPO and recorded reference repair

The 1481D baseline uses student-only recurrent PPO. The measured full-game
campaigns use Clear, cards disabled, two balanced seats against Marisa God AI,
a 7200-native-frame horizon and normal full-HP outcomes. Their reward is:

```text
episode return = (HP damage dealt - HP damage taken + terminal payoff) / 10000
terminal payoff = +10000 win, -10000 loss, 0 draw
```

Combo/CH technical bonuses, passive penalties and attack-entry shaping were zero
in the cited C50/C100/C149 campaign. Earlier 20/30/40%-damage short objectives are
separate profiles and their synthetic wins are not full-HP KO wins.

The PPO settings are LR **3e-5**, `n_steps=256`, `batch_size=256`, four epochs,
`gamma=1`, `gae_lambda=0.99`, clip **0.2**, entropy coefficient **0.01**. Native
durations enter GAE through `gamma^duration` and `(gamma*lambda)^duration`; gamma
one does not remove Critic bootstrapping or trace decay. Recurrent states are
isolated per lane/episode and rebuilt from actual episode history after updates.

The optional reference mechanism is an **auxiliary Actor BC update**, not another
environmental reward and not an online Lua teacher at every student frame:

1. Select original trusted nodes from the 569-recording training bank and measure
   their policy NLL before student sampling.
2. Collect a fresh student-only rollout and complete all PPO epochs. Teacher
   demonstrations never enter ordinary PPO Actor ratios or Critic targets.
3. Optionally fit a cross-game neighbor soft target, then make bounded original
   target-set repairs. Rebuild live recurrent history before fresh sampling.

The reference key combines normalized frozen 128D state embeddings at
**-9/-6/-3/0F**, 16 physical values and four presence bits: **532 dimensions**.
Retrieval uses current action/context compatibility, same supervision stratum,
cross-game exclusion, chain diversity and an audited distance radius. Up to eight
neighbors from 64 candidates form inverse-distance weighted soft targets. This
short reference history is not an extra input channel in the 1481D student.

Soft-target loss pools equivalent charge-duration variants:
`L_neighbor = mean[-sum_family q(family) * log(sum_a_in_family pi(a))]`.
For ordinary actions a family is a singleton; accepted 24F/48F variants can
share probability mass. This uses retrieved targets rather than teacher returns.

The bounded v2 controller rotates `decision`, `hit_combo`, `guard_anchor`, using
a 128-row recorded window, at most 32 labels and two per chain. It permits at most
one neighbor update plus six source repairs, with NLL tolerance **0.001**. Source
and neighbor coefficients start at **0.1 / 0.05**, with reference SGD LR **0.001**.
Mean sampled-node repair does not guarantee every node or heldout skill survives.
The target compares the same nodes before PPO and after PPO, allowing the
configured tolerance and strength-dependent drift. Per-node regressions and
exhausted repair budgets are retained even when mean NLL recovers.

`config/ppo_reference.yaml` retains the earlier native-frame schedule: hold for
131,072 frames, then decay over 524,288. The later **fixed-reference** experiment
explicitly freezes C50's positive factor at **0.91094970703125** and preserves
it across C100/C149. That experiment did not decay its reference away. Neither
schedule is a performance-adaptive controller, and neither is automatically
attached to the current history-BC runs.

Reference SGD excludes Critic-exclusive weights and preserves PPO Adam state;
shared encoder updates can still change value predictions. Audits separately
record parameter displacement, value change, node regressions and recovery caps.
Verified completed-stage continuation preserves policy, Adam, reference SGD,
sampler/RNG and counters, starts fresh episodes and discards old rollouts. It is
not arbitrary mid-game or mid-rollout recovery.

Implementation: `tools/finetune_event_choice.py`, `rl/ppo_reference.py`,
`rl/decision_retrieval.py`, `rl/pure_ppo_resume.py`, `rl/combat_branch_bc.py`.

## Latest Experiments and Results

### Position-history BC: offline results

Snapshot: **2026-11-02 23:42 Shanghai time**. The pre-LSTM control completed both passes;
the Actor residual was still training at that historical snapshot; both
position-only jobs have since finished and their unused weights were retired. Rows below use each run's best validation
macro-NLL checkpoint at this snapshot, not equal-progress final models.

| Model | Recordings processed | SGD updates | Validation macro NLL | Overall accuracy |
| --- | ---: | ---: | ---: | ---: |
| Common BC2100 initialization | 0 | 0 | 0.884789623 | 72.3427% |
| Pre-LSTM control, complete | 1138 / 1138 | 153508 | 0.851410693 | 72.5984% |
| Past-only Actor residual, in progress | 723 / 1138 | 97286 | 0.857547759 | 72.8794% |

The control's completed run took **47,579.990 seconds** including validation
(about 13.22 hours); it is not a pure SGD timing. Its best checkpoint is
`epoch-2-game-569.pt`; save/restore and protected-source checks passed.

| Validation loss group | Initial NLL / accuracy | Completed pre-LSTM NLL / accuracy |
| --- | --- | --- |
| General decisions | 1.094827 / 69.4209% | 1.092713 / 69.0604% |
| Hit followups | 0.884234 / 82.2846% | 0.840488 / 82.0910% |
| Blocked-string continuation | 0.675308 / 79.9813% | 0.621032 / 82.3408% |

Lower macro NLL has not produced uniform top-action accuracy gains: the control
improves blocked-string continuation, while general-choice accuracy decreases
slightly. These snapshot rows are not final equal-budget rankings. Later native
evaluations and PPO results belong to their own campaigns; they do not change
what the historical snapshot measured. The prior
13 focused CPU/CUDA tests and each adapter's 102-update recorded-data smoke prove
alignment, update and persistence paths, not stronger play.

The control's weighted NLL on the fixed 16-recording training probe decreased
from 0.977629 to 0.961121; validation weighted NLL decreased from 0.991772 to
0.976174. Both improved, with a final gap of 0.015053. These weighted means differ
from the equal-group macro NLL used for selection, and the probe gap alone is
not a verdict on overfitting.

### BC-to-PPO transfer and the approximately 4000-damage node

Checkpoint names must retain their campaign. **The 4055.25-damage model is fixed
reference C100**, not the earlier guard-anchored PPO100 or pure PPO100:

| Campaign / checkpoint | Cumulative training games | Frozen evaluation games | HP damage/game |
| --- | ---: | ---: | ---: |
| Pure PPO50, repaired executor | 50 | 16 | 2798.875 |
| Same pure PPO line continued to 100 | 100 | 16 | 1047.125 |
| C reference line, C50 | 50 | 8 | 3304.875 |
| C50 continued with fixed reference, C100 | 100 | 8 | **4055.250** |
| Same fixed-reference line, actual C149 | 149 | 8 | 2075.250 |
| C50 plus 50 games with old residual frozen and scalar gate | 100 | 8 | 4033.750 |

All listed evaluations had zero wins. The pure line uses eight world seeds and
both seats; the C line uses four seeds and both seats. Within each line seeds,
seats, opponent and deterministic evaluation are paired. The 16-game and 8-game
means are not a matched cross-line comparison. C100's eight games do not establish
a robust superiority or convergence result.

Model lineage and local checkpoint identities:

- `ppo50-executor-20261031/final.zip` (SHA prefix `815cb62b`) continues to
  `pure-ppo-to100-20261031/final.zip` (`053d2b7f`).
- The C line starts independently from the protected BC source with reference
  supervision. Its initial 9-game C arm continues by 41 games to
  `c-reference-to300-20261031/to050/final.zip` (`96702770`).
- That C50 continues by 50 games to
  **`c-fixed-reference100-20261101/to100/final.zip`** (`644a2e0f`), then 49 games
  to `to150/final.zip` (`bc18b86c`): the latter directory is named 150 but the
  actual cumulative budget is **149**. C100 is not pure PPO50 plus reference50.

The scalar-gate branch multiplies the frozen old residual by
`1 + 0.25*tanh(epsilon)`, initialized at one. After C50+50 its gain was about
0.99963, so its comparable damage does not establish useful learned gating.
It recorded 78 attack entries and 14.875 damaging contacts per game versus
91.375 and 18.125 for historical C100. Contacts/entry is not a strict hit
probability because multi-hit attacks can contribute multiple contacts.
The separate C100+10 gate pilot fell from 4055.25 to 2846.00 damage/game and was
not extended.

### What the reference A/B/C comparison established

The earlier controlled comparison began from identical BC weights and matched
initial rollout tensors: A = PPO alone, B = original-target repair, C = repair
plus neighbor soft targets. Each collected **8192 transitions / 16 rollouts**,
with 8/9/9 completed training games respectively; equal transitions were not
misreported as equal completed games. All used two seats, the same PPO settings,
fixed opponent, and eight frozen evaluation games. The reference remained in
its hold period during this short comparison.

| Model | Damage/game | Damaging starters, total | Multi-root Combos, total | Mean multi-root Combo damage |
| --- | ---: | ---: | ---: | ---: |
| Common BC baseline | 2453.500 | 19 | 7 | 1748.000 |
| A: PPO | 3256.375 | 29 | 10 | 1530.000 |
| B: source repair | 3056.625 | 23 | 9 | 1546.667 |
| C: source + neighbors | 2893.000 | 30 | 6 | 1558.833 |

All were 0/8 wins. On the unused 74-recording validation set, C's general-decision
NLL was **1.100535**, versus B's **1.132738** and A's **1.150677**. General top-action
drift was **4.90%** for C versus **9.54%** for B, but accuracy improvements were not
uniform across groups. Only 31 original nodes from six training games entered
that short repair run. Its positive heldout-NLL signal did not prove better
combat than PPO alone, general timing supervision or long-term skill retention.
The small measured Critic changes did not show material damage in that test;
they do not prove indefinitely harmless optimizer interaction.

### Earlier guard-anchored campaign

This is the older **32 + 68 + 100** training-game sequence. It deliberately had
no PPO50 stage and is separate from both lines above. All checkpoints were
evaluated on the same 16 games, with zero wins:

| Checkpoint | Damage/game | Fixed-history hit-followup accuracy | Blocked-string continuation accuracy |
| --- | ---: | ---: | ---: |
| Protected BC, historical protocol | 2149.125 | 82.28% | 79.98% |
| Guard-anchored PPO32 | 3460.000 | 82.58% | 82.36% |
| Guard-anchored PPO100 | 3205.8125 | 79.57% | 83.09% |
| Guard-anchored PPO200 | 2734.500 | 52.57% | 83.31% |

**BC2100 is an alias for a specific protected model**, not a guaranteed score.
Its historical 2149.125, later repaired-executor 2546.375/16 and A/B/C baseline
2453.500/8 use different protocol snapshots or seed counts. The model is not
silently changed to explain those different means.

### Diagnosed policy drift and unsuccessful fixes

In the continuous fixed-reference C50/C100/C149 line, mean deterministic damage
rose and then fell despite unchanged Lua-opponent identity and positive reference
strength. From C100 to C149:

- Airborne occupancy rose **57.64% -> 75.23%**, distance-over-400 occupancy
  **27.25% -> 42.86%**, and ground `8D` choice share **21.14% -> 40.65%**.
  Ground `6D` fell **5.01% -> 2.24%**.
- Confirmed damaging starters fell **36 -> 22** across eight games, multi-root
  Combos **12 -> 4**, and their mean damage **1557 -> 1350**.
- Fixed-history general-choice accuracy fell **66.42% -> 55.64%**, while
  hit-followup accuracy rose **75.51% -> 81.41%**. Preserved static followup
  recall did not preserve actual creation or use of combat sequences.

Complete episode rewards reconciled to HP exchange plus terminal payoff within
2e-6. No hidden airborne bonus was found. Earlier air-root attacks were genuinely
productive; the later problem involved move composition and spacing, not simply
being airborne. Actual stochastic training returns and a small sampled-action
evaluation did not deteriorate in the same way as deterministic evaluation.

A saved PPO update increased log probability on 33 ground-8D samples despite
their negative mean advantage. Parameter-substitution checks located most of that
immediate change in the current-state residual. This supports coupled update/
generalization effects, not a proof that the residual caused all later decline.
Critic/GAE credit quality, visited-state changes and deterministic action collapse
remain distinct questions.

Dropping attacks without observed responses was not a general solution. In
matched ten-game continuations, filtered versus stock PPO gave **3603.50 vs
1995.00** damage at one start, but **3165.00 vs 3982.50** at C100, with four
evaluation games per arm and zero wins. A narrower reaction-only mask reached
2912.50 in that same C100 screen. These remain optional diagnostics, not the
default training objective or evidence that unmatched inputs are worthless.

## Known Issues and Next Steps

1. **History and training stages need separate validation.** The current1547
   Actor has a typed native-history/PPO path; this does not imply compatibility
   with retired1511/1506 artifacts or arbitrary mid-rollout restore. Balanced
   defense BC remains in progress, and stage-two sequence optimization remains
   pending. Frozen native evaluation is needed before claiming stronger combat.
2. **Representation and policy retention are different tests.** Lower validation
   NLL, stronger blocked-string recall or a local repair target cannot establish
   better neutral play. Complete the equal-budget BC comparison, inspect history
   use and per-group regressions, then compare frozen native combat under the
   same seeds and seats.
3. **Reference supervision is sparse.** It repairs known active-choice nodes,
   not every live decision or every moment when the student should stop acting.
   Unlabelled waits are not negative labels. The current dataset is retained as
   designed; waiting-label expansion is not part of these runs.
4. **Exact action opportunity and attribution remain limited.** Input delivery,
   generic native action entry, intended skill acceptance, contact and native
   Combo are separate evidence. No-response is not automatically rejection;
   idle is not automatically FREE; CH is not every punish. Some diagnostic
   projectile-root links remain candidate-strength evidence and must not be
   promoted into exact per-technique causal damage.
5. **Reward-to-policy credit remains unresolved.** HP/terminal reward correctly
   penalized worse recorded HP exchange, but PPO could still drift in general
   choices while retaining selected skills. More training, fixed references,
   selective masking or a near-one gate did not establish a durable solution.
   Longer-term benefit and multiple-training-seed stability are unproven.
6. **Runtime and release coverage are bounded.** Historical two-instance warm
   Resets measured 36-40ms after initial startup; cold startup, prefix replay,
   native branch restoration and replay recording have different contracts.
   Original REP recording across fast resource-reuse Reset and arbitrary
   mid-rollout recovery are not generally verified. External artifact preparation and reproducible native dependencies are still
   required before advertising clean-checkout training.

## Development History

These stages explain the current design; retained code is not an instruction to
activate all of them in one experiment.

| Stage | Question and approach | Outcome and contribution to the current work |
| --- | --- | --- |
| Primitive Combat V2 PPO | Could 1F, 90-input PPO learn directly from native animation/state and HP-based rewards? | Supplied original-engine rollout, replay, reward and checkpoint infrastructure; weak or unstable combat improvement motivated richer control and supervised initialization. This is not the current 63-command contract. |
| Human REP BC and multiscale D | Fit causal human key labels; extend to 60F input/state context and future 5F heads. D weighted current CE plus lambda/4 times future losses. | Lower key NLL did not establish useful state-conditioned combat. Preserved replay alignment, masked-label chronology and typed sidecar lessons; human-data expansion is paused. |
| Event/hierarchical and factorized BC | Replace repeated held-key supervision with event choices, termination and three-event autoregression; add a 3-layer 128D Event Transformer, 60F input CNN and category/member action heads. | Revealed scarce attack/skill labels, imbalance and train/validation gaps. Restricted native candidate tests established wiring, not complete legality or stronger play. These are separate networks, not layers in today's LSTM policy. |
| God-AI queries, Kickstarting and takeover | Adapt Lua perception/memory, invalidate unexecuted plans, add expert CE or separate teacher-BC/student-PPO streams. | Established explicit INTENT/SUBMITTED/ACCEPTED distinctions, receipt-driven recovery and data-source separation. Teacher state alignment, label coverage and historical observation size were substantial limitations. |
| Cross-teaching and student-state DAgger | Full-source Lua selfplay with a student observer, then student-vs-teacher PPO; later query on student states and follow reviewed source nodes. | Produced source-intent/consumption tooling and controlled curricula, but coverage and decision-label semantics limited guidance. 155/620 actions, subframe delays and per-label observer updates remain historical contracts. |
| Native state pool and complete teacher corpus | Restore local combat starts from verified prefixes/limited branch snapshots, and collect full Lua mirror games. | Prefix replay cost and one-live-anchor limits constrained local-PPO scaling. The reusable verified recordings, native settlement labels and full-frame feature export now support offline BC. The old 100-start/capped-clip sampler is not the current dataset definition. |
| Recurrent Action63 BC/PPO and references | LSTM-256 with a current-state bypass, corrected native followup labels, recorded source repair and neighbor distributions. | Established BC2100 and the PPO/reference baselines above. Selective general-choice drift and later combat regression motivate the present explicit-history comparison; long-term transfer remains unresolved. |

Teacher functionality retained in the workspace has three distinct roles:

- **Current infrastructure:** `OriginalGodPolicy` executes full original-source
  Lua with independent controller/RNG state for corpus generation and as the
  fixed opponent. The student's actions do not steer that opponent's coroutine.
- **Optional research implementations:** `ContinuousSourceTeacher`, source-node
  following, `train_source_dagger`, takeover and `train_cross_teaching` retain
  their own observation/action/receipt/checkpoint contracts. Student-proposal
  disagreement can invalidate a plan without becoming an expert target.
- **Current history BC:** uses fixed recordings only. It launches no game, runs
  no live teacher queries and attaches neither online DAgger nor selfplay BC.

The optional teacher routes remain available for explicitly scoped experiments;
they are not active training branches in this position-history comparison.
Earlier synthetic audits, 90-input native checks and later source-intent paths
have different readiness conditions; a failure or success of one is not global
teacher readiness. Automatic curriculum/takeover schedules are not implied.

Detailed historical interfaces are retained in local archives:

- [Reference transition profiles and earlier campaign](docs/reference-transition-history.md)
- [State pools, command console and native tools](docs/state-pool-and-native-tools-history.md)
- [Human, multiscale, hierarchical and factorized BC](docs/human-and-event-bc-history.md)
- [Teacher perception, memory, takeover, cross-teaching and DAgger](docs/teacher-control-history.md)

## Usage and Documentation

### Prepare the workspace

The integrated branch contains both `platform/` and `rl/`. For the historical
**RL branch**, obtain the complete `rl/` folder and place it beside a prepared
Platform installation. Both layouts use the same module boundary:

```text
SokuRL/
  platform/
  rl/
  .venv/
  th123_jp/      external TH123 1.10a and compatible loader/Bridge
  third_party/   external community dependencies and pinned Lua sources
```

Platform remains an independent code/deployment dependency. Prepare Python 3.11
x64 and an x86 game Bridge following its own documentation. The workspace
interpreter is `.venv/python.exe`; a standard Windows venv may instead use
`.venv/Scripts/python.exe`.

```powershell
.\.venv\python.exe -m pip install -e "./platform"
.\.venv\python.exe -m pip install -e "./rl[ppo,god,dev]"
```

Declared PPO dependencies pin SB3/sb3-contrib 2.9.0 and Torch 2.9.1; Lua uses
lupa 2.6. `rl/run.py` configures RL/Platform source and worker import paths.
`SOKURL_PLATFORM_ROOT` can select a prepared Platform directory. These install
steps do not supply model, game or dataset artifacts.

### Current BC entry points

The tools validate explicit local corpus paths and hashes. They do not download
weights or datasets, and changing `--output` does not select another dataset.

| Resource | Workspace-relative path |
| --- | --- |
| Current-state feature export | `rl/runs/native-features720-isolated-20261027/` |
| Native labels and source provenance | `rl/runs/settlement-labels720-20261027/dataset.json` |
| Factual state-history sidecars | `rl/runs/action-state-bc-20261103/prepared/` |
| Defense supplement | `rl/runs/defense-credit-labels-20261105/corpus/` |
| Protected initial Actor | `rl/runs/protected-checkpoints/261104_3680/BC_261104_3680.pt` |
| Required loader parent | `rl/runs/native-decision-bc-resume-20261028/epoch-001.zip` |

Inspect the entry points before allocating a fresh run:

```powershell
.\.venv\python.exe -B rl/run.py train_first_stage_bc --help
.\.venv\python.exe -B rl/run.py prepare_transition_bc --help
.\.venv\python.exe -B rl/run.py prepare_transition_holds --help
.\.venv\python.exe -B rl/run.py validate_transition_bc --help
```

The first-stage driver has no validated arbitrary mid-stage resume interface.
Historical reports may refer to retired checkpoints; those are provenance, not
supported launch targets. Retained local cleanup manifests identify deletions.
Do not substitute another model or silently drop history to satisfy a path.

### PPO, inspection and legacy utilities

The existing **1481D** PPO/reference entries are `finetune_event_choice`,
`train_hit_guard` and `review_guard_stage`. Use their `--help` and the matching
completed experiment's resolved configuration; old examples do not automatically
define a new training budget or admit history-BC artifacts. Deployment must use
Platform's verified private-game/backup/restore workflow. Check actual source,
Bridge, configuration and restoration identity after an interrupted run.

The standalone `tools/command_panel.ps1` remains a useful executor diagnostic.
It attaches to an explicitly selected, already compatible game process; repeated
clicks queue programs, attack input is protected and movement may be replaced.
It does not itself upgrade an already-loaded DLL. See its archived operating
details before enabling realtime control, and avoid active training workers.

`tools/review_checkpoint.ps1`, `record_battles` and `watch_battle` retain their
compatible saved-training-directory/REP contracts. Recording creates new frozen
battles, not recordings of past training. Native replay parity, fast Reset and
typed history-policy compatibility are separate checks; these utilities do not
establish a live 1506D/1511D evaluation path. Older human/event/teacher commands
are documented in the archives rather than presented as current defaults.

### Evidence and reproducibility

Run outputs belong under `rl/runs/<unique-id>/`: effective configuration, seeds,
source snapshots/hashes, labels, model/optimizer identity, per-stage metrics and
deployment/restore receipts. Record **both RL and Platform SHAs and dirty states**;
a later documentation commit does not retroactively identify a running process.
Never overwrite protected models or count evaluation games as training.

Local evidence used for this README includes:

| Evidence | Path under `rl/runs/` |
| --- | --- |
| Historical history-BC control | `position-history-bc-retry-20261102/train/report.json` |
| Historical Actor-residual BC | `position-actor-residual-bc-20261102/train/report.json` |
| History preparation and quality | `position-history-bc-prep-20261102/data/report.json` |
| A/B/C heldout and native comparison | `reference-abc-20261031/summary.txt`, `validation.csv`, `combat.csv` |
| Fixed C100/C149 and reward/strategy diagnosis | `c-fixed-reference100-20261101/`, `strategy-drift-cause-20261101/diagnosis.txt` |
| Matched response-filter negative/positive controls | `responsemask-controlled-20261101/interpretation.txt` |
| Scalar gate pilot | `residual-gate-20261101/C50-gate50/interpretation.txt` |
| Earlier 200-game review | `ppo200-gate-20261029/`, `ppo200-context-20261029/` |

These are local evidence locators, not downloadable public datasets. Focused
tests live in [test_position_history.py](tests/test_position_history.py),
[test_position_history_bc.py](tests/test_position_history_bc.py) and
[test_position_actor_residual_bc.py](tests/test_position_actor_residual_bc.py).
Their checkpoint-based cases require the external protected model and recorded
observation fixture. Engineering checks and offline label accuracy remain
separate from heldout native wins, HP exchange and robust combat improvement.
