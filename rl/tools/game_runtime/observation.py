"""Use the same paused-frame observations for live environments and replays."""
import os
from copy import deepcopy
from dataclasses import replace
from soku_rl.env.observation.visible_state import observe_visible_states
from soku_rl.env.observation.animation import observe_animation
from soku_rl.env.combat_events import CombatEventTracker
from soku_rl.env.input_lineage import InputLineage
from soku_rl.env.passive import PassiveQualifier
from soku_rl.pomg import Outcome, TimeStep
from game_runtime.offline_snapshot import OfflineSnapshotReader, offline_snapshot_requested


def time_step(raw, dropped_frames, observations, pid, *, expected_battle_mode=3):
    if type(expected_battle_mode) is not int or expected_battle_mode not in (2, 3):
        raise ValueError('only explicit VSCOM or VSPLAYER modes are supported')
    if raw.sceneId != 5 or raw.battleMode != expected_battle_mode:
        raise RuntimeError("game left VS battle")
    if dropped_frames:
        raise RuntimeError("frame recording was incomplete")
    hp = raw.p1.hp, raw.p2.hp
    if hp[0] <= 0 and hp[1] <= 0:
        outcome, rewards = Outcome.DRAW, (0.0, 0.0)
    elif hp[0] <= 0:
        outcome, rewards = Outcome.P2_WIN, (-1.0, 1.0)
    elif hp[1] <= 0:
        outcome, rewards = Outcome.P1_WIN, (1.0, -1.0)
    else:
        outcome, rewards = Outcome.ONGOING, (0.0, 0.0)
    return TimeStep(raw.frameId, observations, rewards, outcome, {
        "pid": pid, "segment": raw.segmentId,
        "hp": hp, "characters": (raw.p1.characterId, raw.p2.characterId),
        "stage": raw.stageId, "weather": raw.activeWeather,
        "hash": f"{raw.stateHash:016X}", "dropped_frames": dropped_frames,
        "objects": (raw.p1ObjectCount, raw.p2ObjectCount),
    })


class ObservationReader:
    shared_teacher_context = False
    expected_battle_mode = 3

    def __init__(self, pid, mode, visibility, animation_slots=16, horizon=7200, passive_policy=None,
                 shared_teacher_context=False, compact_transport_only=False):
        if mode not in {"privileged_state", "image", "state", "diagnostic_state", "animation"}:
            raise ValueError("unsupported observation mode")
        self.pid, self.mode, self.visibility = pid, mode, visibility
        if type(shared_teacher_context) is not bool or (shared_teacher_context and mode != 'animation'):
            raise ValueError('shared context requires opt-in animation mode')
        self.shared_teacher_context = shared_teacher_context
        self.compact_transport_only = compact_transport_only
        self.animation_players_only = os.environ.get('SOKURL_ANIMATION_PLAYERS_ONLY', '0') == '1'
        if self.animation_players_only and not shared_teacher_context:
            raise ValueError('player-only animation requires explicit shared context')
        self.animation_slots, self.horizon = animation_slots, horizon
        self.combat_events = CombatEventTracker() if mode == 'animation' else None
        self.native_combat = None
        self.previous_hp = None
        self.input_lineage = InputLineage(accepted_action_roots=True)
        self.passive_qualifier = PassiveQualifier(**(passive_policy or {}))
        self.resources = []
        if offline_snapshot_requested() and mode != "privileged_state":
            raise ValueError("offline snapshots require complete privileged observations")
        if mode == "privileged_state":
            from game_runtime.privileged import PrivilegedReader, ProcessMemory
            if offline_snapshot_requested():
                from play_runtime.channels import SnapshotHistory
                self.privileged = OfflineSnapshotReader(SnapshotHistory(pid))
            else:
                self.privileged = PrivilegedReader(ProcessMemory(pid))
            self.resources.append(self.privileged)
        if mode == "diagnostic_state":
            from game_runtime.diagnostic import DiagnosticReader
            from game_runtime.privileged import ProcessMemory
            self.diagnostic = DiagnosticReader(ProcessMemory(pid))
            self.resources.append(self.diagnostic)
        if mode in {"image", "state", "animation"}:
            from game_runtime.images import ImageClient
            self.image = ImageClient(pid)
            self.resources.append(self.image)
        if mode == 'animation' and os.environ.get('SOKURL_COMBAT_EVENTS') == '1':
            from game_runtime.combat_capture import CombatCaptureClient
            self.native_combat = CombatCaptureClient(pid)
            self.resources.append(self.native_combat)
            if os.environ.get('SOKURL_NATIVE_INPUT_COUNTERS')=='1' and not self.native_combat.native_input_counters:
                self.close()
                raise RuntimeError('installed Bridge does not advertise enabled native input counters')
        if shared_teacher_context:
            from game_runtime.privileged import SharedCurrentReader, ProcessMemory
            try:
                self.compact = os.environ.get('SOKURL_COMPACT_OBSERVATION', '0') != '0'
                self.split_seats = os.environ.get('SOKURL_SPLIT_SEAT_READERS') == '1'
                if self.split_seats:
                    if self.compact:
                        raise ValueError('Split seat readers require the full shared reader')
                    from sokurl_platform.split_seat_reader import SplitSeatReader
                    from soku_rl.env.observation.privileged import PrivilegedObservation
                    self.shared_reader = SplitSeatReader(pid, PrivilegedObservation)
                    self.resources.append(self.shared_reader)
                    print(f"Split reader game={pid} P1={os.getpid()} P2={self.shared_reader.process.pid}", flush=True)
                    if os.environ.get('SOKURL_VERIFY_SEAT_READERS'):
                        self.reference_reader = SharedCurrentReader(ProcessMemory(pid))
                        self.resources.append(self.reference_reader)
                        self.verified_frames = 0
                elif self.compact:
                    from sokurl_platform.compact_observation import CompactClient
                    from soku_rl.env.observation.privileged import PrivilegedObservation
                    self.shared_reader = CompactClient(pid, PrivilegedObservation)
                    if os.environ.get('SOKURL_COMPACT_VERIFY') == '1':
                        self.reference_reader = SharedCurrentReader(ProcessMemory(pid))
                        self.resources.append(self.reference_reader)
                else:
                    self.shared_reader = SharedCurrentReader(ProcessMemory(pid))
                if not self.split_seats:
                    self.resources.append(self.shared_reader)
            except BaseException:
                self.close()
                raise

    def read(self, raw, bridge, *, known_dropped=None):
        if self.shared_teacher_context:
            before = bridge.snapshot()
            if (before.run_state_name!='PAUSED' or before.game_frame!=raw.frameId or
                    before.latest.segmentId!=raw.segmentId):
                raise RuntimeError('paired observation requires exact paused frame')
        if self.mode == "privileged_state":
            observations = self.privileged.observe(raw, bridge)
        elif self.mode == "image":
            scene = self.image.read(int(raw.frameId), 10.0)
            observations = (scene.image, scene.image)
        elif self.mode in {"state", "animation"}:
            render = self.image.read_state(int(raw.frameId), 10.0)
            observations = (observe_animation(raw, render, self.visibility, self.animation_slots, self.horizon,
                                            include_objects=not self.animation_players_only)
                            if self.mode == 'animation' else observe_visible_states(raw, render, self.visibility))
        else:
            observations = self.diagnostic.observe(raw, bridge)
        dropped = bridge.snapshot().dropped_frames if known_dropped is None else known_dropped
        result = time_step(raw, dropped, observations, self.pid,
                           expected_battle_mode=self.expected_battle_mode)
        if self.shared_teacher_context:
            from soku_rl.env.observation.shared_native import sanitize_native
            native = self.shared_reader.observe(raw, bridge)
            if hasattr(self, 'reference_reader'):
                reference = self.reference_reader.observe(raw, bridge)
                if any(a.world != b.world or a.players != b.players for a,b in zip(native,reference)):
                    raise RuntimeError(f'Native observation differs from reference at {raw.segmentId}/{raw.frameId}')
                if self.split_seats:
                    self.verified_frames += 1
            if self.compact_transport_only:
                native = tuple(replace(row, coverage=None) for row in native)
            after = bridge.snapshot()
            if (after.run_state_name != 'PAUSED' or after.game_frame != raw.frameId or
                    after.latest.segmentId != raw.segmentId):
                raise RuntimeError('paired observation advanced during capture')
            result.diagnostics['shared_native_context'] = tuple(sanitize_native(o) for o in native)
            if getattr(self, 'compact', False):
                result.diagnostics['compact'] = self.shared_reader.last.copy()
                result.diagnostics['hash'] = (f'{raw.stateHash:016X}'
                    if self.shared_reader.last['hash_valid'] else None)
                result.diagnostics['hash_valid'] = self.shared_reader.last['hash_valid']
        if self.mode == 'animation':
            # Events stay outside encoded policy observations and the old reward.
            result.diagnostics['combat_events'] = self.combat_events.observe(raw)
            if self.native_combat is not None:
                if int(raw.frameId)==0:
                    self.input_lineage.reset(int(raw.segmentId))
                events = self.input_lineage.observe(self.native_combat.drain(),
                    (int(raw.p1.characterId),int(raw.p2.characterId)))
                if any(event['frame']!=int(raw.frameId) or event['segment']!=int(raw.segmentId) for event in events):
                    raise RuntimeError('native contacts do not match current frame/epoch')
                hp = (int(raw.p1.hp),int(raw.p2.hp))
                if int(raw.frameId) and self.previous_hp is not None:
                    contacts = [event for event in events if event['kind'] in (
                        'HIT_RESOLUTION','BLOCK_HIGH_RESOLUTION','BLOCK_LOW_RESOLUTION')]
                    for seat in range(2):
                        measured = sum(max(0,event['hp_before']-event['hp_after']) for event in contacts
                                       if event['defender_seat']==seat)
                        if (measured != max(0,self.previous_hp[seat]-hp[seat]) and
                                os.environ.get('SOKURL_WEATHER_HP_AUDIT') != '1'):
                            raise RuntimeError('HP change outside covered native contact paths')
                self.previous_hp = hp
                result.diagnostics['native_combat_events'] = events
                result.diagnostics.update(self.passive_qualifier.observe(raw,events))
        self.last_time_step=result
        return result

    def save_branch_state(self):
        if (self.mode!='animation' or not self.shared_teacher_context or
                getattr(self,'compact',False) or getattr(self,'split_seats',False) or self.native_combat is None):
            raise RuntimeError('branch continuation requires full shared animation and combat events')
        if not hasattr(self,'last_time_step') or self.last_time_step.frame<1:
            raise RuntimeError('branch requires an observed native frame >=1')
        state=deepcopy({name:getattr(self,name) for name in
            ('combat_events','previous_hp','input_lineage','passive_qualifier','last_time_step')})
        # NativeReader mirrors the original Lua API's previous card/special slots.
        # Restoring game RAM alone does not restore this decoder memory.
        state['shared_reader_previous']=deepcopy(self.shared_reader.previous)
        return state

    def restore_branch_state(self, state, raw):
        if int(raw.frameId)!=state['last_time_step'].frame:
            raise RuntimeError('reader checkpoint frame mismatch')
        state=deepcopy(state)
        previous=state.pop('shared_reader_previous')
        for name,value in state.items():setattr(self,name,value)
        segment=int(raw.segmentId)
        self.shared_reader.previous=previous
        self.shared_reader.segment=segment
        self.combat_events.segment=segment
        self.input_lineage.segment=segment
        self.last_time_step.diagnostics['segment']=segment
        for kind in ('combat_events','native_combat_events'):
            for event in self.last_time_step.diagnostics.get(kind,()):
                if 'segment' in event:event['segment']=segment
        return deepcopy(self.last_time_step)

    def close(self):
        errors = []
        if self.resources and hasattr(self, 'verified_frames'):
            print(f"Verified split reader game={self.pid} frames={self.verified_frames}", flush=True)
        while self.resources:
            try:
                self.resources.pop().close()
            except Exception as error:
                errors.append(repr(error))
        if errors:
            raise RuntimeError(f"cannot close observation readers: {errors}")
