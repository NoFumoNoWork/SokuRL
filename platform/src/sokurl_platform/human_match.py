"""Frame-synchronous local play with an external inference process.

The SDK does not import a learning framework. The worker reads the paused native
frame; the host alone advances it. Human keys are sampled independently and
submitted alongside the worker's keys using the existing two-seat input API.
"""
from __future__ import annotations

import json
import queue
import subprocess
import threading
import time


NEUTRAL = (0,) * 8

class ModelCharacterMismatch(RuntimeError):
    def __init__(self,seat,actual):
        self.seat,self.actual=seat,actual
        side='P1（左侧）' if seat==0 else 'P2（右侧）'
        super().__init__(f'模型座位配置为 {side}，但该座位当前不是魔理沙（角色ID：{actual}）。\n\n'
                         '当前模型只支持操控魔理沙，本次接管已停止。\n'
                         '请检查 MATCH/config.toml 中的 model.seat，并确认该座位选择了魔理沙。')


def require_marisa(raw,seat):
    if type(seat) is not int or seat not in (0,1):raise ValueError('explicit AI seat zero or one required')
    actual=int((raw.p1,raw.p2)[seat].characterId)
    if actual!=1:raise ModelCharacterMismatch(seat,actual)


def show_character_warning(error):
    import ctypes
    from ctypes import wintypes
    user=ctypes.WinDLL('user32',use_last_error=True)
    user.MessageBoxW.argtypes=[wintypes.HWND,wintypes.LPCWSTR,wintypes.LPCWSTR,wintypes.UINT]
    user.MessageBoxW.restype=ctypes.c_int
    return user.MessageBoxW(None,str(error),'SokuRL 人机对战：角色配置警告',0x30|0x40000)



def checked_keys(values):
    values = tuple(values)
    if (len(values) != 8 or any(type(v) is not int for v in values)
            or any(v not in (-1, 0, 1) for v in values[:2])
            or any(v not in (0, 1) for v in values[2:])):
        raise ValueError("eight logical axes/buttons required")
    return values


class PolicyWorker:
    """One bounded JSON request at a time; a dead worker cannot hang the game."""

    def __init__(self, command, stderr, *, timeout=30.):
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=stderr, text=True, encoding="utf-8",
            bufsize=1, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        self.timeout, self.sequence, self.broken = timeout, 0, False
        self.replies = queue.Queue()
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()

    def _read(self):
        try:
            for line in self.process.stdout:
                self.replies.put(json.loads(line))
        except BaseException as error:
            self.replies.put(error)
        finally:
            self.replies.put(EOFError("policy worker closed"))

    def request(self, kind, **data):
        if self.process.poll() is not None:
            raise RuntimeError(f"policy worker exited: {self.process.returncode}")
        self.sequence += 1
        self.process.stdin.write(json.dumps(dict(id=self.sequence, kind=kind, **data)) + "\n")
        self.process.stdin.flush()
        try:
            reply = self.replies.get(timeout=self.timeout)
        except queue.Empty as error:
            self.broken = True
            raise TimeoutError(f"policy request {kind} timed out") from error
        if isinstance(reply, BaseException):
            raise reply
        if reply.get("id") != self.sequence or not reply.get("ok"):
            detail=reply.get('error',str(reply))
            raise RuntimeError(f"policy request {kind} failed: {detail[-3000:]}")
        return reply["result"]

    def close(self):
        if self.process.poll() is None:
            try:
                if not self.broken:
                    try:
                        self.request("close")
                    except OSError:
                        # A failed worker can exit between poll() and writing.
                        # Still close pipes and reap the process below.
                        try:
                            self.process.wait(timeout=1)
                        except subprocess.TimeoutExpired:
                            raise
                        if self.process.returncode == 0:
                            raise
            finally:
                try:
                    self.process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.process.terminate()
                    self.process.wait(timeout=5)
        self.process.stdin.close()
        self.reader.join(timeout=2)
        self.process.stdout.close()


class KeyboardControls:
    """Arrows + Z/X/C/A/S/D, only while this game's window has focus.

    Native sessions use F6 pause/resume and F10 exit; menus use original profiles.
    Legacy direct tests use F5 fresh match and Escape exit.
    These are host keyboard controls, not a mutation of TH123 player profiles.
    """

    def __init__(self, pid, *, native_session=False):
        self.native_session=native_session
        import ctypes
        from ctypes import wintypes
        self.ctypes, self.user = ctypes, ctypes.WinDLL("user32", use_last_error=True)
        self.user.GetForegroundWindow.restype = wintypes.HWND
        self.user.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
        self.user.GetAsyncKeyState.argtypes = [ctypes.c_int]
        self.user.GetAsyncKeyState.restype = ctypes.c_short
        self.pid, self.previous = pid, set()

    def read(self, frame):
        from ctypes import wintypes
        owner = wintypes.DWORD()
        self.user.GetWindowThreadProcessId(self.user.GetForegroundWindow(), self.ctypes.byref(owner))
        if owner.value != self.pid:
            self.previous.clear()
            return dict(keys=NEUTRAL, focused=False, stop=False, reset=False, pause=False)
        held = {k for k in (0x25, 0x27, 0x26, 0x28, 0x5A, 0x58, 0x43, 0x41, 0x53, 0x44,
                             0x1B, 0x74, 0x75, 0x79) if self.user.GetAsyncKeyState(k) & 0x8000}
        edges = held - self.previous
        self.previous = held
        keys = (int(0x27 in held)-int(0x25 in held), int(0x28 in held)-int(0x26 in held),
                *(int(k in held) for k in (0x5A, 0x58, 0x43, 0x41, 0x53, 0x44)))
        return dict(keys=keys, focused=True, stop=(0x79 in held if getattr(self,'native_session',False) else 0x1B in held),
                    reset=0x74 in edges, pause=0x75 in edges)


def wait_paused(bridge, sequence, *, frame=None, segment=None, timeout=5.):
    from .bridge_shared import wait_for_steps
    if type(frame) is not int or frame < 0 or segment is None:
        raise ValueError('explicit target frame and segment required')
    # Reuse Batch's physical completion contract. Remaining/result can describe
    # the replay history limit (4096F), independently of successful game stepping.
    state=wait_for_steps([bridge],[sequence],[frame],timeout)[0]
    if not state.in_gameplay or state.latest.segmentId!=segment:
        raise RuntimeError('native step crossed the requested match boundary')
    return state


def play_frames(bridge, policy, controls, *, seed, ai_seat=0, max_frames=0,
                smoke_round_frames=0, record=lambda event: None, alive=lambda: True):
    if ai_seat not in (0, 1) or max_frames < 0 or smoke_round_frames < 0:
        raise ValueError("explicit seat and nonnegative limits required")
    current = bridge.snapshot()
    if not current.in_gameplay or current.run_state_name != "PAUSED" or current.game_frame != 0:
        raise RuntimeError("human play must begin at a paused real frame zero")
    require_marisa(current.latest,ai_seat)
    frames, matches, decisions, paused = 0, 1, 0, False
    wall_start = time.perf_counter()
    active_wall, policy_wall, engine_wall = 0., 0., 0.
    ended = False
    policy.request("attach", pid=bridge.pid, seat=ai_seat)
    bridge.drain_frames()
    while not max_frames or frames < max_frames:
        if not alive():
            record(dict(kind='game_closed'))
            break
        command = controls.read(int(current.game_frame))
        if command["stop"]:
            break
        if command["pause"]:
            paused = not paused
        reset = command["reset"] or (smoke_round_frames and current.game_frame >= smoke_round_frames)
        if reset:
            # Consume the last executed frame before discarding this match. Its
            # contact records must not leak into the next frame-zero read.
            policy.request('settle',frame=int(current.game_frame),segment=int(current.latest.segmentId))
            before = int(current.latest.segmentId)
            sequence = bridge.reset_episode((seed + matches) % 0xFFFFFFFF)
            bridge.wait_for_reset(sequence, before + 1, (seed + matches) % 0xFFFFFFFF, 40)
            current = bridge.snapshot()
            bridge.drain_frames()
            matches += 1
            ended = False
            record(dict(kind="match_reset", segment=int(current.latest.segmentId), seed=(seed+matches-1) % 0xFFFFFFFF))
        require_marisa(current.latest,ai_seat)
        if paused or not command["focused"] or ended:
            time.sleep(.01)
            continue
        start = time.perf_counter()
        reply = policy.request("frame", frame=int(current.game_frame), segment=int(current.latest.segmentId))
        policy_wall += time.perf_counter() - start
        keys = checked_keys(reply["keys"])
        decisions += int(reply["decision"])
        human = checked_keys(command["keys"])
        both = (keys, human) if ai_seat == 0 else (human, keys)
        tick = time.perf_counter()
        target_frame, target_segment = int(current.game_frame)+1, int(current.latest.segmentId)
        sequence = bridge.step_with_inputs(*both)
        current = wait_paused(bridge, sequence, frame=target_frame, segment=target_segment)
        native_wall = time.perf_counter() - tick
        engine_wall += native_wall
        active_wall += time.perf_counter() - start
        frames += 1
        captured = bridge.drain_frames()
        if len(captured) != 1 or captured[0].frameId != current.game_frame:
            raise RuntimeError("lost or duplicated human-play simulation frame")
        if current.latest.p1.hp <= 0 or current.latest.p2.hp <= 0:
            ended = True
            record(dict(kind="ko", frame=int(current.game_frame), hp=[current.latest.p1.hp,current.latest.p2.hp]))
        if reply["decision"] or frames <= 16:
            record(dict(kind="decision" if reply["decision"] else "input_check", frame=int(current.game_frame)-1,
                        segment=int(current.latest.segmentId), action=reply.get("action"),
                        ai=list(keys), human=list(human),
                        consumed=[[getattr(getattr(current.latest,n).input,k) for k,_ in getattr(current.latest,n).input._fields_]
                            for n in ("p1","p2")]))
    return dict(frames=frames, matches=matches, decisions=decisions,
                wall_seconds=time.perf_counter()-wall_start, active_seconds=active_wall,
                policy_seconds=policy_wall, engine_seconds=engine_wall,
                active_fps=frames/active_wall if active_wall else 0., ai_seat=ai_seat,
                keyboard="Arrows + Z/X/C/A/S/D; F5 new match; F6 pause; Esc exit")


def release_to_game(bridge):
    """Clear both controlled input leases, then restore the original game loop."""
    sequence=bridge.release()
    bridge.wait_for_ack(sequence,timeout=2.)
    sequence=bridge.run()
    bridge.wait_for_ack(sequence,timeout=2.)


def play_matches(bridge, lifecycle, policy, controls, *, ai_seat, max_frames=0,
                 record=lambda event:None, alive=lambda:True, warn=show_character_warning):
    """Selection -> complete native match -> native postmatch -> next frame zero.

    A small-round KO never terminates takeover. The opt-in Bridge publishes the
    original engine scores and pauses the deciding frame until it is consumed.
    Outside active play all keyboard/menu/replay processing belongs to TH123.
    """
    if ai_seat not in (0,1) or max_frames<0:raise ValueError('explicit seat/limit required')
    frames=matches=decisions=0
    active=None;rejected=None;paused=False;last_round=None;last_score=None;ko=None
    started=time.perf_counter()
    while alive() and (not max_frames or frames<max_frames):
        status=lifecycle.snapshot()
        command=controls.read(status.frame)
        if command['stop']:break
        if active is not None and (status.phase!='battle' or status.match!=active):
            current=bridge.snapshot()
            settled=(status.phase=='postmatch' and status.match==active and current.run_state_name=='PAUSED')
            policy.request('end_match',frame=int(current.game_frame),segment=active,settle=settled)
            if settled:
                release_to_game(bridge)
            record(dict(kind='takeover_released',match=active,phase=status.phase,scores=list(status.scores)))
            active=None;paused=False
        if status.phase == 'postmatch' and status.match == rejected:
            release_to_game(bridge)
            rejected = None
        if status.phase!='battle' or status.match==rejected:
            time.sleep(.01)
            continue
        current=bridge.snapshot()
        if active is None:
            if (current.run_state_name!='PAUSED' or current.game_frame!=0 or
                    int(current.latest.segmentId)!=status.match):
                raise RuntimeError('New human match must expose its real paused frame zero')
            try:require_marisa(current.latest,ai_seat)
            except ModelCharacterMismatch as error:
                warn(error);rejected=status.match;release_to_game(bridge)
                record(dict(kind='character_rejected',match=status.match,actual=error.actual,seat=ai_seat))
                continue
            policy.request('begin_match',pid=bridge.pid,seat=ai_seat)
            active=status.match;matches+=1;last_round=None;last_score=None;ko=None
            bridge.drain_frames()
            record(dict(kind='takeover_started', match=active, seat=ai_seat, frame=int(current.game_frame),
                        characters=[int(current.latest.p1.characterId), int(current.latest.p2.characterId)],
                        stage=status.stage, music=status.music, cards_disabled=status.cards_disabled))
        if status.round!=last_round or status.scores!=last_score:
            record(dict(kind='native_round',match=active,round=status.round,scores=list(status.scores),frame=int(current.game_frame)))
            last_round=status.round;last_score=status.scores
        if command['pause']:paused=not paused
        if paused or not command['focused']:
            time.sleep(.01)
            continue
        reply=policy.request('frame',frame=int(current.game_frame),segment=active)
        keys=checked_keys(reply['keys']);human=checked_keys(command['keys'])
        target=int(current.game_frame)+1
        inputs=(keys,human) if ai_seat==0 else (human,keys)
        seq=bridge.step_with_inputs(*inputs)
        current=wait_paused(bridge,seq,frame=target,segment=active)
        captured=bridge.drain_frames()
        if len(captured)!=1 or captured[0].frameId!=target:
            raise RuntimeError(f'Lost or repeated frame during full human match: target={target}, segment={active}, captured={[(int(f.segmentId),int(f.frameId)) for f in captured]}, dropped={current.dropped_frames}')
        frames+=1;decisions+=int(reply['decision'])
        hp=(int(current.latest.p1.hp),int(current.latest.p2.hp))
        if min(hp)>0:ko=None
        if min(hp)<=0 and ko is None:
            ko=True
            record(dict(kind='small_round_ko',match=active,round=status.round,frame=target,hp=list(hp)))
        if reply['decision']:
            record(dict(kind='decision',match=active,frame=target-1,action=reply.get('action'),ai=list(keys),human=list(human),
                        consumed=[[getattr(getattr(current.latest,n).input,k) for k,_ in getattr(current.latest,n).input._fields_]
                                  for n in ('p1','p2')]))
    if active is not None and alive():
        current=bridge.snapshot()
        policy.request('end_match',frame=int(current.game_frame),segment=active,settle=True)
        release_to_game(bridge)
    return dict(frames=frames,matches=matches,decisions=decisions,wall_seconds=time.perf_counter()-started,
                ai_seat=ai_seat,flow='native selection/full match/postmatch/next match',training=False)
