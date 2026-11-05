"""Bounded native acceptance experiments through existing Platform APIs only."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import time

from sokurl_platform import sokurl
from sokurl_platform.bridge_shared import BridgeClient, calculate_state_hash
from sokurl_platform.combat_capture import CombatCaptureClient
from sokurl_platform.command_input import CommandPlayer, compile_commands, NEUTRAL
from sokurl_platform.frames import wait_for_frame_zero
from sokurl_platform.frame_validation import PracticeInstance, copy_state
from sokurl_platform.headless_validation import step_group
from sokurl_platform.memory import ProcessMemory
from sokurl_platform.native_action_state import NativeActionStateReader

ROOT=Path(__file__).resolve().parents[2]
COMMANDS=('5A','2A','6A','5B','2B','5C','2C','8','27','28','29','66','flight','236B','22B','623B')
SEED=73921


def save(path, value):
    path.write_text(json.dumps(value,indent=2),encoding='utf-8')


def program(command, tap=2):
    return compile_commands('6D{12}' if command=='flight' else command,
                            tap_frames=tap,release_frames=tap)


def projection(raw, extra):
    p,q=raw.p1,raw.p2
    if (int(p.actionId)!=extra['action'] or int(p.sequenceId)!=extra['sequence']
            or int(p.frameFlags)!=extra['frame_flags']):
        raise RuntimeError('existing paused raw/native-action readers disagree')
    return dict(frame=int(raw.frameId),segment=int(raw.segmentId),character=int(p.characterId),
        action=int(p.actionId),sequence=int(p.sequenceId),subsequence=int(p.subsequenceId),
        elapsed=int(p.elapsedInSubsequence),frame_flags=int(p.frameFlags),hitstop=int(p.hitstop),
        time_stop=int(p.timeStop),untech=int(p.untech),airborne=bool(p.airborne),
        spirit=int(p.spirit),hp=int(p.hp),facing=int(p.facing),x=float(p.x),y=float(p.y),
        speed_x=float(p.speedX),speed_y=float(p.speedY),weather=int(raw.activeWeather),
        skill_levels=list(p.skillLevels),opponent_action=int(q.actionId),opponent_x=float(q.x),
        opponent_y=float(q.y),opponent_hp=int(q.hp),native_action=extra)


class Probe:
    def __init__(self):
        self.processes=[];self.clients=[];self.events=[];self.memories=[];self.readers=[]
        self.total_frames=0;self.resets=[];self.weather_acks=[]

    def launch(self):
        for characters in ((0,1),(1,0)):
            process=sokurl._launch_vs_group_from_title(1,40,headless=True,unlimited=True,
                seed=SEED,pause_at_start=True,characters=characters,cards_disabled=True,
                original_replay_recording=False,stage=0,music=0)[0]
            self.processes.append(process)
            client=BridgeClient(process.pid);self.clients.append(client)
            wait_for_frame_zero(client,process.pid,40)
            event=CombatCaptureClient(process.pid);self.events.append(event)
            if not event.native_input_counters or client.original_replay_recording_enabled or not client.fresh_reset_enabled:
                raise RuntimeError('requested existing input capabilities unavailable')
            memory=ProcessMemory(process.pid);self.memories.append(memory)
            self.readers.append(NativeActionStateReader(memory))
            sequence=client.set_fixed_weather('clear')
            ack=client.wait_for_ack(sequence,5)
            self.weather_acks.append(dict(sequence=sequence,ack=ack.ack_seq,result=ack.result_name))
            # Existing EngineBatch resets after this command invalidates the
            # old checkpoint. Verify actual Clear state after that reset.
            if ack.ack_seq!=sequence:raise RuntimeError('Clear command not acknowledged')

    def reset(self):
        began=time.monotonic()
        pending=[]
        for client in self.clients:
            segment=int(client.snapshot().latest.segmentId)+1
            pending.append((client.reset_episode(SEED),segment))
        for c,(seq,segment) in zip(self.clients,pending):c.wait_for_reset(seq,segment,SEED,40)
        self.resets.append(time.monotonic()-began)
        for event in self.events:event.drain()
        # Match the existing validated command-player preflight's600F warmup.
        self.step([NEUTRAL,NEUTRAL],[NEUTRAL,NEUTRAL],read=False)
        remaining=599
        while remaining:
            count=min(32,remaining)
            for c,e in zip(self.clients,self.events):
                target=c.snapshot().game_frame+count
                sequence=c.step(count)
                deadline=time.monotonic()+5
                while True:
                    ack=c.snapshot()
                    if ack.ack_seq==sequence and ack.game_frame==target and ack.run_state_name=='PAUSED':break
                    if ack.game_frame>target or time.monotonic()>deadline:break
                    time.sleep(.001)
                if ack.game_frame!=target or ack.run_state_name!='PAUSED':
                    raise RuntimeError('neutral batch warmup boundary mismatch')
                c.drain_frames();e.drain()
            self.total_frames+=2*count;remaining-=count
        for c in self.clients:
            raw=c.snapshot().latest
            if raw.activeWeather!=21 or raw.p1.actionId!=0 or raw.p2.actionId!=0:
                raise RuntimeError('idle Clear fixture not ready')
            if any(raw.p1.skillLevels) or any(raw.p2.skillLevels):
                raise RuntimeError('default exported skill level fixture changed')

    def place(self, condition, source):
        for p,c in zip(self.processes,self.clients):
            raw=copy_state(c.snapshot().latest)
            raw.p1.x=400.;raw.p2.x=(560. if source=='5B' else 440.) if condition!='whiff' else 1100.
            instance=PracticeInstance(p,c,0)
            instance.apply_simple(raw)
            c.drain_frames()
        for event in self.events:event.drain()

    def step(self, attackers, defenders, read=True):
        # The existing group helper supports one common pair. Submit differing
        # lane commands sequentially; never implement another native scheduler.
        values=[];native=[]
        for n,client in enumerate(self.clients):
            expected=client.snapshot().game_frame+1
            raw=step_group([client],tuple(attackers[n]),tuple(defenders[n]),expected)[0]
            if raw.stateHash!=calculate_state_hash(raw):raise RuntimeError('native hash mismatch')
            if client.snapshot().dropped_frames:raise RuntimeError('frame ring loss')
            client.drain_frames();events=self.events[n].drain()
            native.append(events)
            values.append(projection(raw,self.readers[n].read(0)) if read else raw)
        self.total_frames+=2
        return values,native

    def snapshot(self):
        return [projection(c.snapshot().latest,r.read(0)) for c,r in zip(self.clients,self.readers)]

    def trial(self, source, condition='whiff', successor=None, submit_age=None, tap=2, horizon=150):
        self.reset();self.place(condition,source)
        defender=(1,1,0,0,0,0,0,0) if condition=='block' else NEUTRAL
        if source=='flight':
            prep=[CommandPlayer(compile_commands('8 (12)')) for _ in (0,1)]
            for _ in range(16):
                raw=self.snapshot()
                self.step([p.next(s['frame'],s['facing'],segment=s['segment']) for p,s in zip(prep,raw)],
                          [defender,defender],read=False)
        current=self.snapshot()
        source_players=[CommandPlayer(program(source)) for _ in (0,1)]
        next_players=[None,None]
        rows=[dict(character=s['character'],source=source,condition_requested=condition,
            successor=successor,submit_age=submit_age,recipe_tap=tap,
            adapter='ORIGINAL_RECORDING_OFF_COUNTERS_ON_FRESH_RESET_ON',
            command_start=s['frame'],states=[s],events=[],submitted=[],source_entry=None,
            actual_submission=None,submission_state=None) for s in current]
        for tick in range(horizon):
            keys=[]
            for lane,(row,base,s) in enumerate(zip(rows,source_players,current)):
                elapsed=tick
                if successor is not None and elapsed==submit_age:
                    next_players[lane]=CommandPlayer(program(successor,tap))
                    row['actual_submission']=s['frame'];row['submission_state']=s
                player=next_players[lane] or base
                values=player.next(s['frame'],s['facing'],segment=s['segment'])
                keys.append(values);row['submitted'].append(list(values))
            current,native=self.step(keys,[defender,defender])
            for lane,row in enumerate(rows):
                row['states'].append(current[lane])
                row['events'].extend(native[lane])
                if next_players[lane]:next_players[lane].observe_native(native[lane],0)
                else:source_players[lane].observe_native(native[lane],0)
        for row in rows:
            row['accepted_attacks']=[dict(frame=e['frame'],before=e['action_before'],after=e['action_after'],
                scope=e.get('native_input_scope'),lineage=e.get('lineage')) for e in row['events']
                if e['kind']=='ACTION_TRANSITION' and e['attacker_seat']==0 and e.get('accepted')]
            row['contacts']=[e for e in row['events'] if e['kind'] in
                ('HIT_RESOLUTION','BLOCK_HIGH_RESOLUTION','BLOCK_LOW_RESOLUTION') and e['attacker_seat']==0]
            row['observed_feedback']=sorted({e['hit_or_block'] for e in row['contacts']}) or ['NO_CONTACT_OBSERVED']
            row['states_sha256']=hashlib.sha256(json.dumps(row['states'],sort_keys=True).encode()).hexdigest()
        return rows

    def close(self):
        for resource in (*self.events,*self.memories,*self.clients):resource.close()
        for p in self.processes:
            if p.is_running():sokurl.shutdown(5,p.pid)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--phase',choices=('smoke','baselines','windows','controller'),default='smoke')
    args=parser.parse_args()
    out=args.output.resolve()
    if out.exists() or not out.is_relative_to(ROOT/'rl/runs'):raise ValueError('new run inside rl/runs required')
    out.mkdir(parents=True)
    os.environ.update(SOKURL_COMBAT_EVENTS='1',SOKURL_NATIVE_INPUT_COUNTERS='1',SOKURL_FRESH_RESET='1',
        SOKURL_HEADLESS_RENDER='1',SOKURL_UNLIMITED_PACING='1',SOKURL_MUTE_AUDIO='1',SOKURL_REPLAY_INPUT_CAPTURE='0')
    probe=Probe();report=dict(status='RUNNING',phase=args.phase,cases=[],native_readers_modified=False)
    began=time.monotonic()
    try:
        probe.launch()
        if args.phase=='windows':
            from opportunity_window_trials import run_windows
            run_windows(probe,out,report)
            return
        if args.phase=='controller':
            from opportunity_controller_trials import run_controller
            run_controller(probe,out,report)
            return
        tasks=[('5A','whiff'),('5B','whiff'),('5A','hit'),('5A','block'),('5A','whiff')]
        if args.phase=='baselines':
            tasks=[(c,'whiff') for c in COMMANDS]+[(c,k) for c in ('5A','5B','5C') for k in ('hit','block')]
        for index,(command,condition) in enumerate(tasks):
            rows=probe.trial(command,condition)
            name=f'baseline-{index:03d}-{command}-{condition}.json.gz'
            with gzip.open(out/name,'wt',encoding='utf-8') as stream:json.dump(rows,stream)
            summary=dict(file=name,source=command,condition=condition,characters=[])
            for row in rows:
                actions=sorted({s['action'] for s in row['states']})
                summary['characters'].append(dict(character=row['character'],actions=actions,
                    accepted=row['accepted_attacks'],feedback=row['observed_feedback'],
                    initial=row['states'][0],final=row['states'][-1],states_sha256=row['states_sha256']))
            report['cases'].append(summary);save(out/'report.json',report)
            print(json.dumps(dict(case=index,source=command,condition=condition,
                actions=[r['actions'] for r in summary['characters']],feedback=[r['feedback'] for r in summary['characters']])),flush=True)
        if args.phase=='smoke':
            first,last=report['cases'][0],report['cases'][-1]
            for x,y in zip(first['characters'],last['characters']):
                # Segment/frame pointers are not equality keys across a reload.
                assert x['actions']==y['actions']
                assert [(e['frame'],e['after']) for e in x['accepted']]==[(e['frame'],e['after']) for e in y['accepted']]
            assert all(r['feedback']==['HIT'] for r in report['cases'][2]['characters'])
            assert all(r['feedback']==['BLOCK'] for r in report['cases'][3]['characters'])
        report['status']='PASS_CONTROLLED_SMOKE' if args.phase=='smoke' else 'COMPLETE_BASELINES_NOT_FULL_LEGALITY'
    except BaseException as error:
        report.update(status='FAIL',error=repr(error));raise
    finally:
        probe.close();report.update(seconds=time.monotonic()-began,frames=probe.total_frames,
            reset_seconds=probe.resets,weather_acks=probe.weather_acks)
        save(out/'report.json',report)


if __name__=='__main__':main()
