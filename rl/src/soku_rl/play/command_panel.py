"""Process-attached command console; never launches or terminates games."""
from __future__ import annotations

import argparse
import json
import queue
import threading
import time
import subprocess
import psutil
import ctypes
from datetime import datetime
from pathlib import Path

from sokurl_platform.command_input import NEUTRAL, DIRECTIONS
from sokurl_platform.combat_capture import CombatCaptureClient
from sokurl_platform.frame_validation import InputPair, PracticeInstance
from sokurl_platform.bridge_shared import BridgeClient
from soku_rl.env.encoding import decode_action
from soku_rl.policy.god.command_intents import SourceCommandCompiler, intent_catalog
from soku_rl.policy.god.package import ScriptPackage
from soku_rl.rl.immediate_commands import ImmediateController, RELEASE, HOLD_COMMANDS

ROOT = Path(__file__).resolve().parents[4]
CATALOG = intent_catalog()


def key_text(keys):
    direction = next(d for d, axes in DIRECTIONS.items() if tuple(keys[:2]) == axes)
    buttons = ''.join(b for b, v in zip('ABCDEF', keys[2:]) if v)
    return str(direction) + buttons


def command_groups():
    return {
        'Attacks': [i for i,e in enumerate(CATALOG) if e['kind']=='source'
                    and e['helper']=='key_event'],
        'Skills': [i for i,e in enumerate(CATALOG) if e['kind'] in ('source','source_hold')
                   and e['helper'].startswith('lvr') and e['helper'] not in ('lvr66','lvr44')],
        'Movement': [i for i,e in enumerate(CATALOG) if e['kind']=='movement'
                     or e.get('helper') in ('lvr66','lvr44')],
        'Holds': [i for i,e in enumerate(CATALOG) if e['kind']=='hold'],
        'Taps': [i for i,e in enumerate(CATALOG) if e.get('helper')=='key_event2'],
    }


def process_choices():
    return [(p.pid,p.info.get('exe') or 'path unavailable')
            for p in psutil.process_iter(['name','exe']) if (p.info.get('name') or '').lower()=='th123.exe']


class AttachedInstance(PracticeInstance):
    """Borrow an existing game; closing this connection must not terminate it."""
    def __init__(self,pid,client,was_running,guard=None):
        super().__init__(psutil.Process(pid),client,0)
        self.was_running=was_running;self.guard=guard

    def close(self):
        try:
            if self.was_running:
                sequence=self.client.run();self.client.wait_for_ack(sequence,timeout=2.)
        finally:
            try:self.client.close()
            finally:
                if getattr(self,'guard',None):self.guard.close()


class InputOwnership:
    """Named per-PID ownership shared by independent panel processes."""
    def __init__(self,pid):
        from ctypes import wintypes
        self.kernel=ctypes.WinDLL('kernel32',use_last_error=True)
        self.kernel.CreateMutexW.argtypes=[ctypes.c_void_p,wintypes.BOOL,wintypes.LPCWSTR]
        self.kernel.CreateMutexW.restype=wintypes.HANDLE
        self.kernel.CloseHandle.argtypes=[wintypes.HANDLE]
        self.kernel.ReleaseMutex.argtypes=[wintypes.HANDLE]
        ctypes.set_last_error(0)
        self.handle=self.kernel.CreateMutexW(None,True,f'Local\\SokuRL_CommandPanel_Control_{pid}')
        if not self.handle:raise ctypes.WinError(ctypes.get_last_error())
        if ctypes.get_last_error()==183:
            self.kernel.CloseHandle(self.handle);self.handle=None
            raise RuntimeError('Another command panel owns this process; no control acquired')

    def close(self):
        if self.handle:
            self.kernel.ReleaseMutex(self.handle);self.kernel.CloseHandle(self.handle);self.handle=None


def save_screenshot(rect,path):
    x,y,w,h=map(int,rect)
    target=str(path).replace("'","''")
    script=("Add-Type -AssemblyName System.Drawing;"
        f"$b=[Drawing.Bitmap]::new({w},{h});$g=[Drawing.Graphics]::FromImage($b);"
        f"try{{$g.CopyFromScreen({x},{y},0,0,[Drawing.Size]::new({w},{h}));"
        f"$b.Save('{target}',[Drawing.Imaging.ImageFormat]::Png)}}finally{{$g.Dispose();$b.Dispose()}}")
    subprocess.run(['powershell.exe','-NoProfile','-NonInteractive','-Command',script],check=True,
        creationflags=subprocess.CREATE_NO_WINDOW,capture_output=True,text=True)


class PracticeCommands:
    """Exactly one game, one controller and one frame owner. No input queue."""
    def __init__(self, compiler, instance, capture):
        self.controller=ImmediateController(compiler)
        self.instance,self.capture=instance,capture
        self.latest=instance.state
        self.requested='None'
        self.last_acceptance='None observed'

    def state(self):
        p=self.latest.p1
        return dict(frame=int(self.latest.frameId),segment=int(self.latest.segmentId),
            facing=int(p.facing),action=int(p.actionId),hitstop=int(p.hitstop),frame_flags=int(p.frameFlags))

    def select(self, command):
        # Controller rejects BEFORE mutating an occupied program. There is no
        # queued click that can unexpectedly start after its original context.
        self.controller.select(int(command)*4,self.state())
        self.requested=CATALOG[command]['name']

    def tick(self):
        submitted=decode_action(self.controller.tick(self.state())).inputs
        self.latest=self.instance.step(InputPair(submitted,NEUTRAL))
        if int(self.latest.p1.characterId)!=1 or int(self.latest.p2.characterId)!=0:
            raise RuntimeError('Practice character contract changed')
        events=self.capture.drain()
        samples=[e for e in events if e['kind']=='NATIVE_INPUT_SAMPLE' and e.get('attacker_seat')==0]
        if not samples:
            raise RuntimeError('No native consumed-input sample; refusing to display submitted input as consumed')
        consumed=[]
        for sample in samples:
            raw=sample['native_inputs_before']
            keys=tuple((int(v>0)-int(v<0)) if i<2 else int(v>0) for i,v in enumerate(raw))
            if keys!=submitted:
                raise RuntimeError('Submitted keys differ from actual native consumption: '+json.dumps(
                    dict(frame=int(self.latest.frameId),submitted=submitted,samples=samples)))
            consumed.append(keys)
        for e in events:
            if e['kind']=='ACTION_TRANSITION' and e.get('attacker_seat')==0 and e.get('accepted'):
                self.last_acceptance=f"F{e['frame']}: action {e['action_after']} / motion {e.get('command_combination_before')}"
        self.controller.observe(events,0,self.state())
        active=self.controller.execution is not None
        p=self.latest.p1
        return dict(frame=int(self.latest.frameId),consumed=consumed[-1],submitted=submitted,
            requested=self.requested,busy=active,can_release=active and self.controller.active in HOLD_COMMANDS,
            action=int(p.actionId),sequence=int(p.sequenceId),pose=int(p.subsequenceId),
            animation_frame=int(p.animationFrame),hitstop=int(p.hitstop),
            last_acceptance=self.last_acceptance,
            owner=CATALOG[self.controller.active]['name'] if active else 'Idle',
            context=self.controller.context(),events=events)

    def close(self):
        try:
            sequence=self.instance.client.release()
            self.instance.client.wait_for_ack(sequence,timeout=2.)
        finally:
            try:self.capture.close()
            finally:self.instance.close()


def worker(requests,updates,stop,output,*,smoke=False):
    session=None;client=None;pid=None;frames=0;error=None;started=time.perf_counter()
    try:
        updates.put(('status','Disconnected | no game started or modified'))
        with (output/'events.jsonl').open('w',encoding='utf-8') as log:
            while not stop.is_set():
                tick_started=time.perf_counter()
                try:request=requests.get_nowait()
                except queue.Empty:request=None
                if request:
                    try:
                        if request['kind'] in ('attach','detach'):
                            if session:session.close();session=None;client=None
                            if client:client.close();client=None
                            updates.put(('connected',False))
                            if request['kind']=='attach':
                                pid=request['pid'];client=BridgeClient(pid)
                                client.snapshot()
                                updates.put(('connected',True))
                                updates.put(('status',f'PID {pid} | READ ONLY | no event ring consumed'))
                            else:pid=None;updates.put(('status','Disconnected'))
                        elif request['kind']=='control':
                            if not client or session:raise RuntimeError('Attach read-only first')
                            snapshot=client.snapshot()
                            if not snapshot.in_gameplay:raise RuntimeError('Selected game is not in gameplay')
                            if (snapshot.latest.p1.characterId,snapshot.latest.p2.characterId)!=(1,0):
                                raise RuntimeError('Input console currently requires Marisa P1 / Reimu P2')
                            package=ScriptPackage(ROOT/'third_party/th123_ai/package/th123ai/script',
                                ROOT/'third_party/th123_ai/source/th123_ai/api.ai')
                            compiler=SourceCommandCompiler(package)
                            capture=CombatCaptureClient(pid)
                            if not capture.native_input_counters:
                                capture.close();raise RuntimeError('Input control needs existing native input-counter capability')
                            was_running=snapshot.run_state_name!='PAUSED'
                            try:guard=InputOwnership(pid)
                            except BaseException:capture.close();raise
                            try:
                                sequence=client.pause();client.wait_for_ack(sequence,timeout=2.)
                                client.drain_frames();capture.drain()
                                session=PracticeCommands(compiler,AttachedInstance(pid,client,was_running,guard),capture)
                            except BaseException:
                                capture.close();guard.close()
                                if was_running:
                                    sequence=client.run();client.wait_for_ack(sequence,timeout=2.)
                                raise
                            updates.put(('status',f'PID {pid} | EXCLUSIVE FRAME CONTROL | P2 neutral / no AI'))
                        elif request['kind']=='command':
                            if not session:raise RuntimeError('Read-only connection cannot submit inputs')
                            session.select(request['command'])
                    except Exception as rejected:
                        updates.put(('rejected',str(rejected)))
                        log.write(json.dumps(dict(kind='REJECTED',request=request,reason=str(rejected)))+'\n')
                if session:
                    row=session.tick();row['controlled']=True;frames+=1
                    updates.put(('frame',row));log.write(json.dumps(row)+'\n')
                elif client:
                    snapshot=client.snapshot();p=snapshot.latest.p1
                    updates.put(('frame',dict(frame=int(snapshot.game_frame),consumed=None,controlled=False,
                        requested='None',busy=False,can_release=False,action=int(p.actionId),sequence=int(p.sequenceId),
                        pose=int(p.subsequenceId),animation_frame=int(p.animationFrame),hitstop=int(p.hitstop),
                        last_acceptance='Not captured in read-only mode',owner='READ ONLY')))
                stop.wait(max(0.,1/60-(time.perf_counter()-tick_started)) if session else .1)
    except BaseException as exc:error=repr(exc);updates.put(('error',error))
    finally:
        try:
            if session:session.close()
            elif client:client.close()
        except BaseException as cleanup:error=f'{error or ""} Cleanup: {cleanup!r}'
        (output/'session.json').write_text(json.dumps(dict(status='FAIL' if error else 'PASS',error=error,
            frames=frames,seconds=time.perf_counter()-started,smoke=smoke,game_started=False,game_terminated=False)),encoding='utf-8')
        updates.put(('closed',error))


class CommandPanel:
    def __init__(self, root, output, smoke=False):
        import tkinter as tk
        from tkinter import ttk
        self.root=root;self.requests=queue.Queue(maxsize=1);self.updates=queue.Queue();self.stop=threading.Event()
        self.output=output;self.smoke=smoke;self.visual_checked=False
        self.pending=False;self.closing=False;self.last_keys=None;self.run_start=0;self.last_frame=0
        root.title('SokuRL Command Console - Process Attach')
        root.geometry('1120x840');root.minsize(1000,800)
        root.columnconfigure(0,weight=1,uniform='split');root.columnconfigure(1,weight=7,uniform='split');root.rowconfigure(0,weight=1)
        style=ttk.Style(root);style.theme_use('clam')
        style.configure('TButton',padding=(8,3));style.configure('Native.TLabel',font=('Segoe UI',24,'bold'))
        left=ttk.Frame(root,padding=5);left.grid(row=0,column=0,sticky='nsew')
        self.left=left
        left.rowconfigure(1,weight=1);left.columnconfigure(0,weight=1)
        ttk.Label(left,text='Consumed inputs').grid(row=0,column=0,pady=(5,8),sticky='w')
        self.history=tk.Listbox(left,width=1,font=('Consolas',10),borderwidth=0,background='#eef1f4',activestyle='none')
        self.history.grid(row=1,column=0,sticky='nsew')
        scroll=ttk.Scrollbar(left,command=self.history.yview);scroll.grid(row=1,column=1,sticky='ns');self.history.configure(yscrollcommand=scroll.set)
        right=ttk.Frame(root,padding=18);right.grid(row=0,column=1,sticky='nsew');right.columnconfigure(0,weight=1)
        toolbar=ttk.Frame(right);toolbar.grid(row=0,column=0,sticky='ew',pady=(0,12));toolbar.columnconfigure(0,weight=1)
        self.process=tk.StringVar();self.picker=ttk.Combobox(toolbar,textvariable=self.process,state='readonly',width=35)
        self.picker.grid(row=0,column=0,sticky='ew')
        ttk.Button(toolbar,text='Refresh',command=self.refresh).grid(row=0,column=1,padx=4)
        ttk.Button(toolbar,text='Attach read-only',command=self.attach).grid(row=0,column=2,padx=4)
        self.take=ttk.Button(toolbar,text='Take frame control',command=self.take_control,state='disabled');self.take.grid(row=0,column=3,padx=4)
        ttk.Button(toolbar,text='Detach',command=lambda:self.request(dict(kind='detach'))).grid(row=0,column=4)
        self.status=tk.StringVar(value='Disconnected');ttk.Label(right,textvariable=self.status,wraplength=830).grid(row=1,column=0,sticky='w',pady=(0,14))
        tabs=ttk.Notebook(right);tabs.grid(row=2,column=0,sticky='ew');self.buttons=[]
        for title,commands in command_groups().items():
            page=ttk.Frame(tabs,padding=10);tabs.add(page,text=title)
            for col in range(7):page.columnconfigure(col,weight=1,uniform=title)
            for pos,index in enumerate(commands):
                button=ttk.Button(page,text=CATALOG[index]['name'],command=lambda i=index:self.send(i),state='disabled')
                button.grid(row=pos//7,column=pos%7,sticky='ew',padx=3,pady=3);self.buttons.append(button)
        self.release=ttk.Button(right,text='Release held input',command=lambda:self.send(RELEASE),state='disabled')
        self.release.grid(row=3,column=0,sticky='e',pady=12)
        ttk.Separator(right).grid(row=4,column=0,sticky='ew',pady=14)
        self.native=tk.StringVar(value='Native action: --');ttk.Label(right,textvariable=self.native,style='Native.TLabel').grid(row=5,column=0,sticky='w')
        self.detail=tk.StringVar(value='');ttk.Label(right,textvariable=self.detail,font=('Consolas',12)).grid(row=6,column=0,sticky='w',pady=10)
        self.owner=tk.StringVar(value='Executor: disconnected');ttk.Label(right,textvariable=self.owner,font=('Segoe UI',13)).grid(row=7,column=0,sticky='w',pady=6)
        self.feedback=tk.StringVar(value='Native acceptance: none observed');ttk.Label(right,textvariable=self.feedback,wraplength=820).grid(row=8,column=0,sticky='w',pady=8)
        ttk.Label(right,text=str(output),foreground='#58616c',wraplength=820).grid(row=9,column=0,sticky='w',pady=18)
        self.thread=threading.Thread(target=worker,args=(self.requests,self.updates,self.stop,output),kwargs=dict(smoke=smoke),name='practice-command-owner')
        self.refresh();self.thread.start();root.protocol('WM_DELETE_WINDOW',self.close);root.after(16,self.poll)
        if smoke:root.after(1000,self.smoke_close)

    def refresh(self):
        previous=self.process.get();self.processes={f'{pid} | {path}':pid for pid,path in process_choices()}
        self.picker.configure(values=list(self.processes))
        self.process.set(previous if previous in self.processes else next(iter(self.processes),''))

    def request(self,message):
        if self.pending or self.closing:return
        self.pending=True;self.requests.put_nowait(message)

    def attach(self):
        pid=self.processes.get(self.process.get())
        if pid is not None:self.request(dict(kind='attach',pid=pid))

    def take_control(self):
        from tkinter import messagebox
        if messagebox.askyesno('Take frame control','Pause this game and exclusively consume its input/event stream?\nDo not use on a training worker. Detach restores the previous Run/Pause state.'):
            self.request(dict(kind='control'))

    def smoke_close(self):
        self.root.update_idletasks()
        proof=dict(width=self.root.winfo_width(),height=self.root.winfo_height(),
            left_width=self.left.winfo_width(),left_fraction=self.left.winfo_width()/self.root.winfo_width())
        try:
            save_screenshot((self.root.winfo_rootx(),self.root.winfo_rooty(),self.root.winfo_width(),self.root.winfo_height()),self.output/'panel.png')
            proof['screenshot']='panel.png'
        except Exception as error:proof['screenshot_error']=repr(error)
        (self.output/'visual.json').write_text(json.dumps(proof),encoding='utf-8');self.close()

    def send(self,command):
        if self.pending or self.closing:return
        self.pending=True
        for button in self.buttons:button.configure(state='disabled')
        self.release.configure(state='disabled')
        self.requests.put_nowait(dict(kind='command',command=command))

    def close(self):
        self.closing=True;self.stop.set();self.status.set('Disconnecting; the game will not be terminated...')
        for button in self.buttons:button.configure(state='disabled')
        self.release.configure(state='disabled')

    def poll(self):
        while True:
            try:kind,row=self.updates.get_nowait()
            except queue.Empty:break
            if kind in ('status','rejected','error'):self.status.set(row)
            if kind in ('status','rejected','connected'):self.pending=False
            if kind=='connected':
                self.last_keys=None;self.history.delete(0,'end')
                self.take.configure(state='normal' if row else 'disabled')
                for button in self.buttons:button.configure(state='disabled')
                self.release.configure(state='disabled')
            if kind=='error':self.close();self.status.set(row)
            if kind=='frame':
                # A queued click stays pending until the worker has consumed it.
                self.pending=not self.requests.empty()
                if row['consumed'] is not None:
                    text=key_text(row['consumed'])
                    if text!=self.last_keys:
                        self.run_start=row['frame'];self.history.insert('end','');self.last_keys=text
                    if self.history.size()>2000:self.history.delete(0)
                    self.history.delete('end');self.history.insert('end',f"{self.run_start:05d} {text:5s} {row['frame']-self.run_start+1}F")
                    self.history.see('end')
                self.native.set(f"Native action: {row['action']}")
                self.detail.set(f"F{row['frame']} | sequence {row['sequence']} | pose {row['pose']} | animation {row['animation_frame']} | hitstop {row['hitstop']}")
                self.owner.set(f"Requested: {row['requested']}   |   Executor: {row['owner']}"+(' [BUSY]' if row['busy'] else ' [IDLE]'))
                self.feedback.set('Native acceptance: '+row['last_acceptance'])
                if not self.closing and not self.pending:
                    for button in self.buttons:button.configure(state='normal' if row['controlled'] and not row['busy'] else 'disabled')
                    self.release.configure(state='normal' if row['can_release'] else 'disabled')
                    self.take.configure(state='disabled' if row['controlled'] else 'normal')
            if kind=='closed':self.closing=True
        if self.closing and not self.thread.is_alive():self.root.destroy();return
        self.root.after(16,self.poll)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path);parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    output=(args.output or ROOT/'rl/runs'/('command-panel-'+datetime.now().strftime('%Y%m%d-%H%M%S'))).resolve()
    if not output.is_relative_to(ROOT/'rl/runs'):raise ValueError('project-local rl/runs output required')
    output.mkdir(parents=True,exist_ok=False)
    # Make screen capture coordinates and Tk window pixels agree on Windows.
    ctypes.WinDLL('user32').SetProcessDPIAware()
    import tkinter as tk
    root=tk.Tk();root.tk.call('tk','scaling',96/72)
    panel=CommandPanel(root,output,args.smoke);root.mainloop();panel.thread.join()
    result=json.loads((output/'session.json').read_text())
    if result['status']!='PASS':raise RuntimeError(result['error'])


if __name__=='__main__':main()
