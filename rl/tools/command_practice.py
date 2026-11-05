import argparse
import ctypes
import json
import os
from pathlib import Path
import subprocess
import time
import psutil
import runpy

ROOT=Path(__file__).resolve().parents[2]
parser=argparse.ArgumentParser()
parser.add_argument('--output',type=Path,required=True)
args=parser.parse_args()
OUT=args.output.resolve()
if not OUT.is_relative_to(ROOT/'rl/runs'):raise ValueError('project-local output required')
runpy.run_path(str(ROOT/'rl/run.py'))['configure']()
from sokurl_platform import sokurl
from sokurl_platform.bridge_shared import BridgeClient
from soku_rl.play.command_panel import CommandPanel

process=None
try:
    sokurl._validate_game()
    process=psutil.Process(subprocess.Popen([str(sokurl.GAME_EXE)],cwd=sokurl.GAME_DIR).pid)
    (OUT/'game.json').write_text(json.dumps(dict(game_pid=process.pid,panel_pid=os.getpid())),encoding='utf-8')
    sokurl.practice(40,process.pid)
    client=BridgeClient(process.pid)
    initial=client.snapshot()
    assert initial.in_gameplay and (initial.latest.p1.characterId,initial.latest.p2.characterId)==(1,0)
    assert initial.run_state_name=='RUNNING'
    client.close()
    ctypes.WinDLL('user32').SetProcessDPIAware()
    import tkinter as tk
    root=tk.Tk();root.tk.call('tk','scaling',96/72)
    session=OUT/'panel';session.mkdir()
    panel=CommandPanel(root,session)
    attached=False;controlled=False;notified=False
    def connect():
        global attached,controlled,notified
        if not process.is_running():panel.close();return
        text=panel.status.get()
        if not attached:
            panel.request(dict(kind='attach',pid=process.pid));attached=True
        elif not controlled and 'READ ONLY' in text and not panel.pending:
            panel.request(dict(kind='control'));controlled=True
        elif controlled and 'REALTIME P1 INPUT' in text and not notified:
            notified=True
            (OUT/'ready.json').write_text(json.dumps(dict(status='READY_FOR_USER',game_pid=process.pid,
                panel_pid=os.getpid(),p1='Marisa',p2='Reimu',mode='Practice',realtime=True,
                game_kept_running=True,session=str(session))),encoding='utf-8')
        if not panel.closing:root.after(100,connect)
    root.after(100,connect)
    root.mainloop();panel.thread.join()
finally:
    # A user-owned interactive test is never terminated on panel close or error.
    if process:
        while process.is_running():
            try:
                if process.status()==psutil.STATUS_ZOMBIE:break
            except psutil.NoSuchProcess:break
            time.sleep(.5)
