"""MATCH entry; configuration and game ownership remain in Platform."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'platform/src'))
from sokurl_platform.match_config import load_match_config


def main():
    parser=argparse.ArgumentParser(description='Start human play using MATCH/config.toml')
    parser.add_argument('--config',type=Path,default=Path(__file__).with_name('config.toml'))
    parser.add_argument('--check',action='store_true',help='Validate configuration without opening a game')
    parser.add_argument('--max-frames',type=int,default=0)
    parser.add_argument('--smoke-inputs',action='store_true')
    parser.add_argument('--smoke-round-frames',type=int,default=0)
    parser.add_argument('--headless',action='store_true')
    parser.add_argument('--direct-battle',action='store_true',help='Legacy bounded transport tests only')
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    try:settings=load_match_config(args.config)
    except (ValueError,OSError) as error:parser.error(str(error))
    command=[sys.executable,'-B','-X','utf8',str(ROOT/'platform/tools/human_vs_policy.py'),*settings.arguments()]
    if args.max_frames:command+=['--max-frames',str(args.max_frames)]
    if args.smoke_round_frames:command+=['--smoke-round-frames',str(args.smoke_round_frames)]
    if args.smoke_inputs:command.append('--smoke-inputs')
    if args.headless:command.append('--headless')
    if args.direct_battle:command.append('--direct-battle')
    if args.output:command+=['--output',str(args.output)]
    print('Checkpoint: '+str(settings.checkpoint),flush=True)
    print('Model seat: '+('P1' if settings.ai_seat==0 else 'P2')+' (Marisa); human: '+('P2' if settings.ai_seat==0 else 'P1'),flush=True)
    if args.check:
        print(json.dumps(dict(valid=True,command=command),ensure_ascii=False))
        return 0
    return subprocess.call(command,cwd=ROOT)


if __name__=='__main__':raise SystemExit(main())
