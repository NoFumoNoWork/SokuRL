"""Check serialization, independent Lua histories, seat assignment and helper shutdown."""
def main():
    import runpy,sys,pickle
    from pathlib import Path
    from types import SimpleNamespace
    root=Path(__file__).resolve().parents[2]
    runpy.run_path(str(root/'rl/run.py'))['configure']()
    sys.path.insert(0,str(root/'rl/tests'))
    from test_god_to_passive import ScriptPackage,OriginalGodPolicy,PassiveOpponent,GodToPassivePolicy,sample
    from dual_opponent import OpponentPair,bind
    from dual_reader import Channel
    source=root/'third_party/th123_ai'
    package=ScriptPackage(source/'package/th123ai/script',source/'source/th123_ai/api.ai')
    policy=GodToPassivePolicy(OriginalGodPolicy(package,'01_marisa_main.ai'),PassiveOpponent('responsive_keepaway'))
    cfg=pickle.loads(pickle.dumps((policy.god.policy,policy.passive.policy)))
    for seat in [0,1]:
        pair=OpponentPair(9,seat,cfg)
        actor=policy.spawn_for_world(9,101)
        ref=policy.spawn_for_world(9,101)
        inbox=bind(actor,lambda f: answers,True)
        for frame in range(150):
            obs=sample(frame,distance=150,projectile=30<frame<55)
            native=[None,None]
            native[seat]=obs.native
            answers=pair.commands(native)
            args=(obs,1+int(frame>90),True,7000 if 40<frame<90 else 0)
            assert actor.act_frame(*args)==ref.act_frame(*args)
        assert actor.switch_audit()==ref.switch_audit() and inbox.frames==150
    ch=Channel(SimpleNamespace(opponents={'MarisaGodToPassive':policy}),0,None,False)
    try: ch.recv('ready')
    finally: ch.close()
    print('300 real Lua fixture frames, both seats, helper startup and exit OK')

if __name__=='__main__': main()
