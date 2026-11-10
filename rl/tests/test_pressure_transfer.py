import importlib.util
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).parents[1]/'tools'))
spec=importlib.util.spec_from_file_location('pressure_transfer',Path(__file__).parents[1]/'tools/summarize_pressure_transfer.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


def contact(result, pre=143, before=1000, after=800):
    return dict(kind=result+'_RESOLUTION',hit_or_block=result,attacker_seat=0,
        defender_action_before=pre,hp_before=1000,hp_after=900,
        spirit_before=before,spirit_after=after,frame=100,segment=0,
        source_action=300,attack_instance=8)


def test_only_native_hit_prestate_is_crush_conversion():
    r=module.pressure_contacts([contact('HIT'),contact('BLOCK'),contact('ARMOR'),contact('HIT',58)],0)
    assert r['counts']['own:HIT_FROM_GUARD_CRUSH']==1
    assert len(r['native_crush_followups'])==1
    assert r['counts']['own:HIT:hp_loss']==200


def test_contact_refill_is_not_clipped_or_given_to_wrong_side():
    r=module.pressure_contacts([contact('BLOCK',143,18,800)],1)
    assert r['counts']['incoming:BLOCK:signed_contact_spirit_loss']==-782
    assert not r['native_crush_followups']
