import numpy as np
from diagnose_bc_ppo import context_groups, animation_group, COMBAT_AT, STATE_NAMES, input_kind
from soku_rl.policy.action63 import INDEX


def test_contexts_keep_native_combo_and_execution_axes_separate():
    obs=np.zeros(1481,np.float32)
    fact=dict(damage_combo_roles=['FOLLOWUP'],execution=dict(kind='HEAD'))
    label=dict(group='attack',attack_context=fact)
    assert context_groups(obs,label)==['combo_native_followup']
    fact['damage_combo_roles']=[]
    assert context_groups(obs,label)==['attack_execution_head_without_damage_combo_membership']
    fact['damage_combo_roles']=['STARTER']
    assert context_groups(obs,label)==['attack_native_combo_starter']
    obs[COMBAT_AT+STATE_NAMES.index('own_guard_action')]=1
    assert 'pressure_observed_reaction_guard_or_tech' in context_groups(obs,label)


def test_animation_and_command_categories_do_not_invent_legality_or_blocking():
    assert animation_group(0)=='idle_crouch_stand_not_proven_free'
    assert animation_group(97)=='damage_reaction'
    assert animation_group(150)=='guard_animation'
    assert animation_group(214)=='mobility_animation'
    assert animation_group(500)=='attack_animation'
    assert input_kind(INDEX['4move'])=='backward_guard_input_not_confirmed_block'
    assert input_kind(INDEX['623B'])=='attack'
