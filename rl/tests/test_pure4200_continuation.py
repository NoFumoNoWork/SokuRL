import importlib.util
from pathlib import Path
import pytest

spec=importlib.util.spec_from_file_location('continue_pure4200',Path(__file__).parents[1]/'tools/continue_pure4200.py')
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def parent(status='PASS_TRAINING',actual=1000,budget=1000):
    return dict(status=status,actual_games=actual,budget=budget,training_games=[{}]*1000)


def test_total_budget_includes_original_stage():
    assert module.remaining_budget(parent(),10000)==9000


@pytest.mark.parametrize('value,target',[(parent('TRAINING'),10000),(parent(actual=999),10000),
    (parent(budget=1001),10000),(parent(),10001),(parent(),1000)])
def test_never_resume_unverified_or_over_budget(value,target):
    with pytest.raises(ValueError):module.remaining_budget(value,target)


def test_expansion_requires_measured_single_lane_wall_not_throughput():
    gate=dict(status='PASS_WALLTIME_GATE',lanes=4,complete_games=4,
              mean_lane_wall_seconds=126.,dll_restored=True,exact_native_parity=128)
    module.verify_performance_gate(gate)
    with pytest.raises(ValueError):module.verify_performance_gate(dict(gate,mean_lane_wall_seconds=126.01))
    with pytest.raises(ValueError):module.verify_performance_gate(dict(gate,lanes=1))
    with pytest.raises(ValueError):module.verify_performance_gate(dict(gate,exact_native_parity=127))


def test_explicit_user_acceptance_of_136_seconds():
    gate=dict(status='FAIL_WALLTIME_GATE',lanes=4,complete_games=4,
              mean_lane_wall_seconds=136.35675,dll_restored=True,exact_native_parity=128)
    with pytest.raises(ValueError):module.verify_performance_gate(gate)
    module.verify_performance_gate(gate,accepted_limit=136.4)


def test_verified_handoff_preserves_actual_count_without_faking_stage_pass():
    source=parent('VERIFIED_CHECKPOINT_HANDOFF')
    source.update(joint_checkpoint_verified=True,source_process_stopped=True,
                  dll_restored=True,discard_partial_rollout=True,budget=1200)
    assert module.remaining_budget(source,5000)==4000
    with pytest.raises(ValueError):module.remaining_budget(dict(source,joint_checkpoint_verified=False),5000)
