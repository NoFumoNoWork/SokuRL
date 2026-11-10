import importlib.util
from pathlib import Path
import pytest
spec=importlib.util.spec_from_file_location('handoff_pure4200',Path(__file__).parents[1]/'tools/handoff_pure4200.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


def test_counts_completed_tail_without_claiming_it_was_updated():
    first=dict(number=1,lane=0,hp=[0,3000])
    report=dict(training_games=[dict(first,phase=0)])
    rows=[first,dict(number=2,lane=1,hp=[2000,0])]
    assert len(module.complete_ledger(report,rows))==2
    with pytest.raises(ValueError):module.complete_ledger(report,rows[1:])
    with pytest.raises(ValueError):module.complete_ledger(report,[dict(first,hp=[0,0])])
