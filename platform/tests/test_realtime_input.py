import ctypes
import pytest
from sokurl_platform.command_input import Keys,WaitFor
from sokurl_platform.realtime_input import Mapping,encode_program


def test_versioned_layout_preserves_legacy_abi():
    from sokurl_platform.bridge_shared import ControlBlock
    assert ctypes.sizeof(Mapping)==9296
    assert Mapping.program.offset==72 and Mapping.heartbeat.offset==28
    assert ctypes.sizeof(ControlBlock)==12804


def test_facing_and_release_stages_are_exact():
    p=encode_program([Keys(6,'B',2,1),Keys(5,'',1,1)],7,-1)
    assert p.id==7 and p.count==2
    assert list(p.stages[0].keys)==[-1,0,0,1,0,0,0,0]
    assert p.stages[0].frames==2 and list(p.stages[1].keys)==[0]*8


@pytest.mark.parametrize('program',[[WaitFor('accepted')],[],[Keys(2,'B',0,1)],
    [Keys(2,'Q',1,1)],[Keys(2,'B',10001,1)],[Keys(5,'',1,1)]*257])
def test_invalid_or_feedback_dependent_programs_fail_closed(program):
    with pytest.raises(ValueError):encode_program(program,1,1)
