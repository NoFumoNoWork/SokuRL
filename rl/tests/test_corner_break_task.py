import pytest

from soku_rl.rl.corner_break_task import CornerBreakTask


def observe(task, frame, *, hp=10000, own=10000, spirit=1000, cap=1000,
            action=0, events=(), ready=True):
    return task.observe(frame=frame, ready=ready, learner_hp=own, opponent_hp=hp,
                        spirit=spirit, maximum=cap, opponent_action=action, events=events)


def block(before, after, seat=0, attack=1, hp_after=10000, action=154):
    return dict(kind='BLOCK_LOW_RESOLUTION', hit_or_block='BLOCK', attacker_seat=seat,
                defender_seat=1-seat, attack_instance=attack, spirit_before=before,
                spirit_after=after, hp_after=hp_after, defender_action_after=action)


def hit(before, after, ordinal, *, action, seat=0):
    return dict(kind='HIT_RESOLUTION', hit_or_block='HIT', attacker_seat=seat,
                defender_seat=1-seat, hp_before=before, hp_after=after,
                defender_action_before=action, combo_count_at_damage=ordinal-1,
                combo_count_after=ordinal, rate_read_count=1)


def test_positioning_time_threshold_and_revoke_on_51():
    task = CornerBreakTask(1)
    assert observe(task, 0, ready=False, hp=1, spirit=800, cap=800) == 0
    observe(task, 61)
    assert observe(task, 62, hp=9400, spirit=800, events=[block(1000,800,1)]) == 0
    assert observe(task, 63, hp=9380, spirit=799, events=[block(800,799,1)]) == pytest.approx(.0025)
    assert observe(task, 64, hp=9000, spirit=849) == 0
    assert observe(task, 65, hp=8900, spirit=850) == pytest.approx(-.0025)
    assert task.summary()['damage_hp'] == 0
    assert task.summary()['qualifying_attacks'] == task.summary()['revoked_awards'] == 1
    assert observe(task, 66, hp=0, spirit=850) == 0
    assert task.reason == 'opponent_ko' and task.crush_frame is None


def test_timeout_uses_playable_frames_no_battle_score_and_no_final_refund():
    task = CornerBreakTask(0)
    observe(task, 62)
    assert observe(task, 63, hp=9000, spirit=700, events=[block(1000,700)]) == pytest.approx(.0025)
    for f in range(64, 662):
        assert observe(task, f, hp=9000, spirit=700) == 0
        assert not task.done
    assert observe(task, 662, hp=9000, spirit=700) == 0
    summary = task.summary()
    assert task.done and task.reason=='break_timeout'
    assert summary['start_frame']==62 and summary['break_elapsed_frames']==600
    assert summary['total_reward']==pytest.approx(.0025)
    with pytest.raises(RuntimeError):
        observe(task, 663, hp=0)


def test_crush_on_last_frame_same_frame_damage_and_two_distinct_hit_chains():
    task = CornerBreakTask(1)
    observe(task, 61)
    for frame in range(62,661):
        observe(task,frame)
    # 1800 of initial damage and the final guard chip have already been settled.
    breaking=block(200,800,1,hp_after=8000)
    first_hit=hit(8000,7650,1,action=143,seat=1)
    assert observe(task,661,hp=7650,spirit=800,cap=800,action=71,
                   events=[breaking,first_hit])==pytest.approx(.05+.035)
    assert task.crush_frame==661 and not task.done
    assert observe(task,662,hp=7550,spirit=800,cap=800,action=71,
                   events=[hit(7650,7550,2,action=71,seat=1)])==pytest.approx(.01)
    assert observe(task,663,hp=7250,spirit=800,cap=800,action=71,
                   events=[hit(7550,7250,1,action=0,seat=1)])==pytest.approx(.03)
    # Later blocks, crushes, and heals cannot restart the clock or earn A rewards.
    assert observe(task,664,hp=7300,spirit=600,cap=600,action=143,
                   events=[block(400,600,1,hp_after=7300)]) == 0
    for frame in range(665,1262):
        assert observe(task,frame,hp=7300,spirit=600,cap=600)==0
    summary=task.summary()
    assert task.reason=='damage_timeout'
    assert summary['break_elapsed_frames']==summary['damage_elapsed_frames']==600
    assert summary['additional_crushes']==1
    assert summary['first_combo_hp']==450 and summary['first_combo_hits']==2
    assert summary['damage_hp']==750 and summary['total_reward']==pytest.approx(.125)


def test_crush_requires_cap_drop_and_confirmed_defended_contact():
    task = CornerBreakTask(0)
    observe(task,0)
    observe(task,1,action=143,events=[block(566,566)])
    # An isolated cap change without a matching block is not the task trigger.
    observe(task,2,spirit=800,cap=800,action=143)
    assert task.crush_frame is None
    observe(task,3,spirit=600,cap=600,action=145,events=[block(75,600)])
    assert task.crush_frame==3
    observe(task,4,hp=10000,spirit=600,cap=600,action=0)
    observe(task,5,hp=0,spirit=600,cap=600,action=71,
            events=[hit(10000,0,1,action=0)])
    summary=task.summary()
    assert summary['first_combo_hp']==0 and summary['damage_hp']==10000
    assert summary['reason']=='opponent_ko'


def test_out_of_sequence_frame_and_invalid_initial_state_fail():
    task = CornerBreakTask(0)
    with pytest.raises(ValueError,match='full HP'):
        observe(task,61,spirit=800,cap=800)
    observe(task,61)
    with pytest.raises(ValueError,match='discontinuity'):
        observe(task,63)
