import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import train_target_card_bo3 as trainer


def write(path, data):
    path.write_text(json.dumps(data), encoding='utf-8')
    return trainer.sha256(path)


def game(index, lane, ordinal, seed):
    role = 'MarisaGodToPassive'
    world, opponent = trainer.bo3_seeds(seed, lane, ordinal, paired=True)
    ctx = dict(match_ordinal=ordinal, role=role, phase=0, lane_id=lane, player=lane%2,
               world_seed=world, opponent_seed=opponent)
    return dict(index=index, lane_id=lane, phase=0, role=role, learner_seat=lane%2, context=ctx)


@pytest.fixture
def source(tmp_path):
    run = tmp_path/'on'
    run.mkdir()
    model, rng, initial_model = [run/n for n in ('student.zip','rng.pt','initial.zip')]
    for file in (model,rng,initial_model):
        file.write_bytes(file.name.encode())
    original = run/'initial.json'
    original_sha = write(original, dict(model=str(initial_model), model_sha256=trainer.sha256(initial_model)))
    lane_counts = [48,52,46,54,49,51]
    games = []
    for ordinal in range(max(lane_counts)):
        for lane, total in enumerate(lane_counts):
            if ordinal < total:
                games.append(game(len(games)+1, lane, ordinal, 71))
    initial = run/'checkpoint.json'
    cs = write(initial, dict(games=games, model=str(model), model_sha256=trainer.sha256(model),
                             rng=str(rng),rng_sha256=trainer.sha256(rng),transitions=10100,updates=132))
    inputs = dict(frozen=False,passive_no_chip_visible_hp=True, phase_plan=[['MarisaGodToPassive',600]],
                  paired_seeds=True, lane_count=6,initial_checkpoint=cs,seed=71)
    before = dict(inputs, initial_checkpoint=original_sha, passive_corner_reference=dict(coefficient=.1))
    source = run/'report.json'
    write(source, dict(status='STOPPED',bridge_verified=True,native_closed=True,external_stop_at=300,
                       safety_frames=trainer.OBSERVATION_HORIZON,world_seed_overrides=[],quota=600,
                       inputs=before,initial_checkpoint=dict(path=str(original),sha256=original_sha),
                       cycles=[{'passive_corner_reference_kl':{'actor_loss_rows':32}}],games=games,
                       checkpoint=dict(path=str(initial),sha256=cs,completed=300)))
    args = SimpleNamespace(output=tmp_path/'off',stop_at=None,safety_frames=None,world_seed_override=None)
    return source, initial, inputs, args


def test_prefix_uses_actual_unequal_ordinals_and_existing_checkpoint_for_zero_new_resume(source):
    path, initial, inputs, args = source
    prefix, games = trainer.read_fixture_prefix(path, initial, inputs, args)
    assert prefix['boundary'] == 300 and prefix['lane_counts'] == [48,52,46,54,49,51]
    assert prefix['source_report']['sha256'] == trainer.sha256(path)
    assert prefix['source_checkpoint']['sha256'] == inputs['initial_checkpoint']
    assert prefix['previous_inputs']['passive_corner_reference'] == {'coefficient':.1}
    trainer.validate_continuation_games(prefix['source_checkpoint'], games, games, games, 71, 600)
    continued = games.copy()
    for lane, count in enumerate(prefix['lane_counts']):
        for ordinal in range(count, 100):
            continued.append(game(len(continued)+1,lane,ordinal,71))
    assert trainer.paired_mixed_progress(continued, 71, 600) == [100]*6
    trainer.validate_continuation_games(dict(completed=600), continued, continued, games, 71, 600)
    tampered = copy.deepcopy(continued)
    tampered[0]['score'] = [2,0]
    with pytest.raises(ValueError, match='verified prefix'):
        trainer.validate_continuation_games(dict(completed=600), tampered, tampered, games, 71, 600)
    replay = games + [game(301, 0, 0, 71)]
    with pytest.raises(ValueError, match='paired mixed course'):
        trainer.validate_continuation_games(dict(completed=301), replay, replay, games, 71, 600)


def test_budget_comes_from_matching_phase_not_a_fixed_match_count(source):
    path, initial, inputs, args = source
    before = trainer.read(path)
    before['quota'] = 720
    before['inputs']['phase_plan'] = inputs['phase_plan'] = [['MarisaGodToPassive',720]]
    write(path,before)
    prefix, games = trainer.read_fixture_prefix(path,initial,inputs,args)
    assert prefix['boundary'] == len(games) == 300


@pytest.mark.parametrize('mutation', ['seed','frozen','teacher','source_incomplete','game','original','rng','wrong_pointer'])
def test_prefix_rejects_changed_source_and_course(source, mutation):
    path, initial, inputs, args = source
    original = trainer.read(path)
    if mutation == 'seed':
        inputs['seed'] += 1
    elif mutation == 'frozen':
        inputs['frozen'] = True
    elif mutation == 'teacher':
        inputs['passive_corner_reference'] = original['inputs']['passive_corner_reference']
    elif mutation == 'source_incomplete':
        original['status'] = 'RUNNING'
    elif mutation == 'game':
        original['games'][2]['extra'] = True
    elif mutation == 'original':
        Path(original['initial_checkpoint']['path']).write_bytes(b'changed')
    elif mutation == 'rng':
        Path(trainer.read(initial)['rng']).write_bytes(b'changed')
    else:
        initial = initial.parent/'other.json'
    write(path, original)
    with pytest.raises(ValueError):
        trainer.read_fixture_prefix(path, initial, inputs, args)


def test_normal_create_then_resume_after_unpersisted_updates_and_zero_new_matches(source, tmp_path, monkeypatch):
    """Exercise the real CLI ledger/recovery code; interrupt before starting any games."""
    import runtime_storage
    path, initial, _, _ = source
    monkeypatch.setattr(runtime_storage, 'STORAGE_ROOT', tmp_path)
    monkeypatch.setattr(trainer.psutil, 'process_iter', lambda _: [])
    monkeypatch.setattr(trainer.os, 'environ', dict(trainer.os.environ))
    named = tmp_path/'named'
    named.mkdir()
    bridge = named/'bridge'
    for p in [named/'base.zip',named/'card-head.pt',bridge]:
        p.write_bytes(p.name.encode())
    write(named/'manifest.json', dict(base_sha256=trainer.sha256(named/'base.zip'),
                                     head_sha256=trainer.sha256(named/'card-head.pt')))
    (tmp_path/'runs').mkdir()
    reports = []
    def interrupt(model, args, report, *unused):
        assert model == Path(trainer.read(initial)['model'])
        reports.append(copy.deepcopy(report))
        if len(reports) == 2:
            report['cycles'].append(dict(transitions=10200,updates=136))
        raise RuntimeError('test interrupt')
    monkeypatch.setattr(trainer,'run_stages',interrupt)
    def run(folder, extra):
        flags = [str(named),str(bridge),str(tmp_path/'runs'/folder),'--bridge-sha',trainer.sha256(bridge),
                 '--initial-checkpoint',str(initial),'--lane-count','6','--seed','71','--matches','600',
                 '--single-role','MarisaGodToPassive','--round-limit','7200','--passive-profile','responsive_keepaway',
                 '--passive-no-chip-visible-hp',*extra]
        with pytest.raises(RuntimeError, match='test interrupt'):
            trainer.run(trainer.build_parser().parse_args(flags))

    run('fresh', [])
    assert reports[0]['games'] == [] and 'fixture_prefix' not in reports[0]
    before = trainer.read(path)
    before['inputs'] = dict(reports[0]['inputs'], initial_checkpoint=before['initial_checkpoint']['sha256'],
                            passive_corner_reference=dict(coefficient=.1))
    write(path, before)
    flags = ['--fixture-prefix-report',str(path)]
    run('continuation',flags)
    failed = trainer.read(tmp_path/'runs'/'continuation'/'report.json')
    assert failed['status'] == 'FAILED' and failed['checkpoint'] == before['checkpoint']
    assert len(failed['cycles']) == 1
    run('continuation',[*flags,'--resume'])
    for report in reports[1:]:
        assert report['games'] == before['games'] and not report['cycles'] and not report['reset_receipts']
        assert report['fixture_prefix'] == report['inputs']['fixture_prefix']
        assert report['checkpoint']['sha256'] == trainer.sha256(initial)
