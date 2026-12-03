"""Windows runtime and output isolation for parallel frozen BO3 workers."""
from dataclasses import replace
import json
import os
from pathlib import Path
from types import SimpleNamespace

import psutil
import pytest

import frozen_eval_cohort as cohort
import train_target_card_bo3 as trainer


def make_request(tmp_path):
    runs = tmp_path / 'runs'
    runs.mkdir()
    jobs = [dict(output=str(runs / f'eval-{i}'), game=str(runs / 'eval-slots' / f'slot-{i}' / 'game'))
            for i in (0, 1)]
    manifest = tmp_path / 'manifest.json'
    manifest.write_text(json.dumps(dict(schema='frozen_evaluation_cohort_v1', jobs=jobs)))
    args = trainer.build_parser().parse_args([
        'model', 'bridge', jobs[0]['output'], '--bridge-sha', 'abcd', '--seed', '42',
        '--initial-checkpoint', 'checkpoint.json', '--single-role', 'MarisaGod', '--matches', '6',
        '--lane-count', '6', '--round-limit', '7200', '--frozen', '--passive-profile', 'responsive_keepaway',
        '--frozen-cohort-scope', jobs[0]['game'], '--frozen-cohort-manifest', str(manifest)])
    return args, jobs


def test_cohort_accepts_only_explicit_fixture_and_is_off_by_default(tmp_path):
    args, jobs = make_request(tmp_path)
    spec = cohort.FrozenEvaluationCohort.from_options(args, tmp_path)
    assert str(spec.game) == jobs[0]['game']
    for key, value in (('frozen', False), ('single_role', 'MarisaGodToPassive'), ('matches', 12),
                       ('opponent_start_hp', 1000), ('output', args.output.parent / 'foreign'),
                       ('frozen_cohort_manifest', None)):
        with pytest.raises(ValueError):
            cohort.FrozenEvaluationCohort.from_options(SimpleNamespace(**(vars(args) | {key:value})), tmp_path)
    args.frozen_cohort_scope = args.frozen_cohort_manifest = None
    assert cohort.FrozenEvaluationCohort.from_options(args, tmp_path) is None


@pytest.mark.parametrize('dynamic', [False, True])
def test_cohort_peer_requires_live_parent_receipts_and_closes_its_own_game(tmp_path, monkeypatch, dynamic):
    args, jobs = make_request(tmp_path)
    if dynamic:
        args.frozen_cohort_manifest.write_text(json.dumps(dict(schema='frozen_evaluation_pool_v2',
            outputs=[j['output'] for j in jobs], games=[j['game'] for j in jobs])))
        # Both real leases cross the original v1 pairing.
        args.frozen_cohort_scope = Path(jobs[1]['game'])
    spec = cohort.FrozenEvaluationCohort.from_options(args, tmp_path)
    game = Path(jobs[0 if dynamic else 1]['game'])
    game.mkdir(parents=True)
    parent = psutil.Process(os.getpid())
    owner = dict(pid=parent.pid, created=parent.create_time())
    marker = dict(schema='private_game_archives_v1', game=str(game), bridge_sha256='abcd',
                  owner=owner, owner_completed=False)
    (game / 'private-runtime-owner.json').write_text(json.dumps(marker))
    lease = dict(manifest_sha256=spec.digest, game=str(game), output=jobs[1]['output'], owner=owner)
    cohort._lease_path(game).write_text(json.dumps(lease))
    p = SimpleNamespace(pid=123, info=dict(exe=str(game / 'th123.exe'), ppid=parent.pid), is_running=lambda:True)
    p.exe = lambda:p.info['exe']
    p.ppid = lambda:p.info['ppid']
    monkeypatch.setattr(cohort, '_games', lambda:[p])
    with spec.claim():
        assert spec.native_closed()
        assert not spec.game.exists()  # The first stage creates its actual private runtime.
        with pytest.raises(RuntimeError, match='already leased'):
            with spec.claim():
                pass
        other_output = replace(spec, output=Path(jobs[1]['output']))
        with pytest.raises(RuntimeError, match='already leased'):
            with other_output.claim():
                pass
        with pytest.raises(RuntimeError, match='already leased'):
            with replace(spec, game=game).claim():
                pass
    for patch in (dict(manifest_sha256='other'), dict(output=jobs[0]['output']),
                  dict(owner=dict(pid=parent.pid, created=owner['created']-1))):
        cohort._lease_path(game).write_text(json.dumps(lease | patch))
        with pytest.raises(RuntimeError, match='matching cohort owner'):
            with spec.claim():
                pass
    cohort._lease_path(game).write_text(json.dumps(lease))
    p.info['ppid'] = -1
    with pytest.raises(RuntimeError, match='matching cohort owner'):
        with spec.claim():
            pass
    for path in (spec.game/'th123.exe', tmp_path/'foreign'/'th123.exe'):
        p.info['exe'] = str(path)
        with pytest.raises(RuntimeError, match='occupied or outside'):
            with spec.claim():
                pass
    p.info['exe'] = str(spec.game / 'th123.exe')
    assert not spec.native_closed()
    p.info['exe'] = None
    assert not spec.native_closed()


def test_pool_requires_both_members_and_unique_independent_legal_paths(tmp_path):
    args, jobs = make_request(tmp_path)
    args.frozen_cohort_scope = Path(jobs[1]['game'])
    with pytest.raises(ValueError, match='not paired'):
        cohort.FrozenEvaluationCohort.from_options(args, tmp_path)
    outputs = [j['output'] for j in jobs]
    games = [j['game'] for j in jobs]
    pool = dict(schema='frozen_evaluation_pool_v2', outputs=outputs, games=games)
    for invalid in (dict(outputs=outputs[:1]*2), dict(games=games[:1]*2), dict(games=[]),
                    dict(outputs=[outputs[1]]), dict(games=[games[0]]),
                    dict(games=['relative/game']), dict(outputs=[str(tmp_path/'other')]),
                    dict(games=[str(Path(outputs[0])/'game'),games[1]])):
        args.frozen_cohort_manifest.write_text(json.dumps(pool | invalid))
        with pytest.raises(ValueError):
            cohort.FrozenEvaluationCohort.from_options(args, tmp_path)
