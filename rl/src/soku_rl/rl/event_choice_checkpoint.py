"""Two-slot, hash-bound game-boundary recovery for offline Actor BC."""
import os
from pathlib import Path

from soku_rl.rl.settlement_labels import read_json, sha256, check_file
from soku_rl.rl.source_stream import atomic_json

SCHEMA = 'situation_choice_recovery_v1'
FIELDS = ('schema','contract','feature_report_sha256','labels_dataset_sha256',
          'initial_parameter_hash','training_games','validation_games','epochs',
          'sequence_length','learning_rate','bc_coefficient','device','seed','smoke')


def context(config):
    return {key:config[key] for key in FIELDS}


def save_recovery(model, bc, out, config, generation, state):
    import torch
    import psutil
    from soku_rl.rl.ppo import parameter_hash
    folder=Path(out).resolve()/'recovery'
    folder.mkdir(exist_ok=True)
    if folder.is_symlink() or generation<1:
        raise ValueError('Owned recovery folder and positive generation required')
    latest=folder/'latest.json'
    if latest.exists() and read_json(latest)['generation']!=generation-1:
        raise ValueError('Recovery generation is not consecutive')
    slot=generation%2
    model_path=folder/f'slot-{slot}.zip'
    state_path=folder/f'slot-{slot}.pt'
    if any(not p.resolve().is_relative_to(folder) for p in (model_path,state_path)):
        raise ValueError('Recovery target escapes owned folder')
    payload=dict(state,optimizer=bc.optimizer.state_dict(),updates=bc.updates,
        torch_rng=torch.get_rng_state(),
        cuda_rng=torch.cuda.get_rng_state_all() if model.device.type=='cuda' else None,
        policy_hash=parameter_hash(model.policy))
    pending_model=folder/f'slot-{slot}.pending.zip'
    pending_state=folder/f'slot-{slot}.pending.pt'
    model.save(pending_model)
    torch.save(payload,pending_state)
    pending_model.replace(model_path)
    pending_state.replace(state_path)
    receipt=dict(schema=SCHEMA,generation=generation,slot=slot,context=context(config),
        model=model_path.name,model_sha256=sha256(model_path),
        state=state_path.name,state_sha256=sha256(state_path),policy_hash=payload['policy_hash'],
        epoch=state['epoch'],next_game=state['next_game'],updates=bc.updates,
        source_pid=os.getpid(),source_process_started=psutil.Process().create_time())
    atomic_json(folder/f'slot-{slot}.json',receipt)
    atomic_json(latest,receipt)
    return latest


def read_recovery(path, config):
    import torch
    path=Path(path).resolve()
    receipt=read_json(path)
    if receipt['schema']!=SCHEMA or receipt['context']!=context(config):
        raise ValueError('Recovery training/data/initialization contract changed')
    model_path,state_path=(path.parent/receipt[k] for k in ('model','state'))
    if any(not p.resolve().is_relative_to(path.parent) for p in (model_path,state_path)):
        raise ValueError('Recovery file escapes manifest folder')
    check_file(model_path,receipt['model_sha256'])
    check_file(state_path,receipt['state_sha256'])
    state=torch.load(state_path,map_location='cpu',weights_only=True)
    if (state['policy_hash']!=receipt['policy_hash'] or state['updates']!=receipt['updates'] or
            state['epoch']!=receipt['epoch'] or state['next_game']!=receipt['next_game'] or
            not 1<=state['epoch']<=config['epochs'] or
            len(state['order'])!=len(config['training_games']) or
            sorted(state['order'])!=sorted(config['training_games']) or
            not 0<=state['next_game']<=len(state['order'])):
        raise ValueError('Recovery cursor/order/parameters conflict')
    best=Path(state['best_checkpoint']['path']).resolve()
    if not best.is_relative_to(path.parent.parent):
        raise ValueError('Best checkpoint escapes source run')
    check_file(best,state['best_checkpoint']['sha256'])
    return model_path,state,receipt
