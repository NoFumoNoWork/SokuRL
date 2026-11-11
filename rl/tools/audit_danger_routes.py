"""Locate danger sensitivity along the frozen encoder/LSTM and Actor bypasses."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from audit_danger_attention import contexts, distributions, intervene, MAP_START, MAP_END
from soku_rl.rl.factual_history_ppo import FactualHistoryPPO


def centered_rms(x):
    x = x-x.mean(-1, keepdims=True)
    return float(np.sqrt(np.mean(x*x)))


def main(args):
    if args.output.exists(): raise ValueError('Fresh output required')
    args.output.mkdir(parents=True)
    torch.set_num_threads(1)
    model = FactualHistoryPPO.load(args.checkpoint, device='cpu')
    p = model.policy; p.set_training_mode(False)
    output = dict(status='RUNNING', records=[], caveat='Branch magnitude is not causal credit; full-history intervention is measured separately.')
    def save(): (args.output/'report.json').write_text(json.dumps(output, indent=2))
    modules = dict(features=p.features_extractor, actor=p.mlp_extractor.policy_net,
                   history=p.history_encoder, state=p.state_branch)
    for folder in args.context:
        for game, terminal, data, _ in list(contexts(folder))[:4]:
            obs = data['obs'].astype(np.float32); starts=data['episode_starts']
            variants={}
            for variant in ('baseline','danger_zero'):
                captured={k:[] for k in modules};handles=[]
                for key,module in modules.items():
                    def hook(m,i,o,k=key): captured[k].append(o.detach().numpy().copy())
                    handles.append(module.register_forward_hook(hook))
                try:
                    q=distributions(p,obs if variant=='baseline' else intervene(obs,variant),starts)
                finally:
                    for h in handles:h.remove()
                variants[variant]={k:np.concatenate(v) for k,v in captured.items()}
                variants[variant]['probabilities']=q
            a,b=variants['baseline'],variants['danger_zero']
            with torch.no_grad():
                weights=p.action_net.weight.detach().numpy();bias=p.action_net.bias.detach().numpy()
                main_logits=a['actor']@weights.T+bias
                history_logits=a['history']@weights.T
                state_logits=a['state']
                logits=main_logits+history_logits+state_logits
                mask=p.action_masks(torch.from_numpy(obs)).numpy()
                logits[~mask]=-np.inf
                q=torch.softmax(torch.from_numpy(logits),-1).numpy()
                error=float(abs(q-a['probabilities']).max())
                assert error<2e-5
                autonomous=mask.sum(1)>1
                legal=mask[autonomous][0]
                def rms(x):return centered_rms(x[autonomous][:,legal])
                altered=torch.from_numpy(intervene(obs,'enemy_id_history_zero'))
                id_state=p.state_branch(altered).numpy()
                id_history=p.history_encoder(altered[:,1481:]).numpy()@weights.T
                risk=obs[:,MAP_START:MAP_END].reshape(-1,3,16,24)
                patches=torch.from_numpy(risk).unfold(2,4,4).unfold(3,4,4).permute(0,2,3,1,4,5).reshape(len(obs),24,48)
                f=p.features_extractor
                content=torch.nn.functional.linear(patches,f.patch.weight,bias=None).numpy()
                constant=(f.patch.bias+f.positions+f.roles.weight[2]).detach().numpy()
            row=dict(source=str(folder),game=game,terminal=terminal,reconstruction_error=error,
                centered_logit_rms=dict(lstm=rms(main_logits),history=rms(history_logits),current_state=rms(state_logits)),
                danger_zero_delta=dict(encoder_rms=float(np.sqrt(np.mean((a['features']-b['features'])**2))),
                    encoder_natural_std_rms=float(np.sqrt(np.mean(a['features'].var(0)))),
                    lstm_logit_rms=rms((a['actor']-b['actor'])@weights.T),
                    history_max_absolute_delta=float(abs(a['history']-b['history']).max()),
                    state_max_absolute_delta=float(abs(a['state']-b['state']).max())),
                enemy_id_zero_delta=dict(current_state_logit_rms=rms(state_logits-id_state),
                                         history_logit_rms=rms(history_logits-id_history)),
                patch_content_rms=float(np.sqrt(np.mean(content**2))),
                patch_constant_rms=float(np.sqrt(np.mean(constant**2))))
            output['records'].append(row);save()
    output['status']='PASS_EXACT_ADDITIVE_ROUTE_DIAGNOSIS';save()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--context',type=Path,nargs='+',required=True)
    p.add_argument('--output',type=Path,required=True)
    main(p.parse_args())
