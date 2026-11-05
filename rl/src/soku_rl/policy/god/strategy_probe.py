"""Read-only main-choice ownership audit. No gameplay rules or input generation."""
from collections import Counter
from soku_rl.policy.action63 import INDEX,character_mask
from soku_rl.policy.god.executed_intents import RecordedGodActor


def ppo_mapping(entry,character=1):
    name=entry.get('command');exact=None
    if name in INDEX and character_mask(character)[INDEX[name]]:exact=INDEX[name]
    elif name and name.startswith('tap') and name[3:] in INDEX:
        return dict(status='INTENT_ONLY_NOT_EXECUTION_EQUIVALENCE',candidate_action=INDEX[name[3:]],
            candidate_name=name[3:],exact_action=None,source_command=name)
    candidates=[]
    if name:
        candidates=[dict(action=i,name=n) for n,i in INDEX.items()
            if n.startswith(name+'_') and character_mask(character)[i]]
    return dict(status='EXACT_VOCABULARY_NAME_NOT_NATIVE_ACCEPTANCE' if exact is not None else
        'DURATION_REQUIRED' if candidates else 'UNMAPPED',exact_action=exact,
        source_command=name,candidates=candidates)


class StrategyTrace:
    def __init__(self,seat,metadata,emit):
        self.seat=seat;self.metadata={b['branch_id']:b for b in metadata['branches']}
        self.emit=emit;self.frame=-1;self.history={};self.plan=None;self.serial=0;self.loop_serial=0
        self.pending=None;self.counts=Counter();self.last_root=None
        self.scalar_provider=lambda:{}

    def begin_frame(self,frame,history):self.frame=frame;self.history=history

    def close(self,reason,complete=True):
        if self.plan is None:return
        for entry in self.plan['helper_calls']:entry['ppo']=ppo_mapping(entry)
        self.plan.update(end_frame=self.frame,closed_by=reason,complete=complete)
        self.emit(self.plan);self.plan=None

    def callback(self,event,branch_id):
        if isinstance(event,bytes):event=event.decode()
        if event=='LOOP':
            self.close('NEXT_MAIN_STRATEGY_EVALUATION')
            self.loop_serial+=1
            self.pending=dict(frame=self.frame,loop_serial=self.loop_serial,lua_scalars=self.scalar_provider())
            self.counts['main_evaluations']+=1
        elif event=='BRANCH':
            branch=self.metadata[int(branch_id)]
            if branch['root']:
                if self.pending is None:raise RuntimeError('Root choice without pre-choice loop entry')
                self.serial+=1;self.counts['root_branch_selections']+=1
                self.plan=dict(strategy_id=f's{self.seat}-{self.serial}',seat=self.seat,
                    decision_frame=self.pending['frame'],selected_frame=self.frame,
                    loop_serial=self.pending['loop_serial'],branch=branch,
                    pre_evaluation_lua_scalars=self.pending['lua_scalars'],
                    same_branch_as_previous=self.last_root==int(branch_id),
                    pre_choice_states=[dict(offset=o,**self.history[self.pending['frame']+o])
                        for o in (0,-3,-6,-9) if self.pending['frame']+o in self.history],
                    missing_offsets=[o for o in (0,-3,-6,-9) if self.pending['frame']+o not in self.history],
                    nested_choices=[],helper_calls=[],passive_calls=[],
                    execution_status='ORIGINAL_LUA_OWNS_EXECUTION',
                    ppo_strategy_mapping='COMPOUND_PLAN_NOT_ASSUMED_SINGLE_ACTION')
                self.last_root=int(branch_id);self.pending=None
            elif self.plan is not None:
                self.plan['nested_choices'].append(dict(frame=self.frame,branch=branch))
                self.counts['nested_branch_entries']+=1
        else:raise ValueError(event)

    def record_calls(self,entries,passive):
        if self.plan is None:
            self.counts['unowned_scan_helpers']+=len(entries);return
        for entry in entries:
            if entry['frame']<self.plan['decision_frame']:raise RuntimeError('Old helper crossed strategy boundary')
            self.plan['helper_calls'].append(dict(entry,ppo=ppo_mapping(entry)))
        self.plan['passive_calls'].extend(passive)
        self.counts['owned_helpers']+=len(entries)

    @property
    def strategy_id(self):return self.plan['strategy_id'] if self.plan else None


class StrategyProbeActor(RecordedGodActor):
    def __init__(self,*args,trace,**kwargs):
        self.strategy_trace=trace
        super().__init__(*args,**kwargs)
        self.lua.globals()[b'__strategy_probe']=trace.callback
        def scalars():
            return {key.decode('ascii'):value for key,value in self.lua.globals().items()
                if isinstance(key,bytes) and key.isascii() and not key.startswith(b'__')
                and (type(value) in (bool,int,float) or value is None)}
        trace.scalar_provider=scalars

    def record_message(self,*parts):
        super().record_message(*parts)
        if self.strategy_trace.plan is not None:
            messages=self.strategy_trace.plan.setdefault('original_script_messages',[])
            messages.append(dict(frame=self.strategy_trace.frame,parts=[
                p.decode('cp932','replace') if isinstance(p,bytes) else str(p) for p in parts]))

    def _enter(self,*args):
        old=len(self.entries);super()._enter(*args)
        if len(self.entries)==old:return
        entry=self.entries[-1];plan=self.strategy_trace.plan
        entry['strategy_id']=self.strategy_trace.strategy_id
        if plan is not None:
            plan['helper_calls'].append(entry)
            self.strategy_trace.counts['owned_helpers']+=1
        else:self.strategy_trace.counts['unowned_scan_helpers']+=1

    def _passive(self,*args):
        super()._passive(*args)
        if self.strategy_trace.plan is not None:
            self.strategy_trace.plan['passive_calls'].append(self.passive_events[-1])

    def intents(self,keys):
        values=super().intents(keys)
        by_id={e['entry_id']:e for e in values}
        for entry in self.entries:
            mapped=by_id[entry['entry_id']]
            entry.update(choice=mapped['choice'],reason=mapped['reason'],command=mapped['command'])
        return values
