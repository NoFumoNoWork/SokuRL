"""Opt-in Lua source-call provenance over the strict two-node teacher.

No nil aliases, missing-state defaults or native reads are installed here.
Source calls are not automatically training labels or accepted native actions.
"""
from .command_intents import IntentSourceTeacher, SourceCommandCompiler, intent_catalog
from .node_following import NodeFollowingTeacher
from .continuous import PlanState


class ObservedNodeTeacher(NodeFollowingTeacher):
    def __init__(self, *args, capture_wait=False, known_nil_typo=False, **kwargs):
        if type(capture_wait) is not bool:raise ValueError('explicit wait capture contract required')
        if type(known_nil_typo) is not bool:raise ValueError('explicit nil typo contract required')
        self.capture_wait=capture_wait
        super().__init__(*args, **kwargs)
        if known_nil_typo:
            # Approved compatibility: preserve the unassigned Lua value, not
            # the intended enemy_char branch. All other missing globals trap.
            self.lua.eval(b'''function(env)
              local mt=getmetatable(env);local index=mt.__index
              mt.__index=function(t,k)
                if k=='enemy_cahr' then return nil end
                return index(t,k)
              end
            end''')(self.env)
        self.compiler=SourceCommandCompiler(self.package)
        self.catalog=intent_catalog()
        self.by_name={entry['name']:i for i,entry in enumerate(self.catalog)}
        self.intent_stack=[]
        self.intent_entries=[]
        names=('key_event','key_event2','command','key_on','key_off','key_reset','key_resetEX',
               'lvr66','lvr44','lvr236','lvr623','lvr214','lvr421','lvr22',
               'lvr236h','lvr623h','lvr214h','lvr421h','lvr22h','lvr2368','lvr2148')
        if capture_wait:names+=('wait',)
        wrap=self.lua.eval(b'''function(f,n,enter,leave,env)
          return function(...)
            local at=debug.getinfo(2,'Sl')
            enter(n,{...},at.source,at.currentline,env.my_dir,env.is_dir_front)
            local result={f(...)}
            leave(n)
            return unpack(result)
          end
        end''')
        for name in names:
            self.env[name.encode()]=wrap(self.env[name.encode()],name.encode(),
                                         self._enter,self._leave,self.env)

    # Reuse existing source-call capture and exact finite-helper mapping only.
    # Reuse provenance methods without installing implicit compatibility rules.
    _enter=IntentSourceTeacher._enter
    _leave=IntentSourceTeacher._leave
    map_entry=IntentSourceTeacher.map_entry

    def invalidate(self, reason):
        super().invalidate(reason)
        if hasattr(self,'intent_stack'):self.intent_stack.clear()

    def finish_empty_scan(self):
        if (self.pending is None or not self.pending['done']
                or any(e['helper'] not in ('key_reset','key_resetEX') for e in self.intent_entries)):
            raise ValueError('only a completed scan without source operations can close')
        self.runner=self.pending=None
        self.clear_plan();self.write_cursor=0;self.tactics.discard()
        self.state=PlanState.READY
        self.counts['completed_empty_scans']+=1

    def query(self,*args,**kwargs):
        self.intent_entries=[]
        return super().query(*args,**kwargs)

    def _advance_plan(self,*args,**kwargs):
        row=super()._advance_plan(*args,**kwargs)
        entries=[]
        keys=None
        if row.get('execution_label') is not None:
            from soku_rl.env.encoding import decode_action
            keys=decode_action(self.interface.command(row['execution_label'])).inputs
        for entry in self.intent_entries:
            if entry['helper'] in ('key_reset','key_resetEX'):
                choice,reason=None,'SOURCE_RESET_NOT_A_COMMAND'
            else:
                choice,reason=self.map_entry(entry,keys,strict_program=True)
            # This is provenance only; source dependency failure invalidates all
            # entries, even if one helper ran before the failure.
            valid=choice is not None and keys is not None
            entries.append(dict(entry,choice=choice if valid else None,
                command=None if choice is None else self.catalog[choice]['name'],
                valid=valid,reason=reason if keys is not None else 'UNTRUSTED_SOURCE_QUERY'))
        row['source_calls']=entries
        return row
