"""Observe original GodActor helper calls, never replace its coroutine/inputs."""
from soku_rl.policy.god.runtime import GodActor
from soku_rl.policy.god.command_intents import IntentSourceTeacher,SourceCommandCompiler,intent_catalog,MOTIONS


class RecordedGodActor(GodActor):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.compiler=SourceCommandCompiler(self.policy.package)
        self.catalog=intent_catalog();self.by_name={e['name']:i for i,e in enumerate(self.catalog)}
        self.entries=[];self.passive_events=[];self.stacks={};self.roots={};self.serial=0;self.record_frame=-1
        self.install=self.lua.eval(b'''function(env,enter,leave,passive,names)
          local installed={}
          return function()
            for _,n in ipairs(names) do
              local f=env[n]
              if f~=nil and f~=installed[n] then
                local wrapped=function(...)
                  local at=debug.getinfo(2,'Sl')
                  local co=tostring(coroutine.running())
                  if n=='wait' or n=='yield' then
                    passive(n,{...},at.source,at.currentline,co)
                    return f(...)
                  end
                  enter(n,{...},at.source,at.currentline,env.my_dir,env.is_dir_front,co)
                  local result={f(...)}
                  leave(n,co)
                  return unpack(result)
                end
                env[n]=wrapped;installed[n]=wrapped
              end
            end
          end
        end''')(self.lua.globals(),self._enter,self._leave,self._passive,self.lua.table_from(
            [n.encode() for n in ('key_event','key_event2','command','key_on','key_off','key_reset','key_resetEX','wait','yield',
              'lvr66','lvr44',*(f'lvr{m}' for m in MOTIONS),*(f'lvr{m}h' for m in MOTIONS),
              'lvr2368','lvr2148')]))
        self.install()

    def require(self,name):
        super().require(name)
        if hasattr(self,'install'):self.install()

    def _enter(self,name,args,source,line,facing,front,coroutine):
        name=name.decode('ascii')
        stack=self.stacks.setdefault(coroutine,[])
        if not stack:
            self.serial+=1
            values=[args[i] for i in range(1,len(args)+1)]
            values=[v.decode('ascii') if isinstance(v,bytes) else v for v in values]
            entry=dict(helper=name,arguments=values,source=source.decode('ascii'),line=int(line),
                frame=self.record_frame,entry_id=self.serial,requested=tuple(self.api.requested),
                facing=int(facing),is_dir_front=front,evidence_version='helper_call_effect_v2',
                input_delay=int(self.api.delays[b'key_delay']))
            self.entries.append(entry)
            self.roots[coroutine]=entry
        stack.append(name)

    def _leave(self,name,coroutine):
        stack=self.stacks.get(coroutine,[])
        if not stack or stack.pop()!=name.decode('ascii'):raise RuntimeError('original helper stack mismatch')
        if not stack:
            entry=self.roots.pop(coroutine,None)
            if entry is not None:
                entry['requested_after']=tuple(self.api.requested)
                entry['completed_frame']=self.record_frame

    def _passive(self,name,args,source,line,coroutine):
        self.passive_events.append(dict(helper=name.decode('ascii'),
            arguments=[args[i] for i in range(1,len(args)+1)],source=source.decode('ascii'),
            line=int(line),frame=self.record_frame,inside_control_helper=bool(self.stacks.get(coroutine))))

    @property
    def stack(self):return [name for stack in self.stacks.values() for name in stack]

    def act_observation(self,current):
        self.record_frame=int(current.world['frame']);self.entries=[];self.passive_events=[]
        return super().act_observation(current)

    def intents(self,keys):
        output=[]
        for e in self.entries:
            if e['helper'] in ('key_on','key_off','key_reset','key_resetEX'):
                choice,reason=self._input_effect(e)
            else:
                choice,reason=IntentSourceTeacher.map_entry(self,e,keys,strict_program=False)
            output.append(dict(e,choice=choice,reason=reason,
                command=None if choice is None else self.catalog[choice]['name']))
        return output

    def _input_effect(self,entry):
        before=tuple(entry['requested']);after=entry.get('requested_after')
        if after is None or entry.get('completed_frame')!=entry['frame']:
            return None,'SOURCE_INPUT_EFFECT_NOT_COMPLETED'
        if before==after:return None,'SOURCE_INPUT_NO_CHANGE'
        if tuple(after)!=tuple(self.api.requested):
            # ScriptAPI queues writes until inputs() at the end of this frame.
            # Equal-delay writes superseded before that flush never form a frame.
            if entry.get('input_delay')==self.api.delays[b'key_delay']:
                return None,'SOURCE_INPUT_EFFECT_SUPERSEDED_BEFORE_FLUSH'
            return None,'SOURCE_INPUT_EFFECT_SUPERSEDED'
        if not any(after):return self.by_name['RELEASE'],'EXPLICIT_SOURCE_RELEASE_ALL'
        keys=(after[3]-after[2],after[1]-after[0],*after[4:])
        if not any(keys[2:5]) and not any(keys[6:]):
            from sokurl_platform.command_input import DIRECTIONS
            direction=next(d for d,xy in DIRECTIONS.items() if xy==(keys[0]*entry['facing'],keys[1]))
            return self.by_name[f'{direction}'+('D' if keys[5] else 'move')],'EXPLICIT_SOURCE_INPUT_EFFECT'
        return IntentSourceTeacher.map_entry(self,entry,keys,strict_program=False)

    def active_plan_ids(self,keys):
        return [e['entry_id'] for e in self.roots.values()
            if IntentSourceTeacher.map_entry(self,e,keys,strict_program=False)[0] is not None]

    def active_choice(self,keys):
        choices={IntentSourceTeacher.map_entry(self,e,keys,strict_program=False)[0] for e in self.roots.values()}
        return choices.pop() if len(choices)==1 else None
