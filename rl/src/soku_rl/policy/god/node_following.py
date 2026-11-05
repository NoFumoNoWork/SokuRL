"""Opt-in, hash-bound two-node Lua rendezvous; never controls a native game.

The original recommendation is separate from the student-selected continuation.
This adapter deliberately supplies no BC labels or automatic PPO attachment.
"""
from collections import deque
import copy

from .continuous import ContinuousSourceTeacher, PlanState
from .source_adapter import SOURCES,digest,split_loop


SCRIPT='01_marisa_main.ai'
NODES={
    'far_a':dict(line=1813,candidates=('6A','3A'),
                 condition='original farA/guard/hitstop/front predicates'),
    'aaa':dict(line=1929,candidates=('WAIT4_THEN_3A_OR_5A','5C'),
              condition='original AAA/guard/hitstop/front predicates'),
}

HELPERS=br'''
function _student_node_a(draw)
  local token=_open_student_node('far_a',draw,nil,my_dir,front,d_front,is_dir_front,RnI_B,RnI_C)
  coroutine.yield({source='@community/01_marisa_main.ai',line=1813,helpers={},node=token})
  return _student_node_value(token,draw)
end
function _student_node_b(draw)
  local second=nil
  if draw~=1 then second=math.random(2) end
  local token=_open_student_node('aaa',draw,second,my_dir,front,d_front,is_dir_front,RnI_B,RnI_C)
  _student_node_b_token=token
  coroutine.yield({source='@community/01_marisa_main.ai',line=1929,helpers={},node=token})
  return _student_node_value(token,draw)
end
function _student_node_b_second()
  local draw=nil
  if _student_second_needs_draw(_student_node_b_token) then draw=math.random(2) end
  return _student_second_value(_student_node_b_token,draw)
end
'''


def adapted_main(original):
    """Preserve full main priority and line count; change three pinned calls."""
    if digest(original)!=SOURCES[SCRIPT]:raise ValueError('unreviewed main source')
    code,_=split_loop(original,b'main',b'teacher_decide')
    lines=code.splitlines(keepends=True)
    for line,old,new in (
        (1813,b'math.random(4)',b'_student_node_a(math.random(4))'),
        (1929,b'math.random(2)',b'_student_node_b(math.random(2))'),
        (1936,b'math.random(2)',b'_student_node_b_second()')):
        if lines[line-1].count(old)!=1:raise ValueError('reviewed choice seam changed')
        lines[line-1]=lines[line-1].replace(old,new,1)
    return b''.join(lines)


class NodeFollowingTeacher(ContinuousSourceTeacher):
    """Query -> offer -> resolve at the SAME state, then reconcile real inputs.

    Candidate membership is Lua eligibility, not native move legality.
    WAIT4 is an original conditional operation, not a new student action ID.
    """
    def __init__(self,*args,**kwargs):
        self.waiting_node=None;self.active_node=None;self.node_serial=0
        self.node_history=deque(maxlen=128)
        self._node_mask=None;self._node_facing=None
        super().__init__(*args,**kwargs)
        if self.script!=SCRIPT:raise ValueError('only two reviewed Marisa nodes')

    def require(self,name):
        name=name.decode('ascii') if isinstance(name,bytes) else name
        already=name in self.loaded
        super().require(name)
        if name==SCRIPT and not already:
            self.env[b'_open_student_node']=self._open_node
            self.env[b'_student_node_value']=self._selected_value
            self.env[b'_student_second_value']=self._second_value
            self.env[b'_student_second_needs_draw']=self._second_needs_draw
            self.compile(HELPERS,b'@adapter/node_following')()
            self.compile(adapted_main(self.package.files[SCRIPT]),b'@community/'+SCRIPT.encode())()

    def _open_node(self,name,draw,second,facing,front,down_front,is_dir_front,hold_b,hold_c):
        name=name.decode('ascii');draw=int(draw)
        if self.waiting_node is not None:raise ValueError('unresolved source node')
        if name not in NODES:raise ValueError('unknown source node')
        recommendation=(('6A' if draw==1 else '3A') if name=='far_a' else
                        'WAIT4_THEN_3A_OR_5A' if draw==1 else '5C' if second==2 else None)
        self.node_serial+=1
        self.waiting_node=dict(token=self.node_serial,node=name,frame=self.frame,
            plan_id=self.serial,source='@community/'+SCRIPT,line=NODES[name]['line'],
            candidates=list(NODES[name]['candidates']),recommendation=recommendation,
            original_draw=draw,original_second=None if second is None else int(second),
            candidate_semantics='SOURCE_BRANCH_NOT_NATIVE_LEGALITY',status='OFFERED')
        self.waiting_node['input_context']=dict(
            facing=int(facing),front=int(front),down_front=int(down_front),
            is_dir_front=bool(is_dir_front),
            requested=list(self.api.requested),
            hold_b=hold_b,hold_c=hold_c)
        return self.node_serial

    def _selected_value(self,token,draw):
        record=self._record(token)
        if record['selection']=='ORIGINAL':return int(draw)
        return 1 if record['selection']==NODES[record['node']]['candidates'][0] else 2

    def _second_needs_draw(self,token):
        return self._record(token)['original_second'] is None

    def _second_value(self,token,extra_draw):
        record=self._record(token)
        draw=record['original_second']
        if draw is None:
            # Alternative C branch needs its own second random call. Advance
            # the existing episode RNG, never manufacture a global random state.
            if type(extra_draw) not in (int,float) or extra_draw not in (1,2):
                raise ValueError('actual Lua second random draw required')
            draw=int(extra_draw)
            record['selected_branch_extra_draw']=draw
        return draw if record['selection']=='ORIGINAL' else 2

    def _record(self,token):
        if self.active_node is None or self.active_node['token']!=int(token):
            raise ValueError('stale source node token')
        return self.active_node

    def _plan_pause(self,done,provenance,facing,legal_actions):
        if self.waiting_node is None:return None
        if done or provenance is None or provenance[b'node']!=self.waiting_node['token']:
            raise ValueError('invalid source node suspension')
        self.pending=None;self.state=PlanState.WAITING
        self._node_mask=tuple(legal_actions);self._node_facing=facing
        self.counts['node_offers']+=1
        return self.result(None,'SOURCE_NODE_CHOICE_REQUIRED',node_offer=copy.deepcopy(self.waiting_node))

    def query(self,*args,**kwargs):
        if self.waiting_node is not None:
            raise ValueError('resolve or reject source node before next observation')
        return super().query(*args,**kwargs)

    def resolve_node(self,token,choice):
        """ORIGINAL preserves the script; outside choices invalidate only plan."""
        record=self.waiting_node
        if type(token) is not int or record is None or token!=record['token'] or record['frame']!=self.frame:
            raise ValueError('stale source node resolution')
        if not isinstance(choice,str):raise ValueError('explicit source branch or ORIGINAL required')
        if choice!='ORIGINAL' and choice not in record['candidates']:
            rejected=copy.deepcopy(record)
            self.invalidate('STUDENT_CHOICE_OUTSIDE_SOURCE_NODE')
            return self.result(None,'STUDENT_CHOICE_OUTSIDE_SOURCE_NODE',
                               rejected_node=rejected,student_choice=choice)
        record.update(selection=choice,status='SELECTED')
        self.active_node=record;self.waiting_node=None
        self.node_history.append(record)
        self.counts['node_resolutions']+=1
        return self._advance_plan(self._node_facing,self._node_mask)

    def invalidate(self,reason):
        if self.waiting_node is not None:self.node_history.append(self.waiting_node)
        for record in (self.waiting_node,self.active_node):
            if record is not None:record.update(status='INVALIDATED',reason=reason)
        self.waiting_node=self.active_node=None
        super().invalidate(reason)

    def result(self,label,reason,**extra):
        row=super().result(label,reason,**extra)
        # The selected plan's next input is NOT the original teacher target.
        row['execution_label']=row['training_label'];row['training_label']=None
        active=self.active_node if self.active_node and self.active_node['plan_id']==self.serial else None
        row['teacher_recommendation']=None if active is None else active['recommendation']
        row['followed_choice']=None if active is None else active['selection']
        row['node_execution_status']='NOT_NATIVE_ACCEPTANCE'
        return row

    def report(self):
        report=super().report()
        counts=report['counts']
        for name in list(counts):
            if name=='labels' or name.startswith('labels:'):
                counts[name.replace('labels','execution_candidates',1)]=counts.pop(name)
        report['valid_label_fraction']=0.0
        return dict(report,node_history=copy.deepcopy(list(self.node_history)),
            awaiting_node=copy.deepcopy(self.waiting_node),adapter='two_source_nodes_opt_in',
            bc_labels_enabled=False,full_main_priority_preserved=True)
