"""Real random-scene retrieval using official parameterized KinDER skills."""
import numpy as np
from kinder.envs.kinematic2d.clutteredretrieval2d import ObjectCentricClutteredRetrieval2DEnv
from kinder.envs.kinematic2d.utils import get_suctioned_objects
from kinder_models.kinematic2d.envs.clutteredretrieval2d.parameterized_skills import GroundPickController, GroundMoveToController
from bilevel_planning.trajectory_samplers.trajectory_sampler import TrajectorySamplingFailure


def make_env(num_obstructions=1, layout="random"):
    from corridor_env import CorridorRetrievalEnv, ScatteredRetrievalEnv
    if layout not in ("random", "corridor", "scattered"):raise ValueError(layout)
    cls=CorridorRetrievalEnv if layout=="corridor" else ObjectCentricClutteredRetrieval2DEnv
    if layout=="scattered":cls=ScatteredRetrievalEnv
    return cls(num_obstructions=num_obstructions,allow_state_access=True,render_mode='rgb_array')

def encode(s):
    d={o.name:o for o in s}
    extra=[s.get(d[n],k) for n in sorted(d) if n.startswith('obstruction') and n!='obstruction0' for k in ['x','y','theta','width','height']]
    return np.array([s.get(d[n],k) for n in ['robot','target_block','target_region','obstruction0'] for k in ['x','y','theta']] + [s.get(d['obstruction0'],k) for k in ['width','height']]+extra,dtype=np.float32)

def execute(env,initial,side,callback=None):
    env.set_state(initial.copy());s=initial.copy();d={o.name:o for o in s};actions=[];states=[s.copy()];picked=False;done=False;reason='timeout'
    if callback:callback(s,'approach',False)
    for phase,cls,objs,params in [('grasp',GroundPickController,[d['robot'],d['target_block']],(.5,(side+.5)/4,.18)),('transport',GroundMoveToController,[d['robot'],d['target_block'],d['target_region']],(s.get(d['target_region'],'theta')+np.pi)/(2*np.pi))]:
        ctrl=cls(objs,env.action_space,env.initial_constant_state);ctrl.reset(s,params)
        try:
            for _ in range(500):
                a=ctrl.step();s,_,done,_,_=env.step(a);ctrl.observe(s);actions.append(a);states.append(s.copy())
                if callback:callback(s,phase,done)
                if done:break
                if ctrl.terminated():break
            if done:reason='success';break
            if phase=='grasp':
                picked=any(o==d['target_block'] for o,_ in get_suctioned_objects(s,d['robot']))
                if not picked:reason='grasp_failed';break
        except TrajectorySamplingFailure:
            reason=phase+'_planning_failed';break
    return dict(success=bool(done),picked=picked,reason=reason,steps=len(actions)),actions,states

if __name__=='__main__':
    e=make_env()
    for seed in range(3):
        s,_=e.reset(seed=seed)
        for side in range(4):print(seed,side,execute(e,s,side)[0],flush=True)
    e.close()
