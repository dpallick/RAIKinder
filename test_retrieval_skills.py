"""Regression: pick, physically carry, and place on a default random scene."""
import numpy as np
from retrieval_skills import make_env,execute
from kinder.envs.kinematic2d.utils import get_suctioned_objects

def test_retrieval():
    e=make_env();s,_=e.reset(seed=0);d={o.name:o for o in s}
    result,actions,states=execute(e,s,1)
    assert result['success'] and result['picked'],result
    assert all(e.action_space.contains(a) for a in actions)
    assert any(any(o==d['target_block'] for o,_ in get_suctioned_objects(st,d['robot'])) for st in states)
    assert not np.allclose([s.get(d['target_block'],k) for k in ['x','y']],[states[-1].get(d['target_block'],k) for k in ['x','y']])
    # Replay only logged actions, with no state edits between transitions.
    e.reset(seed=0)
    for a in actions:_,_,done,_,_=e.step(a)
    assert done
    e.close()
if __name__=='__main__':test_retrieval();print('Physical grasp / carry / placement replay passed')
