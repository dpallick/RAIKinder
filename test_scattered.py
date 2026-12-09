"""Validate random-band placement without requiring centerline intersections."""
import numpy as np
from corridor_env import polygon
from retrieval_skills import make_env,encode

def test_scattered():
    env=make_env(3,'scattered');offsets=[]
    for seed in [0,1,2,3,4,10000,10001,10002]:
        s,_=env.reset(seed=seed);d={o.name:o for o in s}
        target=polygon(s,d['target_block']);goal=polygon(s,d['target_region'])
        a=np.array(target.centroid.coords[0]);b=np.array(goal.centroid.coords[0]);delta=b-a;length=np.linalg.norm(delta);normal=np.array([-delta[1],delta[0]])/length
        placed=[]
        for name in ['obstruction0','obstruction1','obstruction2']:
            p=polygon(s,d[name]);c=np.array(p.centroid.coords[0]);fraction=np.dot(c-a,delta)/length**2;offset=np.dot(c-a,normal)
            assert .18-1e-6<=fraction<=.82+1e-6
            assert abs(offset)<=min(.32,.2*length)+1e-6
            assert not p.intersects(target) and not p.intersects(goal)
            assert not any(p.intersects(q) for q in placed);placed.append(p);offsets.append(offset)
        again,_=env.reset(seed=seed);np.testing.assert_array_equal(encode(s),encode(again))
    assert np.std(offsets)>.05
    env.close()
if __name__=='__main__':test_scattered();print('Scattered bounds, separation, variation and reproducibility passed')
