"""Check corridor placement, separation, and deterministic resets."""
import numpy as np
from shapely.geometry import LineString
from corridor_env import polygon
from retrieval_skills import make_env,encode

def test_corridor():
    env=make_env(3,'corridor')
    for seed in [0,1,2,3,4,10000,10001,10002]:
        s,_=env.reset(seed=seed);d={o.name:o for o in s}
        target=polygon(s,d['target_block']);goal=polygon(s,d['target_region'])
        route=LineString([target.centroid,goal.centroid]);placed=[]
        for name in ['obstruction0','obstruction1','obstruction2']:
            p=polygon(s,d[name]);assert route.intersects(p)
            assert not p.intersects(target) and not p.intersects(goal)
            assert not any(p.intersects(q) for q in placed);placed.append(p)
        again,_=env.reset(seed=seed);np.testing.assert_array_equal(encode(s),encode(again))
    env.close()
if __name__=='__main__':test_corridor();print('Corridor layout and deterministic resets passed')
