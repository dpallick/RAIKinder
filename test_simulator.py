"""Check the simulator restoration assumption behind rollout labels."""
import numpy as np
import kinder
kinder.register_all_environments()
e=kinder.make('kinder/ClutteredRetrieval2D-o1-v0',allow_state_access=True).unwrapped
s,_=e.reset(seed=7)
a=np.array([.01,0,0,0,0],dtype=np.float32)
e.set_state(s.copy());s1,*_=e.step(a)
e.step(a)
e.set_state(s.copy());s2,*_=e.step(a)
np.testing.assert_allclose(s1,s2)
assert e.action_space.contains(a)
e.close()
print('Simulator state restoration: passed')
