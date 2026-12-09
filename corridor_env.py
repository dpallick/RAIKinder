"""Custom initialization: clutter lies between the target block and goal region.

Only reset sampling changes; all transitions and success checks are native KinDER.
"""
import numpy as np
from shapely.geometry import Polygon, Point, LineString, box
from kinder.envs.kinematic2d.clutteredretrieval2d import ObjectCentricClutteredRetrieval2DEnv
from kinder.envs.utils import rectangle_object_to_geom


def polygon(state,obj):
    return Polygon(rectangle_object_to_geom(state,obj,{}).vertices)


class CorridorRetrievalEnv(ObjectCentricClutteredRetrieval2DEnv):
    scattered = False

    def _sample_initial_state(self):
        for _ in range(200):
            state=super()._sample_initial_state()
            objects={o.name:o for o in state}
            target=polygon(state,objects['target_block'])
            goal=polygon(state,objects['target_region'])
            start=np.array(target.centroid.coords[0]);end=np.array(goal.centroid.coords[0])
            delta=end-start;length=np.linalg.norm(delta)
            obstacles=sorted([o for o in state if o.name.startswith('obstruction')],key=lambda o:o.name)
            if length<max(1.1,.3*(len(obstacles)+1)):continue
            normal=np.array([-delta[1],delta[0]])/length
            robot=objects['robot']
            # Conservatively reserve the entire base/arm footprint at reset.
            reserved=[target,goal,Point(state.get(robot,'x'),state.get(robot,'y')).buffer(.33)]
            route=LineString([start,end]);world=box(.02,.02,2.48,2.48)
            valid=True
            for i,obj in enumerate(obstacles):
                for _ in range(100):
                    if self.scattered:
                        fraction=self.np_random.uniform(.18,.82)
                        width=min(.32,.20*length)
                        offset=self.np_random.uniform(-width,width)
                    else:
                        fraction=(i+1)/(len(obstacles)+1)+self.np_random.uniform(-.025,.025)
                        offset=self.np_random.uniform(-.025,.025)
                    center=start+fraction*delta+offset*normal
                    theta=self.np_random.uniform(-np.pi,np.pi)
                    rotation=np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
                    origin=center-rotation@np.array([state.get(obj,'width'),state.get(obj,'height')])/2
                    for key,val in zip(['x','y','theta'],[*origin,theta]):state.set(obj,key,float(val))
                    poly=polygon(state,obj)
                    if world.contains(poly) and (self.scattered or route.intersects(poly)) and not any(poly.buffer(.025).intersects(p) for p in reserved):
                        reserved.append(poly);break
                else:valid=False;break
            if valid and self._initial_state_is_valid(state):return state
        raise RuntimeError('Could not sample a valid corridor scene; reduce obstacle count.')


class ScatteredRetrievalEnv(CorridorRetrievalEnv):
    """Random positions across a broad band between the target and goal."""
    scattered = True
