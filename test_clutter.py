"""The observation and critic must include every generated obstacle."""
from retrieval_skills import make_env, encode
from skill_experiment import geometry


def test_clutter_features():
    for n in (1, 3, 10):
        env = make_env(n)
        state, _ = env.reset(seed=0)
        obstacles = [o for o in state if o.name.startswith('obstruction')]
        assert len(obstacles) == n
        assert encode(state).shape == (14 + 5 * (n - 1),)
        assert geometry(state, 0).shape == (23 + 9 * (n - 1),)
        for obj in obstacles:
            changed = state.copy()
            changed.set(obj, 'x', state.get(obj, 'x') + .1)
            assert (encode(changed) != encode(state)).any()
            assert (geometry(changed, 0) != geometry(state, 0)).any()
        env.close()

if __name__ == '__main__':
    test_clutter_features()
    print('All obstacles influence both models: passed')
