"""Stage 1 check: can a CALVIN state be restored closely enough to branch rollouts from it?

For each trial: roll the unguided policy T1 steps, snapshot (robot_obs, scene_obs), roll T2 more
steps recording the actions. Then restore the snapshot several times and replay the same actions.
Reports (a) how far the restored state is from the snapshot, (b) how far the replayed endpoint is
from the original endpoint (restore drops velocities and solver history), and (c) how far two
restores of the same snapshot end from each other (what K repeats from one end state rely on).
The repo's reset reshuffles the blocks; the shuffle is switched off here without editing the repo.
"""
import argparse, json, random
import numpy as np
import torch
import robomimic.utils.file_utils as FileUtils
import robomimic.utils.torch_utils as TorchUtils
from core.calvin_utils import generate_reset_state

GROUPS = {"tcp_pos_m": ("robot", slice(0, 3)), "tcp_orn_rad": ("robot", slice(3, 6)),
          "gripper_width_m": ("robot", slice(6, 7)), "arm_joints_rad": ("robot", slice(7, 14)),
          "door_drawer_m": ("scene", slice(0, 2)), "button_switch": ("scene", slice(2, 4)),
          "lights": ("scene", slice(4, 6)), "block_pos_m": ("scene", [6, 7, 8, 12, 13, 14, 18, 19, 20]),
          "block_rot_rad": ("scene", [9, 10, 11, 15, 16, 17, 21, 22, 23])}


def find_base(env):
    seen = env
    for _ in range(10):
        if hasattr(seen, "scene") and hasattr(seen, "robot"):
            return seen
        seen = getattr(seen, "unwrapped", None) if not hasattr(seen, "env") else seen.env
    raise RuntimeError("PlayTableSimEnv not found")


def full_state(base):
    s = base.get_state_obs()
    return {"robot": np.array(s["robot_obs"], dtype=np.float64), "scene": np.array(s["scene_obs"], dtype=np.float64)}


def diff(a, b):
    out = {}
    for name, (part, idx) in GROUPS.items():
        d = np.abs(a[part][idx] - b[part][idx])
        if name.endswith("rad"):
            d = np.minimum(d, 2 * np.pi - d)
        out[name] = float(d.max())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", required=True)
    ap.add_argument("--reset_poses", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--trials", type=int, default=6)
    ap.add_argument("--t1", type=int, default=30)
    ap.add_argument("--t2", type=int, default=40)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)

    device = TorchUtils.get_torch_device(try_to_use_cuda=True)
    policy, ckpt = FileUtils.policy_from_checkpoint(ckpt_path=args.agent, device=device, verbose=False)
    env, _ = FileUtils.env_from_checkpoint(ckpt_dict=ckpt, render=False, render_offscreen=True, verbose=False)
    base = find_base(env)
    shuffle = {"on": True}
    scene_reset = base.scene.reset
    base.scene.reset = lambda scene_obs=None, shuffle_movable_objects=False, table_only=False: scene_reset(
        scene_obs, shuffle_movable_objects=shuffle_movable_objects and shuffle["on"], table_only=table_only)
    poses = [np.array(k) for k in json.load(open(args.reset_poses))["robot_states"]]

    def step(obs_action):
        return env.step(np.array(obs_action, dtype=np.float64).copy())[0]

    trials = []
    for trial in range(args.trials):
        shuffle["on"] = True
        special, _ = generate_reset_state(sim_hold={"switch": 0})
        policy.start_episode()
        env.reset()
        obs = env.reset_to({"scene": special, "robot": random.choice(poses)})
        actions, snap = [], None
        for t in range(args.t1 + args.t2):
            if t == args.t1:
                snap = full_state(base)
            act = np.array(policy(ob=obs), dtype=np.float64)
            actions.append(act.copy())
            obs = step(act)
        final_orig = full_state(base)
        moved = diff(snap, final_orig)

        shuffle["on"] = False
        finals, restore_err = [], []
        for rep in range(args.reps):
            env.reset_to({"scene": snap["scene"].copy(), "robot": snap["robot"].copy()})
            base.robot.gripper_action = int(snap["robot"][-1])
            restore_err.append(diff(snap, full_state(base)))
            for act in actions[args.t1:]:
                step(act)
            finals.append(full_state(base))
        rec = {"trial": trial,
               "motion_during_replay_window": moved,
               "restore_error": {k: max(r[k] for r in restore_err) for k in GROUPS},
               "endpoint_vs_original": {k: max(diff(final_orig, f)[k] for f in finals) for k in GROUPS},
               "endpoint_between_restores": {k: max(diff(finals[0], f)[k] for f in finals[1:]) for k in GROUPS}}
        trials.append(rec)
        print(json.dumps(rec), flush=True)

    summary = {key: {k: max(t[key][k] for t in trials) for k in GROUPS}
               for key in ["motion_during_replay_window", "restore_error", "endpoint_vs_original", "endpoint_between_restores"]}
    json.dump({"args": vars(args), "summary_max_over_trials": summary, "trials": trials}, open(args.out, "w"), indent=1)
    print("SUMMARY", json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
