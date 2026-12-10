"""Measurement batch: for one start state, do different samples of skill A end in states that
differ in how easily skill B (guided switch-on) succeeds?

For each seeded start state S_i: N_A independent unguided rollouts (skill A, repo's first-behaviour
stop rule), and from each A end state K guided switch-on rollouts. Settings fixed beforehand:
B cut-off 100 steps (rollouts still run to 300), K=5, N_A=8, 30 start states, guidance scale 1.5,
ss 4, alpha 30. Starts and restores are identical to paired.py.
"""
import argparse, json, random
import numpy as np
import torch
import robomimic.utils.file_utils as FileUtils
import robomimic.utils.torch_utils as TorchUtils
from core.calvin_utils import generate_reset_state, check_state_difference, articulated_binaries_from_start_state
from core.dynamics_models import FinalStatePredictionDino
from core.embedder_datasets import MultiviewDataset
from core.dynaguide import calculate_classifier_guidance
from first_behavior import label
from restore_test import find_base, full_state

SWITCH, SWITCH_MID = 3, 0.045


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", required=True); ap.add_argument("--guidance", required=True)
    ap.add_argument("--pos_examples", required=True); ap.add_argument("--reset_poses", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--n", type=int, default=30); ap.add_argument("--n_a", type=int, default=8)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--horizon", type=int, default=300); ap.add_argument("--a_horizon", type=int, default=400)
    ap.add_argument("--scale", type=float, default=1.5); ap.add_argument("--ss", type=int, default=4)
    ap.add_argument("--alpha", type=float, default=30); ap.add_argument("--seed", type=int, default=2)
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--num_shards", type=int, default=1)
    args = ap.parse_args()
    device = TorchUtils.get_torch_device(try_to_use_cuda=True)
    policy, ckpt = FileUtils.policy_from_checkpoint(ckpt_path=args.agent, device=device, verbose=False)
    model = FinalStatePredictionDino(7, 16, cameras=["third_person"], reconstruction=True, proprio="proprio", proprio_dim=15)
    model.load_state_dict(torch.load(args.guidance)); model.to("cuda").eval()
    good = MultiviewDataset(args.pos_examples, action_chunk_length=16, cameras=["third_person"],
                            padding=True, pad_mode="repeat", proprio="proprio")
    grad_fn, _, _ = calculate_classifier_guidance(model, good_dataset=good, main_camera="third_person",
                                                  scale=args.scale, bad_dataset=None, alpha=args.alpha, max_examples=None)
    env, _ = FileUtils.env_from_checkpoint(ckpt_dict=ckpt, render=False, render_offscreen=True, verbose=False)
    base = find_base(env)
    shuffle = {"on": True}
    scene_reset = base.scene.reset
    base.scene.reset = lambda scene_obs=None, shuffle_movable_objects=False, table_only=False: scene_reset(
        scene_obs, shuffle_movable_objects=shuffle_movable_objects and shuffle["on"], table_only=table_only)
    poses = [np.array(k) for k in json.load(open(args.reset_poses))["robot_states"]]
    env.reset()

    def seed_all(s):
        random.seed(s); np.random.seed(s); torch.manual_seed(s)

    def restore(state):
        policy.start_episode()
        obs = env.reset_to({"scene": state["scene"].copy(), "robot": state["robot"].copy()})
        base.robot.gripper_action = int(state["robot"][-1])
        return obs

    with open(f"{args.out_dir}/shard_{args.shard}.jsonl", "a") as out:
        for i in range(args.n):
            if i % args.num_shards != args.shard:
                continue
            seed = args.seed * 1000003 + i
            seed_all(seed); base.seed(seed); base.scene.np_random = base.np_random
            special, _ = generate_reset_state(sim_hold={"switch": 0})
            shuffle["on"] = True
            env.reset_to({"scene": special, "robot": random.choice(poses)})
            start = full_state(base)
            shuffle["on"] = False
            binaries = articulated_binaries_from_start_state(start["scene"])
            for a in range(args.n_a):
                seed_all(seed + 7 + 100 * a)
                obs = restore(start)
                a_len = args.a_horizon
                for t in range(args.a_horizon):
                    obs = env.step(np.array(policy(ob=obs)))[0]
                    cur = full_state(base)
                    if check_state_difference(start["scene"], cur["scene"], cur["robot"][0:3], binaries, for_display=False):
                        a_len = t + 1
                        break
                end = full_state(base)
                a_label = label(start["scene"], end["scene"])
                on = bool(end["scene"][SWITCH] > SWITCH_MID)
                times = []
                if not on:
                    for rep in range(args.k):
                        seed_all(seed + 500000 + 10000 * a + 100 * rep)
                        obs = restore(end)
                        t_switch = None
                        for t in range(args.horizon):
                            act = policy(ob=obs, guidance_function=grad_fn, guidance_type="diffusion", ss=args.ss)
                            obs = env.step(np.array(act))[0]
                            if base.get_state_obs()["scene_obs"][SWITCH] > SWITCH_MID:
                                t_switch = t + 1
                                break
                        times.append(t_switch)
                rec = {"index": i, "a": a, "seed": seed, "a_label": a_label, "a_len": a_len, "switch_on_after_A": on,
                       "t_switch": times, "end_robot": end["robot"].tolist(), "end_scene": end["scene"].tolist(),
                       "start_robot": start["robot"].tolist(), "start_scene": start["scene"].tolist()}
                out.write(json.dumps(rec) + "\n"); out.flush()
                print(i, a, a_label, a_len, times, flush=True)
    print("MEASURE_SHARD_DONE")


if __name__ == "__main__":
    main()
