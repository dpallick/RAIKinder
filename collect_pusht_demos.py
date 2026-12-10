"""Collect successful KinDER DynPushT2D action demonstrations with WASD."""
import argparse
import json
from pathlib import Path

import numpy as np
import pygame
from pusht_action_steering import ENV_ID, make_pusht_env


def main(args):
    pygame.init()
    env = make_pusht_env(allow_state_access=False)
    obs, _ = env.reset(seed=args.seed)
    frame = env.render()
    height, width = frame.shape[:2]
    screen = pygame.display.set_mode((width, height + 52))
    pygame.display.set_caption("KinDER PushT demonstrations | WASD move | N reset | Q save and quit")
    font = pygame.font.SysFont(None, 22)
    clock = pygame.time.Clock()
    saved_obs, saved_actions, episode_ends, successes = [], [], [], []
    current_obs, current_actions = [obs.copy()], []
    episode = 0
    done = False
    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_q:
                running = False
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_n:
                episode += 1
                obs, _ = env.reset(seed=args.seed + episode)
                current_obs, current_actions = [obs.copy()], []
                done = False

        keys = pygame.key.get_pressed()
        action = np.zeros(2, dtype=np.float64)
        if keys[pygame.K_a]: action[0] -= args.action_step
        if keys[pygame.K_d]: action[0] += args.action_step
        if keys[pygame.K_s]: action[1] -= args.action_step
        if keys[pygame.K_w]: action[1] += args.action_step
        action = np.clip(action, env.action_space.low, env.action_space.high)
        if not done and np.any(action):
            obs, _, terminated, truncated, _ = env.step(action)
            current_actions.append(action.astype(np.float32))
            current_obs.append(obs.copy())
            done = bool(terminated or truncated)
            if done and terminated:
                saved_obs.extend(current_obs[:-1])
                saved_actions.extend(current_actions)
                successes.append(True)
                episode_ends.append(len(saved_actions))
                print(f"Success: saved episode {len(successes)} ({len(current_actions)} actions)", flush=True)
                # Keep terminal frame until N starts the next random scene.
            elif done:
                successes.append(False)

        frame = env.render()
        surface = pygame.surfarray.make_surface(np.transpose(frame, (1, 0, 2)))
        screen.blit(surface, (0, 0))
        saved_count = sum(successes)
        bar = pygame.Rect(0, height, width, 52)
        pygame.draw.rect(screen, (28, 31, 38), bar)
        label = (f"Scene {episode + 1}   Successful demos: {saved_count}/{args.target}   "
                 "WASD move dot   N new scene   Q save/quit")
        screen.blit(font.render(label, True, (245, 245, 245)), (12, height + 16))
        pygame.display.flip()
        clock.tick(args.fps)

    # Save an in-progress scene only if it has already reached the true goal.
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    episodes = []
    start = 0
    for end in episode_ends:
        if end > start:
            episodes.append((start, end))
        start = end
    obs_array = np.asarray(saved_obs, dtype=np.float32)
    act_array = np.asarray(saved_actions, dtype=np.float32)
    # Remove empty entries and store only confirmed successes.
    np.savez_compressed(out, observations=obs_array, actions=act_array,
                        episode_ends=np.asarray(episode_ends, dtype=np.int64),
                        successes=np.ones(len(episode_ends), dtype=bool))
    meta = {"environment": ENV_ID, "successful_episodes": int(len(episode_ends)),
            "actions": int(len(act_array)), "file": str(out)}
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    env.close()
    pygame.quit()
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="data/pusht_success_demos.npz")
    parser.add_argument("--seed", type=int, default=50000)
    parser.add_argument("--target", type=int, default=30)
    parser.add_argument("--action-step", type=float, default=0.05)
    parser.add_argument("--fps", type=int, default=20)
    main(parser.parse_args())
