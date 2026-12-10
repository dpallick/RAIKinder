"""Collect successful oracle-selected action rollouts from a trained PushT policy."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from pusht_action_steering import (
    ANGLE_TOLERANCE, GOAL_THICKNESS_FACTOR, POSITION_TOLERANCE,
    ENV_ID, make_pusht_env, mlp, pose_error,
)


def load_policy(model_path, config_path, device):
    config=json.loads(Path(config_path).read_text())
    checkpoint=torch.load(model_path,map_location=device,weights_only=False)
    horizon=int(checkpoint['action_horizon']);adim=int(checkpoint['action_dim'])
    mean=checkpoint['obs_mean'].to(device);std=checkpoint['obs_std'].to(device)
    outdim=horizon*adim
    denoise=mlp(mean.numel()+outdim+1,outdim).to(device)
    denoise.load_state_dict(checkpoint['diffusion']);denoise.eval()
    steps=int(config['diffusion_steps'])
    grid=torch.linspace(0,1,steps+1,device=device)
    cumulative=torch.cos((grid+.008)/1.008*torch.pi/2).square();cumulative=cumulative/cumulative[0]
    betas=(1-cumulative[1:]/cumulative[:-1]).clamp(.0001,.999)
    alpha=1-betas;abar=alpha.cumprod(0)
    return config,denoise,mean,std,horizon,adim,betas,alpha,abar


def propose(obs,count,denoise,mean,std,horizon,adim,betas,alpha,abar,device):
    outdim=horizon*adim
    ctx=((torch.as_tensor(obs,dtype=torch.float32,device=device)-mean)/std).repeat(count,1)
    z=torch.randn(count,outdim,device=device)
    with torch.no_grad():
        for t in reversed(range(len(betas))):
            eps=denoise(torch.cat([ctx,z,torch.full((count,1),t/max(1,len(betas)-1),device=device)],1))
            x0=((z-torch.sqrt(1-abar[t])*eps)/torch.sqrt(abar[t])).clamp(-1,1)
            previous=abar[t-1] if t else torch.tensor(1.,device=device)
            z=torch.sqrt(previous)*betas[t]/(1-abar[t])*x0+torch.sqrt(alpha[t])*(1-previous)/(1-abar[t])*z
            if t:z+=torch.sqrt(betas[t]*(1-previous)/(1-abar[t]))*torch.randn_like(z)
    return z.clamp(-1,1).cpu().numpy()


def main(args):
    torch.set_num_threads(2)
    device=torch.device('cpu')
    config,denoise,mean,std,horizon,adim,betas,alpha,abar=load_policy(args.model,args.config,device)
    env=make_pusht_env();sim=make_pusht_env()
    sim.reset(seed=args.seed)
    low=np.asarray(env.action_space.low);high=np.asarray(env.action_space.high)
    def decode(z):return (low+(np.clip(z,-1,1)+1)*.5*(high-low)).astype(np.float64)
    obs_rows=[];action_rows=[];ends=[];episode_successes=[];episode_metrics=[]
    for ep in range(args.episodes):
        seed=args.seed+ep
        torch.manual_seed(seed)
        obs,_=env.reset(seed=seed);done=False;steps=0;ep_obs=[];ep_actions=[]
        while not done and steps<args.episode_steps:
            candidates=propose(obs,args.candidates,denoise,mean,std,horizon,adim,betas,alpha,abar,device)
            scores=[]
            for candidate in candidates:
                # Restore the episode clock as well as the physical state for
                # every candidate rollout. set_state alone can retain a stale
                # time limit in KinDER/Pymunk.
                sim.reset()
                sim.unwrapped.set_state(obs.copy());sim_obs=obs;sim_done=False
                sim_success=False
                for action in candidate.reshape(horizon,adim):
                    sim_obs,_,term,trunc,info=sim.step(decode(action));sim_done=bool(term or trunc)
                    sim_success=bool(term or info.get('success',False))
                    if sim_done:break
                scores.append(pose_error(sim,sim_obs)-(args.success_bonus if sim_success else 0.))
            chosen=candidates[int(np.argmin(scores))].reshape(horizon,adim)
            for action in chosen[:args.execute_steps]:
                ep_obs.append(obs.copy());env_action=decode(action);ep_actions.append(env_action.astype(np.float32))
                obs,_,term,trunc,info=env.step(env_action);steps+=1;done=bool(term or trunc)
                if done or steps>=args.episode_steps:break
        success=bool(done and (term or info.get('success',False)))
        episode_metrics.append({'seed':seed,'success':success,'steps':steps,'final_pose_error':pose_error(env,obs)})
        obs_rows.extend(ep_obs);action_rows.extend(ep_actions);ends.append(len(action_rows))
        episode_successes.append(success)
        if (ep+1)%5==0 or ep+1==args.episodes:
            print(f"scenes {ep+1}/{args.episodes}; successes {sum(episode_successes)}/{ep+1}",flush=True)
    env.close();sim.close()
    out=Path(args.output);out.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out,observations=np.asarray(obs_rows,dtype=np.float32),
        actions=np.asarray(action_rows,dtype=np.float32),episode_ends=np.asarray(ends,dtype=np.int64),
        successes=np.asarray(episode_successes,dtype=bool))
    summary={'environment':ENV_ID,'policy_checkpoint':args.model,'scenes':args.episodes,
        'successful_episodes':int(sum(episode_successes)),'saved_episodes':len(ends),'saved_actions':len(action_rows),
        'candidates':args.candidates,'action_horizon':horizon,'execute_steps':args.execute_steps,
        'position_tolerance':POSITION_TOLERANCE,'angle_tolerance_degrees':float(np.rad2deg(ANGLE_TOLERANCE)),
        'goal_thickness_factor':GOAL_THICKNESS_FACTOR,'episode_metrics':episode_metrics}
    out.with_suffix('.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps({k:v for k,v in summary.items() if k!='episode_metrics'},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--model',default='reslog/pusht_oracle_distilled_v2/models.pt')
    p.add_argument('--config',default='reslog/pusht_oracle_distilled_v2/config.json')
    p.add_argument('--output',default='data/pusht_oracle_demos.npz')
    p.add_argument('--episodes',type=int,default=40)
    p.add_argument('--seed',type=int,default=60000)
    p.add_argument('--episode-steps',type=int,default=300)
    p.add_argument('--candidates',type=int,default=32)
    p.add_argument('--execute-steps',type=int,default=2)
    p.add_argument('--success-bonus',type=float,default=100.)
    main(p.parse_args())
