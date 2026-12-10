"""Collect exhaustive two-stage PushT outcomes for N=1,2,4,8 analysis.

Skill A is one stochastic diffusion action chunk (default: 8 environment
actions). Skill B is a frozen-policy continuation from each A endpoint. Every
one of the eight A endpoints receives four independent B rollouts.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from pusht_action_steering import (
    ANGLE_TOLERANCE, GOAL_THICKNESS_FACTOR, POSITION_TOLERANCE,
    ENV_ID, make_pusht_env, mlp, pose_error,
)
from collect_oracle_pusht_demos import load_policy, propose


def critic_features(obs, env):
    st=env.unwrapped.observation_space.devectorize(obs);o={x.name:x for x in st}
    b,r,g=o['tblock'],o['robot'],o['goal_tblock']
    bx,by=st.get(b,'x'),st.get(b,'y');rx,ry=st.get(r,'x'),st.get(r,'y')
    gx,gy=st.get(g,'x'),st.get(g,'y');theta=st.get(b,'theta')
    c,s=np.cos(theta),np.sin(theta)
    def local(x,y):return np.array([c*x+s*y,-s*x+c*y])
    goal_rel=local(gx-bx,gy-by);robot_rel=local(rx-bx,ry-by)
    dtheta=np.arctan2(np.sin(st.get(g,'theta')-theta),np.cos(st.get(g,'theta')-theta))
    extra=np.array([*(goal_rel/5.),*(robot_rel/5.),np.sin(dtheta),np.cos(dtheta),
      st.get(b,'vx'),st.get(b,'vy'),st.get(b,'omega'),st.get(r,'vx'),st.get(r,'vy'),
      st.get(b,'width'),st.get(b,'length_horizontal'),st.get(b,'length_vertical')],dtype=np.float32)
    return np.concatenate([np.asarray(obs,dtype=np.float32),extra])


def is_success(term, info):
    # A Gym time-limit truncation is not task success.
    return bool(term or info.get('success',False))


def main(args):
    torch.set_num_threads(2);device=torch.device('cpu')
    config,denoise,obs_mean,obs_std,horizon,adim,betas,alpha,abar=load_policy(
        args.model,args.config,device)
    checkpoint=torch.load(args.model,map_location=device,weights_only=False)
    if 'success_critic' not in checkpoint or 'critic_mean' not in checkpoint:
        raise RuntimeError('Selected checkpoint does not contain the success head and relational critic features.')
    outdim=horizon*adim;critic_mean=checkpoint['critic_mean'];critic_std=checkpoint['critic_std']
    critic=mlp(len(critic_mean)+outdim,1).to(device);critic.load_state_dict(checkpoint['critic']);critic.eval()
    success_critic=mlp(len(critic_mean)+outdim,1).to(device);success_critic.load_state_dict(checkpoint['success_critic']);success_critic.eval()
    env=make_pusht_env();sim=make_pusht_env()
    low=np.asarray(env.action_space.low);high=np.asarray(env.action_space.high)
    def decode(z):return (low+(np.clip(z,-1,1)+1)*.5*(high-low)).astype(np.float64)
    def selector_scores(start_obs,candidates):
        ctx=((torch.as_tensor(critic_features(start_obs,env),dtype=torch.float32,device=device)-critic_mean)/critic_std)
        acts=torch.as_tensor(candidates.reshape(len(candidates),-1),dtype=torch.float32,device=device)
        ctx=ctx.repeat(len(candidates),1);pair=torch.cat([ctx,acts],1)
        with torch.no_grad():
            q=critic(pair).flatten();logit=success_critic(pair).flatten()
            q=(q-q.mean())/q.std(unbiased=False).clamp_min(.05)
            scores=logit+args.success_dense_weight*q
        return scores.cpu().numpy()

    first_rows=[];second_rows=[];summary_rows=[]
    for start_i in range(args.starts):
        seed=args.start_seed+start_i;torch.manual_seed(seed)
        start_obs,_=env.reset(seed=seed)
        candidates=propose(start_obs,args.first_samples,denoise,obs_mean,obs_std,
                           horizon,adim,betas,alpha,abar,device)
        learned=selector_scores(start_obs,candidates)
        per_start=[]
        for a_i,chunk_norm in enumerate(candidates):
            env.reset(seed=seed);env.unwrapped.set_state(start_obs.copy())
            obs=start_obs.copy();a_success=False;a_actions=[];a_done=False
            for z in chunk_norm.reshape(horizon,adim)[:args.first_execute_steps]:
                action=decode(z);a_actions.append(action.tolist())
                obs,_,term,trunc,info=env.step(action)
                a_success=is_success(term,info);a_done=bool(term or trunc)
                if a_done:break
            end_obs=obs.copy();end_error=pose_error(env,end_obs)
            # The hand-written comparator is a one-step goal-distance rule.
            rule_score=-end_error
            row={'start_id':start_i,'start_seed':seed,'sample_index':a_i,
                 'is_unsteered_sample':int(a_i==0),'start_observation_json':json.dumps(start_obs.tolist()),
                 'skill_a_actions_json':json.dumps(a_actions),'ending_observation_json':json.dumps(end_obs.tolist()),
                 'skill_a_success':int(a_success),'skill_a_final_pose_error':end_error,
                 'learned_selector_score':float(learned[a_i]),'hand_rule_score':float(rule_score)}
            first_rows.append(row)
            b_results=[]
            for b_i in range(args.second_repeats):
                b_seed=args.b_seed+start_i*args.first_samples*args.second_repeats+a_i*args.second_repeats+b_i
                torch.manual_seed(b_seed)
                sim.reset(seed=b_seed);sim.unwrapped.set_state(end_obs.copy())
                b_obs=end_obs.copy();b_done=False;b_success=False;b_actions=[];b_steps=0
                while not b_done and b_steps<args.second_skill_budget:
                    one=propose(b_obs,1,denoise,obs_mean,obs_std,horizon,adim,
                                betas,alpha,abar,device)[0].reshape(horizon,adim)
                    for z in one[:args.replan_execute_steps]:
                        action=decode(z);b_actions.append(action.tolist())
                        b_obs,_,term,trunc,info=sim.step(action);b_steps+=1
                        b_success=is_success(term,info);b_done=bool(term or trunc)
                        if b_done or b_steps>=args.second_skill_budget:break
                b_error=pose_error(sim,b_obs)
                b_row={'start_id':start_i,'start_seed':seed,'sample_index':a_i,'b_repeat':b_i,
                       'b_seed':b_seed,'learned_selector_score':float(learned[a_i]),
                       'hand_rule_score':float(rule_score),'skill_a_success':int(a_success),
                       'skill_b_success':int(b_success),'chain_success':int(b_success),
                       'skill_b_steps':b_steps,'skill_b_final_pose_error':b_error,
                       'skill_b_actions_json':json.dumps(b_actions),
                       'skill_b_final_observation_json':json.dumps(b_obs.tolist())}
                second_rows.append(b_row);b_results.append(b_success)
            per_start.append({'sample_index':a_i,'learned_score':float(learned[a_i]),
                              'rule_score':float(rule_score),'a_success':a_success,
                              'b_successes':b_results})
        # Preserve first-drawn order. For each N, selectors may only choose
        # among samples [0,N); the oracle uses all four downstream trials.
        by_idx=sorted(per_start,key=lambda x:x['sample_index'])
        for n in [1,2,4,8]:
            n=min(n,args.first_samples)
            pool=by_idx[:n]
            outcomes=np.asarray([x['b_successes'] for x in pool],dtype=float)
            p_success=outcomes.mean(axis=1)
            learned_i=int(np.argmax([x['learned_score'] for x in pool]))
            rule_i=int(np.argmax([x['rule_score'] for x in pool]))
            oracle_i=int(np.argmax(p_success))
            row={'start_id':start_i,'start_seed':seed,'N':n,
                 'unsteered_sample0_b_success_rate':float(p_success[0]),
                 'learned_selected_sample_index':pool[learned_i]['sample_index'],
                 'learned_selected_b_success_rate':float(p_success[learned_i]),
                 'hand_rule_selected_sample_index':pool[rule_i]['sample_index'],
                 'hand_rule_selected_b_success_rate':float(p_success[rule_i]),
                 'oracle_selected_sample_index':pool[oracle_i]['sample_index'],
                 'oracle_selected_b_success_rate':float(p_success[oracle_i]),
                 'oracle_coverage':int(bool(outcomes.any())),
                 'learned_score_sample0':pool[0]['learned_score'],
                 'hand_rule_score_sample0':pool[0]['rule_score']}
            summary_rows.append(row)
        if (start_i+1)%10==0 or start_i+1==args.starts:
            print(f'held-out starts {start_i+1}/{args.starts}; first-skill samples {len(first_rows)}; second-skill rollouts {len(second_rows)}',flush=True)

    env.close();sim.close();out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    def write_csv(name,rows):
        with (out/name).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    write_csv('first_skill_samples.csv',first_rows)
    write_csv('second_skill_rollouts.csv',second_rows)
    write_csv('per_start_summary.csv',summary_rows)
    # Aggregate rows are derived only from the saved per-start measurements.
    aggregate=[]
    for n in [1,2,4,8]:
        rows=[r for r in summary_rows if r['N']==n]
        for metric in ['unsteered_sample0_b_success_rate','learned_selected_b_success_rate',
                       'hand_rule_selected_b_success_rate','oracle_selected_b_success_rate','oracle_coverage']:
            values=np.asarray([r[metric] for r in rows],dtype=float)
            aggregate.append({'N':n,'metric':metric,'mean':float(np.mean([r[metric] for r in rows])),
                              'standard_error':float(np.std(values,ddof=1 if len(values)>1 else 0)/np.sqrt(len(values)))})
    write_csv('aggregate_summary.csv',aggregate)
    meta={'environment':ENV_ID,'model':args.model,'config':args.config,
          'held_out_start_states':args.starts,'start_seed_range':[args.start_seed,args.start_seed+args.starts-1],
          'first_skill':'one diffusion action chunk sampled from a frozen policy',
          'second_skill':'frozen diffusion policy continued closed-loop from every first-skill endpoint',
          'first_skill_samples_per_start':args.first_samples,'first_skill_actions_executed':args.first_execute_steps,
          'second_skill_repeats_per_endpoint':args.second_repeats,'second_skill_action_budget':args.second_skill_budget,
          'second_skill_replan_execute_steps':args.replan_execute_steps,
          'unsteered':'sample_index 0, first candidate drawn; draw order preserved',
          'learned_selector':'success-head logit + weighted standardized value-critic score',
          'hand_written_rule':'select endpoint with smallest T-to-goal pose error',
          'oracle':'among first N candidates, choose the one with the highest observed second-skill success fraction (four repeats)',
          'coverage':'at least one of the N candidates has at least one successful second-skill repeat',
          'success_definition':'environment termination or explicit success info; time-limit truncation is not success',
          'goal_thickness_factor':GOAL_THICKNESS_FACTOR,'position_tolerance_per_axis':POSITION_TOLERANCE,
          'angle_tolerance_degrees':float(np.rad2deg(ANGLE_TOLERANCE)),
          'files':{'first_skill_samples':'first_skill_samples.csv','second_skill_rollouts':'second_skill_rollouts.csv',
                   'per_start_summary':'per_start_summary.csv','aggregate_summary':'aggregate_summary.csv'}}
    (out/'experiment_config.json').write_text(json.dumps(meta,indent=2))
    print(json.dumps({'output':str(out.resolve()),'first_skill_rows':len(first_rows),
                      'second_skill_rows':len(second_rows),'summary_rows':len(summary_rows)},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--model',default='reslog/pusht_relative_success_critic/models.pt')
    p.add_argument('--config',default='reslog/pusht_relative_success_critic/config.json')
    p.add_argument('--output',default='reslog/pusht_two_skill_100')
    p.add_argument('--starts',type=int,default=100);p.add_argument('--start-seed',type=int,default=90000)
    p.add_argument('--b-seed',type=int,default=300000)
    p.add_argument('--first-samples',type=int,default=8);p.add_argument('--second-repeats',type=int,default=4)
    p.add_argument('--first-execute-steps',type=int,default=8)
    p.add_argument('--second-skill-budget',type=int,default=120)
    p.add_argument('--replan-execute-steps',type=int,default=2)
    p.add_argument('--success-dense-weight',type=float,default=.25)
    main(p.parse_args())
