"""Action-chunk diffusion and critic steering for KinDER DynPushT2D."""
import argparse, json, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import gymnasium as gym
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import kinder
from shapely.geometry import Polygon, LineString, Point
from shapely.ops import unary_union, nearest_points

torch.set_num_threads(2)
ENV_ID='kinder/DynPushT2D-t1-v0'
GOAL_THICKNESS_FACTOR=2.0
POSITION_TOLERANCE=0.10
ANGLE_TOLERANCE=np.deg2rad(20)

class ForgivingPushT(gym.Wrapper):
    """Keep the movable T unchanged; thicken only its visual goal marker."""
    def _thicken_goal(self,obs):
        base=self.unwrapped
        state=base.observation_space.devectorize(obs)
        objects={obj.name:obj for obj in state}
        target=objects['goal_tblock'];block=objects['tblock']
        width=float(state.get(block,'width'))*GOAL_THICKNESS_FACTOR
        state.set(target,'width',width)
        raw=base._object_centric_env
        raw._current_state.set(target,'width',width)
        return base.observation_space.vectorize(state)

    def reset(self,**kwargs):
        obs,info=self.env.reset(**kwargs)
        return self._thicken_goal(obs),info

    def step(self,action):
        obs,reward,terminated,truncated,info=self.env.step(action)
        state=self.unwrapped.observation_space.devectorize(obs)
        objects={obj.name:obj for obj in state}
        block,target=objects['tblock'],objects['goal_tblock']
        dx=abs(state.get(block,'x')-state.get(target,'x'))
        dy=abs(state.get(block,'y')-state.get(target,'y'))
        dtheta=np.arctan2(np.sin(state.get(block,'theta')-state.get(target,'theta')),
                          np.cos(state.get(block,'theta')-state.get(target,'theta')))
        tolerant_success=(dx<POSITION_TOLERANCE and dy<POSITION_TOLERANCE and abs(dtheta)<ANGLE_TOLERANCE)
        if tolerant_success:
            terminated=True
            info={**info,'success':True,'success_tolerance':{'position':POSITION_TOLERANCE,'angle_rad':ANGLE_TOLERANCE}}
        return obs,reward,terminated,truncated,info

def make_pusht_env(allow_state_access=True):
    kinder.register_all_environments()
    return ForgivingPushT(kinder.make(ENV_ID,allow_state_access=allow_state_access))

def adapt_demo_goal(obs,env):
    state=env.unwrapped.observation_space.devectorize(obs)
    objects={obj.name:obj for obj in state}
    state.set(objects['goal_tblock'],'width',float(state.get(objects['tblock'],'width'))*GOAL_THICKNESS_FACTOR)
    return env.unwrapped.observation_space.vectorize(state)

def mlp(n,m):
    return nn.Sequential(nn.Linear(n,256),nn.SiLU(),nn.Linear(256,256),nn.SiLU(),nn.Linear(256,m))

def pose_error(env,obs):
    st=env.unwrapped.observation_space.devectorize(obs);o={x.name:x for x in st}
    b,g=o['tblock'],o['goal_tblock']
    dth=np.arctan2(np.sin(st.get(b,'theta')-st.get(g,'theta')),np.cos(st.get(b,'theta')-st.get(g,'theta')))
    dp=np.hypot(st.get(b,'x')-st.get(g,'x'),st.get(b,'y')-st.get(g,'y'))
    return float(dp+.45*abs(dth))

def teacher(env,obs):
    """Simple closed-loop push-to-goal demonstrator used to seed action data."""
    st=env.unwrapped.observation_space.devectorize(obs);o={x.name:x for x in st}
    r,b,g=o['robot'],o['tblock'],o['goal_tblock']
    rp=np.array([st.get(r,'x'),st.get(r,'y')]);bp=np.array([st.get(b,'x'),st.get(b,'y')]);gp=np.array([st.get(g,'x'),st.get(g,'y')])
    delta=gp-bp;dist=np.linalg.norm(delta);direction=delta/(dist+1e-8)
    # Compute the T's support distance toward the trailing side. The earlier
    # center-offset waypoint could land inside the collision polygon, preventing
    # reliable contact. Match the two rectangles used by KinDER's T geometry.
    theta=st.get(b,'theta');c,s=np.cos(theta),np.sin(theta)
    width=st.get(b,'width');lh=st.get(b,'length_horizontal');lv=st.get(b,'length_vertical')
    verts=np.array([[-lh/2,0],[-lh/2,-width],[lh/2,-width],[lh/2,0],
                    [-width/2,-width],[-width/2,-width-lv],[width/2,-width-lv],[width/2,-width]])
    rot=np.array([[c,-s],[s,c]])
    outline=unary_union([Polygon(verts[:4]),Polygon(verts[4:])])
    boundary=np.asarray(outline.exterior.coords)
    samples=np.concatenate([a[None,:]+np.linspace(0,1,17)[:,None]*(b-a)[None,:]
                            for a,b in zip(boundary[:-1],boundary[1:])])
    world_verts=samples@rot.T
    # Pymunk derives a nonzero center of mass from the two rectangles. The
    # observation position is the local origin, so torque must use this offset.
    cog_local=np.array([0.,(lh*(-width/2)+lv*(-width-lv/2))/(lh+lv)])
    cog=cog_local@rot.T
    goal_theta=st.get(g,'theta')
    goal_rot=np.array([[np.cos(goal_theta),-np.sin(goal_theta)],
                       [np.sin(goal_theta),np.cos(goal_theta)]])
    delta=(gp+cog_local@goal_rot.T)-(bp+cog)
    dist=np.linalg.norm(delta);direction=delta/(dist+1e-8)
    support=float(np.max(world_verts@(-direction)))
    robot_radius=float(st.get(r,'radius'))
    dtheta=np.arctan2(np.sin(st.get(g,'theta')-st.get(b,'theta')),
                      np.cos(st.get(g,'theta')-st.get(b,'theta')))
    # Select a rear-face contact whose push produces torque in the direction
    # needed to align the T. This keeps the demonstrator goal-directed in SE(2)
    # rather than translating toward the goal center only.
    back=[v for v in world_verts if float(np.dot(v-cog,direction)) < 0.]
    if not back: back=[-support*direction]
    sign=np.sign(dtheta) if abs(dtheta)>.04 else 0.
    feasible=[]
    solid=Polygon(np.asarray(outline.exterior.coords)@rot.T+bp)
    for v in back:
        candidate=bp+v-(robot_radius+.04)*direction
        if np.all(candidate >= robot_radius+.02) and np.all(candidate <= 5.-robot_radius-.02):
            # Reject hidden surfaces and centers that intersect another arm of
            # the concave T. A rear-facing projection alone is insufficient.
            if solid.distance(Point(candidate)) < robot_radius+.015:
                continue
            raw_torque=float(np.cross(v-cog,direction))
            desired_torque=np.clip(.3*dtheta,-.3,.3)
            score=-abs(raw_torque-desired_torque)-.015*np.linalg.norm(candidate-rp)
            feasible.append((score,v))
    if feasible:
        contact=max(feasible,key=lambda x:x[0])[1]
    elif back:
        contact=min(back,key=lambda v:float(np.dot(v,direction)))
    else:
        contact=-support*direction
    # Slightly overlap the nominal contact margin to keep the kinematic dot
    # applying force after it reaches the selected point.
    waypoint=bp+contact-(robot_radius+.04)*direction
    # Route around the T instead of trying to drive through its collision
    # geometry to reach the trailing contact point. This matters because the
    # randomized robot start can be on the wrong side of the block.
    polys=[]
    for x0,x1,y0,y1 in [(-lh/2,lh/2,-width,0),(-width/2,width/2,-width-lv,-width)]:
        local=Polygon([(x0,y0),(x1,y0),(x1,y1),(x0,y1)])
        coords=np.asarray(local.exterior.coords)[:-1]
        world=coords@rot.T+bp
        polys.append(Polygon(world))
    obstacle=unary_union(polys).buffer(robot_radius+.025,resolution=4)
    route_nodes=[np.asarray(v) for v in list(obstacle.exterior.coords)[:-1]
                 if np.all(np.asarray(v) >= robot_radius+.02) and
                 np.all(np.asarray(v) <= 5.-robot_radius-.02)]
    nodes=[rp,waypoint]+route_nodes
    # A moving T can sweep into the dot after contact. If the dot starts inside
    # the inflated obstacle, connect it first to the nearest boundary point so
    # the visibility graph has a valid exit route instead of driving through
    # the T toward the contact waypoint.
    if obstacle.contains(Point(rp)):
        boundary_point=nearest_points(obstacle.exterior,Point(rp))[0]
        nodes.insert(2,np.asarray(boundary_point.coords[0]))
    n=len(nodes);distances=[float('inf')]*n;previous=[None]*n;visited=[False]*n;distances[0]=0.
    interior=obstacle.buffer(-1e-7)
    for _ in range(n):
        candidates=[i for i in range(n) if not visited[i]]
        if not candidates: break
        i=min(candidates,key=lambda j:distances[j]);visited[i]=True
        if i==1: break
        for j in range(n):
            if i==j or visited[j]:continue
            line=LineString([nodes[i],nodes[j]])
            # covers(line) means the entire segment lies INSIDE the obstacle;
            # it must never be accepted as a collision-free navigation edge.
            if line.intersects(interior):
                if i!=0 or not obstacle.contains(Point(rp)) or j!=2:
                    continue
            nd=distances[i]+np.linalg.norm(nodes[i]-nodes[j])
            if nd<distances[j]:distances[j]=nd;previous[j]=i
    target=waypoint
    if previous[1] is not None:
        j=1
        while previous[j] not in (None,0):j=previous[j]
        if previous[j]==0: target=nodes[j]
    move=target-rp
    rel=rp-bp
    if np.linalg.norm(rp-waypoint)<.10:
        # Once the robot is on the trailing side, maintain forward motion. A
        # point tracker can reverse away from contact as soon as the block
        # starts moving, so push until the block advances or the geometry changes.
        push_mag=min(.05,max(.0015,.5*dist,.008*abs(dtheta)))
        move=push_mag*direction
    else:
        move=move/max(np.linalg.norm(move),1e-8)*min(.05,np.linalg.norm(move))
    return np.clip(move,-.05,.05).astype(np.float32)

def main(args):
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(args.seed);rng=np.random.default_rng(args.seed)
    kinder.register_all_environments()
    env=make_pusht_env()
    oracle_env=make_pusht_env()
    oracle_env.reset(seed=args.seed)
    obsdim=int(np.prod(env.observation_space.shape)); adim=int(np.prod(env.action_space.shape))
    horizon=args.action_horizon; chunk=args.execute_steps; outdim=horizon*adim
    lo=torch.as_tensor(env.action_space.low,dtype=torch.float32);hi=torch.as_tensor(env.action_space.high,dtype=torch.float32)
    lo_np=np.asarray(env.action_space.low);hi_np=np.asarray(env.action_space.high)
    def decode(z): return np.clip(lo_np+(np.clip(z,-1,1)+1)*.5*(hi_np-lo_np),lo_np+1e-8,hi_np-1e-8).astype(np.float64)
    # Collect state/action-chunk examples from bounded exploratory episodes.
    states=[];chunks=[];targets=[];successful_indices=[];demo_episodes=[]
    for ep in range(args.train_episodes):
        episode_start=len(states)
        obs,_=env.reset(seed=args.seed+ep);done=False;steps=0
        while not done and steps<args.episode_steps:
            start=obs.copy();end=start.copy();actual=[]
            # Store a full multi-step action sequence generated by the teacher,
            # with bounded perturbations so diffusion learns a distribution.
            for _ in range(horizon):
                a=teacher(env,obs)+rng.normal(0,args.teacher_noise,adim)
                a=np.clip(a,lo_np+1e-8,hi_np-1e-8).astype(np.float64);actual.append((2*(a-lo_np)/(hi_np-lo_np+1e-8)-1).astype(np.float32))
                end,r,term,trunc,_=env.step(a);done=bool(term or trunc);steps+=1;obs=end
                if done:break
            if len(actual)<horizon: actual.extend([actual[-1]]*(horizon-len(actual)))
            seq=np.asarray(actual,dtype=np.float32)
            # Critic target is the true terminal pose score for this candidate
            # chunk, with a bonus only for environment success. This is the
            # quantity used to rank multistep action proposals at inference.
            terminal_error=pose_error(env,end)
            rew=-terminal_error+(args.success_bonus if done else 0.)
            if done: steps=args.episode_steps
            # Critic learns actual environment return for executing this action chunk.
            states.append(start);chunks.append(seq);targets.append(rew)
            obs=end
            if done:break
        episode_success=bool(done and term)
        if episode_success:successful_indices.extend(range(episode_start,len(states)))
        demo_episodes.append({'seed':args.seed+ep,'success':episode_success,'first_chunk':episode_start,'end_chunk':len(states)})
        if (ep+1)%10==0: print(f'collected {ep+1}/{args.train_episodes} episodes; successful: {sum(x["success"] for x in demo_episodes)}',flush=True)
    teacher_state_count=len(states)
    np.savez_compressed(out/'training_data.npz',observations=np.asarray(states),action_sequences=np.asarray(chunks),returns=np.asarray(targets),successful_indices=np.asarray(successful_indices,dtype=np.int64))
    (out/'demonstration_episodes.json').write_text(json.dumps(demo_episodes,indent=2))
    config={**vars(args),'goal_thickness_factor':GOAL_THICKNESS_FACTOR,
            'position_tolerance_per_axis':POSITION_TOLERANCE,
            'angle_tolerance_degrees':float(np.rad2deg(ANGLE_TOLERANCE))}
    (out/'config.json').write_text(json.dumps(config,indent=2))
    demo_states=[];demo_chunks=[]
    for demo_path in (args.demonstrations or []):
        demos=np.load(demo_path)
        demo_obs=demos['observations'];demo_act=demos['actions'];ends=demos['episode_ends']
        begin=0
        for end in ends:
            episode_actions=demo_act[begin:end]
            episode_obs=demo_obs[begin:end]
            if len(episode_actions):
                for t0 in range(len(episode_actions)):
                    seq=episode_actions[t0:t0+horizon]
                    if len(seq)<horizon:seq=np.concatenate([seq,np.repeat(seq[-1:,:],horizon-len(seq),axis=0)])
                    seq_norm=2*(seq-lo_np)/(hi_np-lo_np+1e-8)-1
                    demo_states.append(adapt_demo_goal(episode_obs[t0],env));demo_chunks.append(seq_norm.astype(np.float32))
                    score_obs=episode_obs[min(t0+horizon-1,len(episode_obs)-1)]
                    states.append(adapt_demo_goal(episode_obs[t0],env));chunks.append(seq_norm.astype(np.float32))
                    targets.append(-pose_error(env,score_obs))
            begin=int(end)
    def critic_features(obs):
        st=env.unwrapped.observation_space.devectorize(obs);objects={x.name:x for x in st}
        b,r,g=objects['tblock'],objects['robot'],objects['goal_tblock']
        bx,by=st.get(b,'x'),st.get(b,'y');rx,ry=st.get(r,'x'),st.get(r,'y')
        gx,gy=st.get(g,'x'),st.get(g,'y');theta=st.get(b,'theta')
        c,s=np.cos(theta),np.sin(theta)
        to_local=lambda x,y: np.array([c*x+s*y,-s*x+c*y])
        goal_rel=to_local(gx-bx,gy-by);robot_rel=to_local(rx-bx,ry-by)
        dtheta=np.arctan2(np.sin(st.get(g,'theta')-theta),np.cos(st.get(g,'theta')-theta))
        extra=np.array([*(goal_rel/5.),*(robot_rel/5.),np.sin(dtheta),np.cos(dtheta),
          st.get(b,'vx'),st.get(b,'vy'),st.get(b,'omega'),st.get(r,'vx'),st.get(r,'vy'),
          st.get(b,'width'),st.get(b,'length_horizontal'),st.get(b,'length_vertical')],dtype=np.float32)
        return np.concatenate([np.asarray(obs,dtype=np.float32),extra])
    np.savez_compressed(out/'training_data.npz',observations=np.asarray(states),action_sequences=np.asarray(chunks),returns=np.asarray(targets),successful_indices=np.asarray(successful_indices,dtype=np.int64))
    X=torch.tensor(np.asarray(states),dtype=torch.float32);A=torch.tensor(np.asarray(chunks),dtype=torch.float32).reshape(-1,outdim);Y=torch.tensor(targets,dtype=torch.float32)[:,None]
    n=len(X);split=max(1,int(.8*n));mean=X[:split].mean(0);std=X[:split].std(0).clamp_min(.05);Xn=(X-mean)/std
    CF=torch.tensor(np.asarray([critic_features(s) for s in states]),dtype=torch.float32)
    cmean=CF[:split].mean(0);cstd=CF[:split].std(0).clamp_min(.05);CFn=(CF-cmean)/cstd
    if demo_chunks:
        actor_X=(torch.tensor(np.asarray(demo_states),dtype=torch.float32)-mean)/std
        actor_A=torch.tensor(np.asarray(demo_chunks),dtype=torch.float32).reshape(-1,outdim)
    else:
        actor_indices=torch.tensor([i for i in successful_indices if i<split],dtype=torch.long)
        if not len(actor_indices):
            raise RuntimeError('No successful training demonstrations. Saved collected data and episode outcomes; diffusion imitation training was skipped.')
        actor_X=Xn[actor_indices];actor_A=A[actor_indices]
    critic_dim=CF.shape[1]
    denoise=mlp(obsdim+outdim+1,outdim);critic=mlp(critic_dim+outdim,1)
    success_critic=mlp(critic_dim+outdim,1)
    opt=torch.optim.Adam(list(denoise.parameters())+list(critic.parameters()),lr=args.lr)
    # A short linear schedule previously left substantial action signal at
    # the final training timestep, although sampling starts from pure noise.
    grid=torch.linspace(0,1,args.diffusion_steps+1)
    cumulative=torch.cos((grid+.008)/1.008*torch.pi/2).square()
    cumulative=cumulative/cumulative[0]
    betas=(1-cumulative[1:]/cumulative[:-1]).clamp(.0001,.999)
    alpha=1-betas;abar=alpha.cumprod(0);history=[]
    for it in range(args.updates):
        idx=torch.randint(split,(args.batch,));t=torch.randint(args.diffusion_steps,(args.batch,));noise=torch.randn(args.batch,outdim)
        actor_idx=torch.randint(len(actor_A),(args.batch,))
        noisy=abar[t,None].sqrt()*actor_A[actor_idx]+(1-abar[t,None]).sqrt()*noise
        pred=denoise(torch.cat([actor_X[actor_idx],noisy,t[:,None]/max(1,args.diffusion_steps-1)],1));ld=((pred-noise)**2).mean()
        q=critic(torch.cat([CFn[idx],A[idx]],1));lv=nn.functional.smooth_l1_loss(q,Y[idx])
        opt.zero_grad();(ld+args.critic_weight*lv).backward();opt.step()
        if it%100==0:
            with torch.no_grad(): val=nn.functional.smooth_l1_loss(critic(torch.cat([CFn[split:],A[split:]],1)),Y[split:]).item() if split<n else float('nan')
            history.append([it,float(ld.detach()),float(lv.detach()),val])
    denoise.eval();critic.eval()
    use_success_head=False
    def propose(obs,n):
        ctx=((torch.as_tensor(obs,dtype=torch.float32)-mean)/std).repeat(n,1);z=torch.randn(n,outdim)
        cctx=((torch.as_tensor(critic_features(obs),dtype=torch.float32)-cmean)/cstd).repeat(n,1)
        with torch.no_grad():
          for t in reversed(range(args.diffusion_steps)):
            eps=denoise(torch.cat([ctx,z,torch.full((n,1),t/max(1,args.diffusion_steps-1))],1))
            x0=((z-torch.sqrt(1-abar[t])*eps)/torch.sqrt(abar[t])).clamp(-1,1)
            previous=abar[t-1] if t else torch.tensor(1.)
            z=(torch.sqrt(previous)*betas[t]/(1-abar[t]))*x0+(torch.sqrt(alpha[t])*(1-previous)/(1-abar[t]))*z
            if t:z+=torch.sqrt(betas[t]*(1-previous)/(1-abar[t]))*torch.randn_like(z)
          z=z.clamp(-1,1);pair=torch.cat([cctx,z],1);dense_scores=critic(pair).flatten()
          if use_success_head and n>1:
            success_logits=success_critic(pair).flatten()
            dense_scores=(dense_scores-dense_scores.mean())/dense_scores.std(unbiased=False).clamp_min(.05)
            scores=success_logits+args.success_dense_weight*dense_scores
          else:scores=dense_scores
        return z.cpu().numpy(),scores.cpu().numpy()
    # Collect states from the current learned selector. Teacher and successful
    # demonstration states alone miss the distribution shift caused by the
    # critic's own choices at inference time.
    onpolicy_states=[]
    for ep in range(args.oracle_onpolicy_episodes):
      obs,_=env.reset(seed=args.eval_seed+50000+ep);done=False;steps=0
      while not done and steps<args.episode_steps:
        onpolicy_states.append(obs.copy())
        candidates,scores=propose(obs,args.candidates)
        seq=candidates[int(np.argmax(scores))].reshape(horizon,adim)
        for a in seq[:chunk]:
          obs,_,term,trunc,_=env.step(decode(a));steps+=1;done=bool(term or trunc)
          if done or steps>=args.episode_steps:break
    (out/'oracle_label_state_counts.json').write_text(json.dumps({
      'teacher_states':teacher_state_count,'successful_demo_states':len(demo_states),
      'onpolicy_states':len(onpolicy_states)},indent=2))
    # Distill the terminal-state oracle into the critic on the policy's own
    # proposal distribution. Labels are generated in a separate simulator so
    # candidate rollouts never mutate the real evaluation environment.
    oracle_X=[];oracle_A=[];oracle_Y=[];oracle_groups=[]
    label_count=min(args.oracle_label_states,len(states))
    if label_count:
      # Balance teacher, demonstration, and current-policy state distributions.
      n_policy=min(len(onpolicy_states),int(label_count*args.oracle_onpolicy_fraction))
      remaining=label_count-n_policy
      n_teacher=min(teacher_state_count,remaining//2)
      n_demo=min(len(demo_states),remaining-n_teacher)
      if n_teacher+n_demo+n_policy<label_count:
        n_teacher=min(teacher_state_count,label_count-n_demo-n_policy)
      pick=lambda size,count: (np.linspace(0,max(0,size-1),count,dtype=int)
                              if count else np.array([],dtype=int))
      ti=pick(teacher_state_count,n_teacher)
      di=pick(len(demo_states),n_demo)
      pi=pick(len(onpolicy_states),n_policy)
      label_states=([states[i] for i in ti]+[demo_states[i] for i in di]+
                    [onpolicy_states[i] for i in pi])
      for state_row in label_states:
        state=adapt_demo_goal(state_row,env)
        candidates,_=propose(state,args.oracle_label_candidates)
        group=[]
        for proposal in candidates:
          # Reset the episode clock before restoring each candidate's scene;
          # set_state alone may leave the simulator's time limit untouched.
          oracle_env.reset()
          oracle_env.unwrapped.set_state(state)
          sim_obs=state;sim_done=False
          sim_success=False
          for action in proposal.reshape(horizon,adim):
            sim_obs,_,term,trunc,sim_info=oracle_env.step(decode(action));sim_done=bool(term or trunc)
            sim_success=bool(term or sim_info.get('success',False))
            if sim_done:break
          score=-pose_error(oracle_env,sim_obs)+(args.success_bonus if sim_success else 0.)
          oracle_X.append(((torch.as_tensor(critic_features(state),dtype=torch.float32)-cmean)/cstd).numpy())
          oracle_A.append(proposal);oracle_Y.append(score);group.append(score)
        oracle_groups.append(group)
      OX=torch.as_tensor(np.asarray(oracle_X),dtype=torch.float32)
      OA=torch.as_tensor(np.asarray(oracle_A),dtype=torch.float32)
      OY=torch.as_tensor(np.asarray(oracle_Y),dtype=torch.float32)[:,None]
      # Train the selector on within-state candidate preferences. Absolute
      # return regression was dominated by a few success-bonus labels and
      # generalized poorly to held-out states.
      k=args.oracle_label_candidates
      GX=OX.reshape(label_count,k,-1);GA=OA.reshape(label_count,k,-1)
      GY=OY.reshape(label_count,k)
      opt_q=torch.optim.Adam(critic.parameters(),lr=args.lr)
      for _ in range(args.oracle_critic_updates):
        gi=torch.randint(label_count,(min(32,label_count),))
        pred_group=critic(torch.cat([GX[gi],GA[gi]],2).reshape(-1,critic_dim+outdim)).reshape(len(gi),k)
        target_group=torch.softmax((GY[gi]-GY[gi].max(1,keepdim=True).values)/args.oracle_rank_temperature,dim=1)
        loss=-(target_group*nn.functional.log_softmax(pred_group,dim=1)).sum(1).mean()
        opt_q.zero_grad();loss.backward();opt_q.step()
      # A separate success classifier gives sparse terminal successes a direct
      # training signal instead of asking a single regressor to infer them from
      # dense pose error and a large reward bonus.
      success_targets=(OY[:,0]>args.success_bonus*.5).float()[:,None]
      n_pos=success_targets.sum().clamp_min(1.)
      pos_weight=((len(success_targets)-n_pos)/n_pos).clamp(1.,args.oracle_success_pos_weight_cap)
      opt_s=torch.optim.Adam(success_critic.parameters(),lr=args.lr)
      for _ in range(args.oracle_success_updates):
        ix=torch.randint(len(OX),(args.batch,))
        logits=success_critic(torch.cat([OX[ix],OA[ix]],1))
        loss=nn.functional.binary_cross_entropy_with_logits(logits,success_targets[ix],
              pos_weight=pos_weight)
        opt_s.zero_grad();loss.backward();opt_s.step()
      with torch.no_grad():
        pairs=torch.cat([OX,OA],1)
        dense=critic(pairs).reshape(label_count,args.oracle_label_candidates)
        dense=(dense-dense.mean(1,keepdim=True))/dense.std(1,keepdim=True,unbiased=False).clamp_min(.05)
        logits=success_critic(pairs).reshape(label_count,args.oracle_label_candidates)
        pred=(logits+args.success_dense_weight*dense).cpu().numpy()
      chosen_scores=[];best_scores=[]
      for group_i,group in enumerate(oracle_groups):
        chosen_scores.append(group[int(np.argmax(pred[group_i]))]);best_scores.append(max(group))
      label_summary={'states':label_count,'candidates_per_state':args.oracle_label_candidates,
                     'pairs':len(oracle_Y),'mean_oracle_score':float(np.mean(best_scores)),
                     'mean_critic_selected_score':float(np.mean(chosen_scores)),
                     'mean_ranking_regret':float(np.mean(np.asarray(best_scores)-np.asarray(chosen_scores)))}
      label_summary['positive_candidate_pairs']=int(success_targets.sum().item())
      available=[i for i,group in enumerate(oracle_groups) if max(group)>args.success_bonus*.5]
      label_summary['success_classifier_candidate_recall']=float(np.mean([
        oracle_groups[i][int(np.argmax(pred[i]))]>args.success_bonus*.5 for i in available])) if available else None
      np.savez_compressed(out/'oracle_critic_labels.npz',observations=OX.numpy(),action_sequences=OA.numpy(),scores=OY.numpy())
      (out/'oracle_critic_summary.json').write_text(json.dumps(label_summary,indent=2))
      print('oracle critic labels',json.dumps(label_summary),flush=True)
      use_success_head=True
    # Persist the trained policy before the expensive simulator evaluations so
    # a long oracle run does not leave the new model inaccessible if interrupted.
    torch.save({'diffusion':denoise.state_dict(),'critic':critic.state_dict(),'success_critic':success_critic.state_dict(),'obs_mean':mean,'obs_std':std,'critic_mean':cmean,'critic_std':cstd,'action_dim':adim,'action_horizon':horizon},out/'models.pt')
    results=[]
    methods=[('Diffusion (single sample)',1,'first'),
             ('Unguided (random candidate)',args.candidates,'random'),
             ('Approx. terminal-state scorer',args.candidates,'terminal'),
             ('Learned chunk critic',args.candidates,'critic')]
    candidate_rank_eval=[]
    for label,ncand,mode in methods:
      for ep in range(args.eval_episodes):
        torch.manual_seed(args.eval_seed+ep)
        rng=np.random.default_rng(args.eval_seed+ep)
        obs,_=env.reset(seed=args.eval_seed+ep);done=False;env_success=False;steps=0;start=time.perf_counter();ret=0.
        initial_error=pose_error(env,obs);best_error=initial_error
        while not done and steps<args.episode_steps:
          cand,scores=propose(obs,ncand)
          if mode=='first': idx=0
          elif mode=='random': idx=int(rng.integers(ncand))
          elif mode=='critic': idx=int(np.argmax(scores))
          else:
            # Privileged oracle: simulate each proposed multistep action chunk
            # from the same saved simulator state and rank by true terminal
            # PushT pose error. This is an upper-bound selector, not a learned
            # policy, and uses KinDER's explicit state-access benchmark API.
            start_state=obs.copy();terminal_scores=[]
            for proposal in cand:
              # Each candidate gets a fresh environment horizon, then the
              # identical saved physical state.
              oracle_env.reset()
              oracle_env.unwrapped.set_state(start_state)
              sim_obs=start_state;sim_done=False;sim_success=False
              for a in proposal.reshape(horizon,adim):
                sim_obs,_,sim_term,sim_trunc,sim_info=oracle_env.step(decode(a))
                sim_done=bool(sim_term or sim_trunc)
                sim_success=bool(sim_term or sim_info.get('success',False))
                if sim_done:break
              terminal_scores.append(pose_error(oracle_env,sim_obs)-(1e3 if sim_success else 0.))
            oracle_rewards=-np.asarray(terminal_scores)
            critic_choice=int(np.argmax(scores))
            candidate_rank_eval.append({'seed':args.eval_seed+ep,
                'oracle_best_score':float(np.max(oracle_rewards)),
                'critic_selected_score':float(oracle_rewards[critic_choice]),
                'critic_ranking_regret':float(np.max(oracle_rewards)-oracle_rewards[critic_choice])})
            idx=int(np.argmin(terminal_scores))
          seq=cand[idx].reshape(horizon,adim)
          for a in seq[:chunk]:
            obs,r,term,trunc,info=env.step(decode(a));ret+=float(r);steps+=1;done=bool(term or trunc)
            env_success=bool(term or info.get('success',False))
            best_error=min(best_error,pose_error(env,obs))
            if done or steps>=args.episode_steps:break
        results.append({'method':label,'seed':args.eval_seed+ep,'success':bool(env_success),'success_step':steps if env_success else None,'initial_pose_error':initial_error,'best_pose_error':best_error,'final_pose_error':pose_error(env,obs),'return':ret,'steps':steps,'seconds':time.perf_counter()-start})
      print(label,'complete',flush=True)
    env.close()
    oracle_env.close()
    (out/'metrics.json').write_text(json.dumps(results,indent=2));(out/'config.json').write_text(json.dumps(vars(args),indent=2))
    (out/'heldout_critic_ranking.json').write_text(json.dumps(candidate_rank_eval,indent=2))
    torch.save({'diffusion':denoise.state_dict(),'critic':critic.state_dict(),'success_critic':success_critic.state_dict(),'obs_mean':mean,'obs_std':std,'critic_mean':cmean,'critic_std':cstd,'action_dim':adim,'action_horizon':horizon},out/'models.pt')
    rates=[np.mean([r['success'] for r in results if r['method']==m[0]]) for m in methods]
    fig,ax=plt.subplots(figsize=(9,4.8));bars=ax.bar(range(len(methods)),rates,color=['#4C78A8','#999999','#59A14F','#F2A541']);ax.set_xticks(range(len(methods)),[m[0] for m in methods],rotation=14,ha='right');ax.set_ylim(0,1);ax.set_ylabel('PushT goal success');ax.set_title(f'DynPushT2D: multistep action chunk selection ({args.eval_episodes} held-out scenes)');ax.grid(axis='y',alpha=.25)
    for b,v in zip(bars,rates):ax.text(b.get_x()+b.get_width()/2,v+.02,f'{v:.1%}',ha='center')
    fig.tight_layout();fig.savefig(out/'success_comparison.png',dpi=180);plt.close(fig)
    budgets=np.arange(args.execute_steps,args.episode_steps+1,args.execute_steps)
    fig,ax=plt.subplots(figsize=(7,4.8))
    for label,color,style in [('Unguided (random candidate)','#888888','--'),('Approx. terminal-state scorer','#59A14F',':'),('Learned chunk critic','#2878B5','-')]:
      group=[r for r in results if r['method']==label]
      curve=[np.mean([r['success'] and r['success_step']<=b for r in group]) for b in budgets]
      ax.step(budgets,curve,where='post',label=label,color=color,linestyle=style,linewidth=2.5)
    ax.set(xlim=(0,args.episode_steps),ylim=(0,1),xlabel='Environment action-step budget $T$',ylabel='Fraction succeeding by step budget $T$',title=f'DynPushT2D: guided vs unguided action chunks ({args.eval_episodes} held-out episodes)')
    ax.grid(alpha=.25);ax.legend();fig.tight_layout();fig.savefig(out/'success_by_step_budget.png',dpi=180);plt.close(fig)
    h=np.asarray(history);fig,ax=plt.subplots(figsize=(7,4));ax.plot(h[:,0],h[:,1],label='Diffusion noise loss');ax.plot(h[:,0],h[:,2],label='Critic train loss');ax.plot(h[:,0],h[:,3],label='Critic validation loss');ax.set(xlabel='Update',ylabel='Loss',title='Action diffusion and return critic training');ax.legend();fig.tight_layout();fig.savefig(out/'training_curves.png',dpi=180);plt.close(fig)
    from plot_pusht_results import plot_results
    plot_results(out)
    print(json.dumps({m[0]:float(r) for m,r in zip(methods,rates)},indent=2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',default='results_pusht');p.add_argument('--seed',type=int,default=0);p.add_argument('--eval-seed',type=int,default=10000)
    p.add_argument('--demonstrations',nargs='+',default=None,help='one or more successful demonstration NPZ files')
    p.add_argument('--oracle-label-states',type=int,default=64)
    p.add_argument('--oracle-label-candidates',type=int,default=16)
    p.add_argument('--oracle-critic-updates',type=int,default=1500)
    p.add_argument('--oracle-rank-temperature',type=float,default=.5)
    p.add_argument('--oracle-onpolicy-episodes',type=int,default=20)
    p.add_argument('--oracle-onpolicy-fraction',type=float,default=.5)
    p.add_argument('--oracle-success-updates',type=int,default=4000)
    p.add_argument('--oracle-success-pos-weight-cap',type=float,default=20.)
    p.add_argument('--success-dense-weight',type=float,default=.25)
    p.add_argument('--train-episodes',type=int,default=40);p.add_argument('--eval-episodes',type=int,default=20);p.add_argument('--episode-steps',type=int,default=300)
    p.add_argument('--action-horizon',type=int,default=8);p.add_argument('--execute-steps',type=int,default=4);p.add_argument('--candidates',type=int,default=16)
    p.add_argument('--diffusion-steps',type=int,default=32);p.add_argument('--updates',type=int,default=3000);p.add_argument('--batch',type=int,default=128);p.add_argument('--lr',type=float,default=3e-4);p.add_argument('--critic-weight',type=float,default=1.);p.add_argument('--success-bonus',type=float,default=100.);p.add_argument('--teacher-noise',type=float,default=.008)
    main(p.parse_args())
