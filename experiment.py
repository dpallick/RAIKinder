"""Small real-KinDER diffusion sampling / learned rollout-value experiment."""
import argparse, json, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import kinder

torch.set_num_threads(2)
def net(n, m):
    return nn.Sequential(nn.Linear(n,128),nn.SiLU(),nn.Linear(128,128),nn.SiLU(),nn.Linear(128,m))

def features(env,s):
    st=env.observation_space.devectorize(s)
    objs={o.name:o for o in st}
    return np.array([st.get(objs[name],k) for name in ['robot','target_block','target_region','obstruction0'] for k in ['x','y','theta']],dtype=np.float32)

def potential(f):
    # Explicit dense surrogate, not a task-success probability.
    return -np.linalg.norm(f[:2]-f[3:5])-2*np.linalg.norm(f[3:5]-f[6:8])

def main(args):
    out=Path(args.output);out.mkdir(exist_ok=True,parents=True)
    torch.manual_seed(args.seed);rng=np.random.default_rng(args.seed)
    kinder.register_all_environments();env=kinder.make('kinder/ClutteredRetrieval2D-o1-v0', allow_state_access=True).unwrapped
    lo,hi=env.action_space.low,env.action_space.high
    def physical(a): return (lo+(np.clip(a,-1,1)+1)*.5*(hi-lo)).astype(np.float32)
    def rollout(s,a):
        env.set_state(s.copy());done=False
        for _ in range(args.chunk):
            ns,r,done,tr,info=env.step(physical(a))
            if done:break
        return ns.copy(),done
    xs=[];acts=[];ys=[]
    for ep in range(args.train_episodes):
        s,_=env.reset(seed=ep)
        for step in range(24):
            f=features(env,s);candidates=rng.uniform(-1,1,(6,5)).astype(np.float32)
            # Modest goal-biased exploration; no claim these are expert demos.
            candidates[:3,:2]=np.clip((f[3:5]-f[:2])*3+rng.normal(0,.6,(3,2)),-1,1)
            vals=[];states=[]
            for a in candidates:
                ns,done=rollout(s,a);v=potential(features(env,ns))-potential(f)+float(done)*5
                xs.append(f);acts.append(a);ys.append(v);vals.append(v);states.append(ns)
            s=states[int(np.argmax(vals))]
        if ep%5==0:print('collection',ep,flush=True)
    x=torch.tensor(np.array(xs));a=torch.tensor(np.array(acts));y=torch.tensor(ys,dtype=torch.float32)[:,None]
    mean=x.mean(0);std=x.std(0).clamp_min(.1);x=(x-mean)/std
    # Split entire scene groups, not adjacent transitions.
    split=int(args.train_episodes*.8)*24*6
    critic=net(17,1);denoise=net(18,5)
    opt=torch.optim.Adam(list(critic.parameters())+list(denoise.parameters()),lr=.001)
    betas=torch.linspace(.0001,.08,32);alpha=1-betas;ab=alpha.cumprod(0)
    history=[]
    for it in range(args.updates):
        idx=torch.randint(split,(128,));t=torch.randint(32,(128,));noise=torch.randn(128,5)
        noisy=ab[t,None].sqrt()*a[idx]+(1-ab[t,None]).sqrt()*noise
        dl=((denoise(torch.cat([x[idx],noisy,t[:,None]/31],1))-noise)**2).mean()
        vl=((critic(torch.cat([x[idx],a[idx]],1))-y[idx])**2).mean()
        opt.zero_grad();(dl+vl*10).backward();opt.step()
        if it%50==0:
            with torch.no_grad():val=((critic(torch.cat([x[split:],a[split:]],1))-y[split:])**2).mean().item()
            history.append([it,dl.item(),vl.item(),val])
    def sample(f,n):
        ctx=((torch.tensor(f)-mean)/std).repeat(n,1);z=torch.randn(n,5)
        with torch.no_grad():
            for t in reversed(range(32)):
                eps=denoise(torch.cat([ctx,z,torch.full((n,1),t/31)],1))
                z=(z-betas[t]/(1-ab[t]).sqrt()*eps)/alpha[t].sqrt()
                if t:z+=betas[t].sqrt()*torch.randn_like(z)
            z=z.clamp(-1,1);scores=critic(torch.cat([ctx,z],1)).flatten()
        return z.numpy(),scores.numpy()
    rows=[];curves={};paths={}
    for method in ['Diffusion baseline (N=1)','Without steering (random of N)','With value steering']:
        curves[method]=[]
        for ep in range(args.eval_episodes):
            torch.manual_seed(10000+ep);erng=np.random.default_rng(10000+ep)
            s,_=env.reset(seed=10000+ep);initial=potential(features(env,s));curve=[0.];path=[features(env,s)];success=False;start=time.perf_counter()
            for step in range(args.horizon):
                f=features(env,s);aa,score=sample(f,1 if method.startswith('Diffusion') else args.candidates)
                idx=int(np.argmax(score)) if method.startswith('With value') else int(erng.integers(len(aa)))
                s,success=rollout(s,aa[idx]);path.append(features(env,s));curve.append(potential(path[-1])-initial)
                if success:break
            curve+= [curve[-1]]*(args.horizon+1-len(curve));curves[method].append(curve)
            rows.append(dict(method=method,seed=10000+ep,success=bool(success),progress=float(curve[-1]),seconds=time.perf_counter()-start))
            if ep==0:paths[method]=np.array(path)
        print(method, 'done',flush=True)
    (out/'metrics.json').write_text(json.dumps(rows,indent=2))
    (out/'config.json').write_text(json.dumps(vars(args),indent=2))
    torch.save(dict(critic=critic.state_dict(),diffusion=denoise.state_dict(),mean=mean,std=std),out/'models.pt')
    np.savez_compressed(out/'training_data.npz',states=np.array(xs),actions=np.array(acts),targets=np.array(ys))
    fig,ax=plt.subplots(1,2,figsize=(12,4))
    for m,cs in curves.items():
        cs=np.array(cs);mu=cs.mean(0);se=cs.std(0)/np.sqrt(len(cs));ax[0].plot(mu,label=m);ax[0].fill_between(np.arange(len(mu)),mu-se,mu+se,alpha=.15)
    ax[0].set(xlabel='Action chunks',ylabel='Dense retrieval progress (mean ± SE)',title='Held-out scenes');ax[0].legend(fontsize=7)
    labels=list(curves);rates=[np.mean([r['success'] for r in rows if r['method']==m]) for m in labels]
    ax[1].bar(range(3),rates);ax[1].set_xticks(range(3),['Diffusion','Unsteered','Steered']);ax[1].set(ylim=(0,1),ylabel='Actual environment success rate',title=f'{args.eval_episodes} held-out scenes; one training seed')
    fig.tight_layout();fig.savefig(out/'comparison.png',dpi=180);plt.close(fig)
    h=np.array(history);fig,ax=plt.subplots(1,2,figsize=(10,4));ax[0].plot(h[:,0],h[:,1]);ax[0].set(title='Diffusion noise-prediction loss',xlabel='Update');ax[1].plot(h[:,0],h[:,2],label='Train');ax[1].plot(h[:,0],h[:,3],label='Held-out scenes');ax[1].legend();ax[1].set(title='Rollout-value MSE',xlabel='Update');fig.tight_layout();fig.savefig(out/'training.png',dpi=180)
    env.close()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',default='results');p.add_argument('--seed',type=int,default=0)
    for k,v in [('train-episodes',20),('eval-episodes',12),('updates',1500),('chunk',4),('horizon',40),('candidates',16)]:p.add_argument('--'+k,type=int,default=v)
    main(p.parse_args())
