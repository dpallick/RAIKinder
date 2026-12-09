"""Diffusion over grasp skills, steered by a learned full-chain success value."""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from retrieval_skills import make_env,encode,execute

torch.set_num_threads(2)
def network(n,m):return nn.Sequential(nn.Linear(n,128),nn.SiLU(),nn.Linear(128,128),nn.SiLU(),nn.Linear(128,m))
def geometry(s,side):
    """Candidate-relative geometry; no feasibility oracle or simulator calls."""
    d={o.name:o for o in s};t=d['target_block'];g=d['target_region'];o=d['obstruction0'];r=d['robot']
    theta=s.get(t,'theta');angle=theta+[0,np.pi,-np.pi/2,np.pi/2][side]
    rot=lambda a:np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
    pos=lambda obj:np.array([s.get(obj,'x'),s.get(obj,'y')])
    center=lambda obj:pos(obj)+rot(s.get(obj,'theta'))@np.array([s.get(obj,'width'),s.get(obj,'height')])/2
    tc,gc,oc=center(t),center(g),center(o)
    approach=tc-rot(angle)@np.array([.26,0])
    finalangle=angle+s.get(g,'theta')-theta
    final=gc-rot(finalangle)@np.array([.26,0])
    vals=np.concatenate([approach,final,tc,gc,oc,pos(r),rot(-angle)@(oc-approach),rot(-finalangle)@(oc-final),[np.sin(angle),np.cos(angle),np.sin(finalangle),np.cos(finalangle),s.get(o,'width'),s.get(o,'height'),s.get(o,'theta')]])
    extra=[]
    for name in sorted(d):
        if name.startswith('obstruction') and name!='obstruction0':
            obj=d[name];oc=center(obj)
            extra.extend(np.concatenate([oc,rot(-angle)@(oc-approach),rot(-finalangle)@(oc-final),[s.get(obj,'width'),s.get(obj,'height'),s.get(obj,'theta')]]))
    return np.concatenate([vals,extra]).astype(np.float32)

def sample(model,ctx,n):
    beta=torch.linspace(.0001,.15,40);alpha=1-beta;ab=alpha.cumprod(0)
    z=torch.randn(n,4);ctx=ctx.repeat(n,1)
    with torch.no_grad():
        for t in reversed(range(40)):
            eps=model(torch.cat([ctx,z,torch.full((n,1),t/39)],1))
            z=(z-beta[t]/(1-ab[t]).sqrt()*eps)/alpha[t].sqrt()
            if t:z+=beta[t].sqrt()*torch.randn_like(z)
    return z.argmax(1).numpy()

def main(args):
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True);env=make_env(args.obstructions,args.layout);torch.manual_seed(0)
    metadata=dict(scenes=args.scenes,obstructions=args.obstructions,layout=args.layout)
    if (out/'data.npz').exists():
        if not (out/'data_config.json').exists() or json.loads((out/'data_config.json').read_text())!=metadata:
            raise ValueError('Cached data configuration differs or is unknown; use a new --output folder.')
    if not (out/'data.npz').exists():
        features=[];contexts=[];sides=[];success=[];picked=[]
        for seed in range(args.scenes):
            s,_=env.reset(seed=seed)
            for side in range(4):
                result,_,_=execute(env,s,side)
                features.append(geometry(s,side));contexts.append(encode(s));sides.append(side);success.append(result['success']);picked.append(result['picked'])
            if seed%10==0:print('collection',seed,'successes',sum(success),flush=True)
        np.savez(out/'data.npz',features=features,contexts=contexts,sides=sides,success=success,picked=picked)
    (out/'data_config.json').write_text(json.dumps(metadata,indent=2))
    data=np.load(out/'data.npz');x=torch.tensor(data['features']);c=torch.tensor(data['contexts']);y=torch.tensor(data['success'],dtype=torch.float32)[:,None]
    split=int(len(x)*.8)//4*4;xm=x[:split].mean(0);xs=x[:split].std(0).clamp_min(.1);cm=c[:split].mean(0);cs=c[:split].std(0).clamp_min(.1);x=(x-xm)/xs;c=(c-cm)/cs
    critic=network(x.shape[1],1);opt=torch.optim.Adam(critic.parameters(),lr=.001,weight_decay=.01);hist=[];best=float('inf');beststate=None
    for it in range(1500):
        idx=torch.randint(split,(64,));loss=nn.functional.binary_cross_entropy_with_logits(critic(x[idx]),y[idx]);opt.zero_grad();loss.backward();opt.step()
        if it%25==0:
            with torch.no_grad():val=nn.functional.binary_cross_entropy_with_logits(critic(x[split:]),y[split:]).item()
            hist.append((it,loss.item(),val))
            if val<best:best=val;beststate={k:v.detach().clone() for k,v in critic.state_dict().items()}
    critic.load_state_dict(beststate)
    # Both proposal models imitate feasible grasps. Baseline uses unbalanced data;
    # diversity ablation balances grasp-side frequencies, not the PDF PPO objective.
    valid=np.flatnonzero(data['picked'][:split]);assert len(valid)>10
    models={};beta=torch.linspace(.0001,.15,40);ab=(1-beta).cumprod(0)
    for name in ['baseline','balanced']:
        model=network(c.shape[1]+5,4);opt=torch.optim.Adam(model.parameters(),lr=.001)
        counts=np.bincount(data['sides'][valid],minlength=4)
        weights=np.ones(len(valid)) if name=='baseline' else 1/np.maximum(counts[data['sides'][valid]],1)
        weights=torch.tensor(weights/weights.sum(),dtype=torch.float32)
        for it in range(1800):
            idx=torch.tensor(valid)[torch.multinomial(weights,64,replacement=True)];a=nn.functional.one_hot(torch.tensor(data['sides'])[idx],4).float()*2-1
            t=torch.randint(40,(64,));noise=torch.randn_like(a);z=ab[t,None].sqrt()*a+(1-ab[t,None]).sqrt()*noise
            loss=((model(torch.cat([c[idx],z,t[:,None]/39],1))-noise)**2).mean();opt.zero_grad();loss.backward();opt.step()
        models[name]=model.eval()
    torch.save(dict(critic=critic.state_dict(),models={k:m.state_dict() for k,m in models.items()},xm=xm,xs=xs,cm=cm,cs=cs),out/'models.pt')
    rows=[]
    for seed in range(10000,10000+args.evaluation):
        s,_=env.reset(seed=seed);ctx=(torch.tensor(encode(s))-cm)/cs
        torch.manual_seed(seed);base=sample(models['baseline'],ctx,1)
        torch.manual_seed(seed);pool=sample(models['balanced'],ctx,16)
        with torch.no_grad():scores=critic((torch.tensor(np.array([geometry(s,int(a)) for a in pool]))-xm)/xs).sigmoid().flatten().numpy()
        choices=[('Diffusion skill baseline',int(base[0])),('Balanced without steering',int(pool[0])),('Balanced with value steering',int(pool[np.argmax(scores)]))]
        for method,side in choices:
            start=time.perf_counter();result,_,_=execute(env,s,side)
            rows.append(dict(seed=seed,method=method,side=side,seconds=time.perf_counter()-start,**result))
        print('evaluation',seed,[(r['method'],r['success']) for r in rows[-3:]],flush=True)
    (out/'metrics.json').write_text(json.dumps(rows,indent=2));(out/'config.json').write_text(json.dumps(vars(args),indent=2))
    fig,ax=plt.subplots(1,2,figsize=(12,4));labels=list(dict.fromkeys(r['method'] for r in rows))
    for axis,key,title in [(ax[0],'picked','Target grasped'),(ax[1],'success','Full retrieval success')]:
        rates=[np.mean([r[key] for r in rows if r['method']==m]) for m in labels];axis.bar(range(3),rates,color=['#4878cf','#e69f35','#3b9b6f']);axis.set_xticks(range(3),['Diffusion skills','Balanced\nunsteered','Balanced\nsteered']);axis.set(ylim=(0,1.12),title=title,ylabel='Fraction of held-out random scenes')
        for i,v in enumerate(rates):axis.text(i,v+.02,f'{v:.0%}',ha='center')
    fig.suptitle(f'{args.evaluation} {args.layout} ClutteredRetrieval2D-o{args.obstructions} scenes · hybrid motion-planning skills');fig.tight_layout();fig.savefig(out/'comparison.png',dpi=180);plt.close(fig)
    h=np.array(hist);plt.plot(h[:,0],h[:,1],label='Training');plt.plot(h[:,0],h[:,2],label='Validation scenes');plt.legend();plt.xlabel('Update');plt.ylabel('Binary cross entropy');plt.title('Full-chain success critic');plt.savefig(out/'value_training.png',dpi=160);plt.close()
    env.close()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',default='results_v2');p.add_argument('--obstructions',type=int,default=1);p.add_argument('--layout',choices=['random','corridor','scattered'],default='random');p.add_argument('--scenes',type=int,default=80);p.add_argument('--evaluation',type=int,default=24);main(p.parse_args())
