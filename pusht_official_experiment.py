"""Official frozen PushT policy: exhaustive action-chunk continuation experiment."""
import os
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/rai-mpl')
os.environ.setdefault('HF_HOME','/private/tmp/rai-hf')
import sys, json, argparse, time, csv
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent/'third_party/diffusion_policy'))
import numpy as np
import torch, dill, hydra
from diffusion_policy.env.pusht.pusht_keypoints_env import PushTKeypointsEnv

def dump(path,rows):
    if not rows:return
    with open(path,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main(a):
    torch.set_num_threads(2);torch.manual_seed(1234)
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    (out/'run_arguments.json').write_text(json.dumps(vars(a),indent=2))
    payload=torch.load(a.checkpoint,map_location='cpu',pickle_module=dill,weights_only=False)
    policy=hydra.utils.instantiate(payload['cfg'].policy)
    policy.load_state_dict(payload['state_dicts']['ema_model']);policy.eval();policy.requires_grad_(False)
    env=PushTKeypointsEnv(legacy=True,render_action=False)
    def reset(seed):
        env.seed(seed);o=env.reset()[:20];return np.stack([o,o])
    def propose(h,n):
        with torch.inference_mode():
            return policy.predict_action({'obs':torch.tensor(np.repeat(h[None],n,axis=0),dtype=torch.float32)})['action'].numpy()
    def execute(h,actions):
        r=0.;done=False;used=[]
        for act in actions:
            o,r,done,_=env.step(act);h=np.stack([h[-1],o[:20]]);used.append(act.tolist())
            if done:break
        return h,float(r),bool(done),used
    def continuation(h,budget):
        used=[];best=0.;done=False
        while len(used)<budget and not done:
            actions=propose(h,1)[0][:budget-len(used)]
            # Track every action so success-by-budget is recoverable.
            for act in actions:
                h,r,done,u=execute(h,[act]);used+=u;best=max(best,r)
                if done:break
        return done,best,used
    start=time.time()
    if a.mode=='baseline':
        rows=[]
        for i in range(a.starts):
            seed=80000+i;torch.manual_seed(seed);h=reset(seed)
            ok,score,acts=continuation(h,a.budget)
            rows.append(dict(seed=seed,success=int(ok),max_normalized_coverage=score,steps=len(acts)))
            dump(out/'baseline.csv',rows)
            print(json.dumps(dict(completed=i+1,successes=sum(x['success'] for x in rows),elapsed_seconds=time.time()-start)),flush=True)
        return
    # Restart each endpoint by replaying A from its seed. This preserves solver
    # contact state and velocities, rather than restoring only object positions.
    train=[];first=[];second=[]
    critic=torch.nn.Sequential(torch.nn.Linear(56,128),torch.nn.ReLU(),torch.nn.Linear(128,64),torch.nn.ReLU(),torch.nn.Linear(64,1))
    def features(h,c):return np.concatenate([h.flatten(),c.flatten()]).astype(np.float32)/512
    for phase,count,offset,repeats in [('train',a.train_starts,20000,1),('heldout',a.starts,100000,a.repeats)]:
        if phase=='heldout':
            x=torch.tensor(np.stack([r[0] for r in train]));y=torch.tensor([r[1] for r in train],dtype=torch.float32)[:,None]
            opt=torch.optim.AdamW(critic.parameters(),lr=.001,weight_decay=.01)
            for epoch in range(400):
                opt.zero_grad();loss=torch.nn.functional.binary_cross_entropy_with_logits(critic(x),y);loss.backward();opt.step()
            critic.eval();torch.save(critic.state_dict(),out/'selector.pt')
            np.savez_compressed(out/'selector_training.npz',features=x.numpy(),success=y.numpy())
        for i in range(count):
            seed=offset+i;torch.manual_seed(seed);h0=reset(seed);candidates=propose(h0,a.candidates)
            for j,c in enumerate(candidates):
                h=reset(seed);h,r,adone,aa=execute(h,c)
                feat=features(h0,c)
                with torch.no_grad():score=float(critic(torch.tensor(feat)).sigmoid().item()) if phase=='heldout' else None
                if phase=='heldout':first.append(dict(start_id=i,start_seed=seed,sample_index=j,is_unsteered=int(j==0),learned_selector_score=score,hand_rule_score=r,start_history_json=json.dumps(h0.tolist()),actions_json=json.dumps(aa),ending_history_json=json.dumps(h.tolist())))
                for k in range(repeats):
                    h=reset(seed);h,_,done,_=execute(h,c)
                    bseed=1000000+seed*32+j*4+k;torch.manual_seed(bseed)
                    ok,best,acts=(True,1.,[]) if done else continuation(h,a.budget)
                    if phase=='train':train.append((feat,float(ok)))
                    else:second.append(dict(start_id=i,start_seed=seed,sample_index=j,b_repeat=k,b_seed=bseed,learned_selector_score=score,hand_rule_score=r,chain_success=int(ok),skill_b_success=int(ok),skill_a_success=int(adone),skill_b_steps=len(acts),max_normalized_coverage=best,skill_b_actions_json=json.dumps(acts)))
            if phase=='train':
                np.savez_compressed(out/'selector_training_partial.npz',features=np.stack([v[0] for v in train]),success=np.array([v[1] for v in train]))
            if phase=='heldout':
                dump(out/'first_skill_samples.csv',first);dump(out/'second_skill_rollouts.csv',second)
            (out/'progress.json').write_text(json.dumps(dict(phase=phase,completed=i+1,total=count,elapsed_seconds=time.time()-start)))
            print((out/'progress.json').read_text(),flush=True)
    summary=[]
    for i in range(a.starts):
        fs=[x for x in first if x['start_id']==i];bs=[x for x in second if x['start_id']==i]
        rates=np.array([np.mean([x['chain_success'] for x in bs if x['sample_index']==j]) for j in range(a.candidates)])
        for n in [n for n in [1,2,4,8] if n<=a.candidates]:
            li=int(np.argmax([x['learned_selector_score'] for x in fs[:n]]));ri=int(np.argmax([x['hand_rule_score'] for x in fs[:n]]))
            summary.append(dict(start_id=i,N=n,unsteered=rates[0],learned=rates[li],rule=rates[ri],empirical_oracle=max(rates[:n]),coverage=int(max(rates[:n])>0)))
    dump(out/'per_start_summary.csv',summary)
    aggregate=[]
    for n in [n for n in [1,2,4,8] if n<=a.candidates]:
        rows=[r for r in summary if r['N']==n]
        for metric in ['unsteered','learned','rule','empirical_oracle','coverage']:
            values=np.array([r[metric] for r in rows])
            aggregate.append(dict(N=n,method=metric,mean=float(values.mean()),standard_error=float(values.std(ddof=1)/np.sqrt(len(values)))))
    dump(out/'aggregate_summary.csv',aggregate)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(8,5))
    for method,label in [('unsteered','Unsteered (sample 0)'),('learned','Learned action critic'),('rule','Immediate coverage rule'),('empirical_oracle','Empirical oracle')]:
        rows=[r for r in aggregate if r['method']==method]
        ax.errorbar([r['N'] for r in rows],[r['mean'] for r in rows],yerr=[r['standard_error'] for r in rows],marker='o',capsize=3,label=label)
    ax.set(xlabel='Number of candidate action chunks',ylabel='Continuation success rate (mean ± SE)',ylim=(0,1),xticks=[1,2,4,8],title=f'Official PushT: {a.starts} held-out starts')
    ax.legend();ax.grid(alpha=.2);fig.tight_layout();fig.savefig(out/'success_by_candidates.png',dpi=180);plt.close(fig)
    (out/'experiment_config.json').write_text(json.dumps(dict(vars(a),policy_frozen=True,train_seed_start=20000,heldout_seed_start=100000,first_skill='8 action chunk',oracle='maximum observed success fraction among N candidates; optimistic empirical estimate',success_threshold=.95),indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['baseline','experiment'],default='baseline');p.add_argument('--starts',type=int,default=100);p.add_argument('--candidates',type=int,choices=[1,2,4,8],default=8);p.add_argument('--repeats',type=int,default=4);p.add_argument('--train-starts',type=int,default=60);p.add_argument('--budget',type=int,default=300);p.add_argument('--checkpoint',default='data/diffusion_policy_pusht_transformer.ckpt');p.add_argument('--output',default='reslog/official_pusht');main(p.parse_args())
