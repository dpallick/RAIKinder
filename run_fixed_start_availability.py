"""Fixed-start proposal availability and matched selector evaluation."""
import csv, json, time
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from skill_experiment import network, sample, geometry
from retrieval_skills import make_env, encode, execute

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'reslog'
SCENES=120
FIRST_SEED=22000
PROPOSALS=256
POOL=16
torch.set_num_threads(2)

def main():
    OUT.mkdir(exist_ok=True)
    ckpt=torch.load(ROOT/'results_v2/models.pt',map_location='cpu',weights_only=False)
    data=np.load(ROOT/'results_v2/data.npz')
    critic=network(data['features'].shape[1],1); critic.load_state_dict(ckpt['critic']); critic.eval()
    models={}
    for name in ('baseline','balanced'):
        models[name]=network(len(ckpt['cm'])+5,4);models[name].load_state_dict(ckpt['models'][name]);models[name].eval()
    xm,xs,cm,cs=[ckpt[k] for k in ('xm','xs','cm','cs')]
    env=make_env(1,'random'); rows=[]; side_records=[]; availability=[]; start=time.time()
    try:
      for i,seed in enumerate(range(FIRST_SEED,FIRST_SEED+SCENES)):
        state,_=env.reset(seed=seed);ctx=(torch.tensor(encode(state))-cm)/cs
        # Exact per-start side feasibility, including complete downstream motion.
        per_side={side:execute(env,state,side)[0] for side in range(4)}
        good=np.array([per_side[s]['success'] for s in range(4)],dtype=bool)
        side_records.append({'seed':seed,'side_outcomes':{str(s):per_side[s] for s in range(4)},'successful_sides':[s for s in range(4) if good[s]]})
        samples={}
        for model_name,model in models.items():
          torch.manual_seed(seed+1000*(model_name=='balanced'))
          samples[model_name]=sample(model,ctx,PROPOSALS)
          counts=np.bincount(samples[model_name],minlength=4)/PROPOSALS
          p_success=float(counts[good].sum()) if good.any() else 0.0
          for n in (1,2,4,8,16,32,64):
            availability.append({'seed':seed,'policy':model_name,'budget':n,'p_success_from_empirical_support':p_success,'hit_probability':1-(1-p_success)**n,'solvable':bool(good.any())})
        # Matched balanced proposal pool and its learned/random/oracle selectors.
        torch.manual_seed(seed+5000)
        pool=sample(models['balanced'],ctx,POOL)
        with torch.no_grad():
          feats=torch.tensor(np.asarray([geometry(state,int(side)) for side in pool]))
          scores=critic((feats-xm)/xs).sigmoid().flatten().numpy()
        random_side=int(pool[np.random.default_rng(seed).integers(POOL)])
        value_side=int(pool[int(np.argmax(scores))])
        pool_good=[(int(s),bool(per_side[int(s)]['success'])) for s in pool]
        good_candidates=[s for s in pool if per_side[int(s)]['success']]
        oracle_side=int(good_candidates[0]) if len(good_candidates) else int(pool[0])
        torch.manual_seed(seed+7000)
        natural_side=int(sample(models['baseline'],ctx,1)[0])
        balanced_side=int(pool[0])
        choices=[('Natural diffusion, 1 sample',natural_side),('Side-balanced, 1 sample',balanced_side),('Side-balanced, random of 16',random_side),('Side-balanced, critic of 16',value_side),('Side-balanced, oracle of 16',oracle_side)]
        for method,side in choices:
          result=per_side[side] if method.endswith('oracle of 16') else execute(env,state,side)[0]
          rows.append({'seed':seed,'method':method,'side':side,'success':bool(result['success']),'picked':bool(result['picked']),'reason':result['reason']})
        if (i+1)%10==0:
          print(f'{i+1}/{SCENES} starts; {time.time()-start:.0f}s elapsed',flush=True)
          (OUT/'fixed_start_progress.json').write_text(json.dumps({'completed':i+1,'total':SCENES,'elapsed_seconds':time.time()-start},indent=2))
          (OUT/'fixed_start_execution.json').write_text(json.dumps(rows,indent=2))
          (OUT/'fixed_start_sides.json').write_text(json.dumps(side_records,indent=2))
    finally: env.close()
    (OUT/'fixed_start_execution.json').write_text(json.dumps(rows,indent=2))
    (OUT/'fixed_start_sides.json').write_text(json.dumps(side_records,indent=2))
    with (OUT/'fixed_start_availability.csv').open('w',newline='') as f:
      w=csv.DictWriter(f,fieldnames=list(availability[0]));w.writeheader();w.writerows(availability)
    methods=list(dict.fromkeys(r['method'] for r in rows))
    summary={m:{'successes':sum(r['success'] for r in rows if r['method']==m),'n':SCENES,'rate':float(np.mean([r['success'] for r in rows if r['method']==m]))} for m in methods}
    solvable=int(sum(any(x['side_outcomes'][str(s)]['success'] for s in range(4)) for x in side_records))
    (OUT/'fixed_start_summary.json').write_text(json.dumps({'obstacles':1,'held_out_seeds':[FIRST_SEED,FIRST_SEED+SCENES-1],'scenes':SCENES,'proposals_per_scene_per_policy':PROPOSALS,'selector_pool_size':POOL,'solvable_scenes':solvable,'summary':summary,'oracle':'Among the 16 balanced-policy proposals, choose one whose complete simulated chain succeeds if available; otherwise choose the first proposal. Uses the same candidate pool size as the critic.'},indent=2))
    # Figure 1: per-start availability curves, treating each start as a cluster.
    fig,ax=plt.subplots(figsize=(7.4,4.8))
    for policy,label,color in [('baseline','Natural-frequency policy','#4C78A8'),('balanced','Side-balanced policy','#F2A541')]:
      sub=[r for r in availability if r['policy']==policy]
      budgets=sorted(set(r['budget'] for r in sub));means=[];lo=[];hi=[]
      for n in budgets:
        vals=np.array([r['hit_probability'] for r in sub if r['budget']==n]);means.append(vals.mean());lo.append(np.quantile(vals,.025));hi.append(np.quantile(vals,.975))
      ax.plot(budgets,means,marker='o',label=label,color=color)
      ax.fill_between(budgets,lo,hi,color=color,alpha=.18)
    ax.set_xscale('log',base=2);ax.set_xticks([1,2,4,8,16,32,64],labels=['1','2','4','8','16','32','64']);ax.set_ylim(0,1);ax.set_xlabel('Independent proposals from the same start');ax.set_ylabel('Mean probability pool contains a successful full-chain option');ax.set_title(f'Per-start proposal availability ({SCENES} held-out scenes)');ax.grid(alpha=.25);ax.legend();fig.tight_layout();fig.savefig(OUT/'fixed_start_availability.png',dpi=200);plt.close(fig)
    # Figure 2: realized selection success and matched candidate budget.
    fig,ax=plt.subplots(figsize=(10,4.8));vals=[summary[m]['rate'] for m in methods];bars=ax.bar(range(len(methods)),vals,color=['#4C78A8','#E69F00','#999999','#F2A541','#54A24B']);ax.set_ylim(0,1);ax.set_ylabel('Complete retrieval success');ax.set_title(f'Selection quality on identical held-out starts ({SCENES} scenes)');ax.set_xticks(range(len(methods)),methods,rotation=18,ha='right');ax.grid(axis='y',alpha=.25)
    for b,m in zip(bars,methods):ax.text(b.get_x()+b.get_width()/2,b.get_height()+.02,f"{summary[m]['successes']}/{SCENES}\n{summary[m]['rate']:.1%}",ha='center',fontsize=9)
    fig.tight_layout();fig.savefig(OUT/'fixed_start_selector_comparison.png',dpi=200,bbox_inches='tight');plt.close(fig)
    print(json.dumps({'solvable_scenes':f'{solvable}/{SCENES}','summary':summary},indent=2),flush=True)

if __name__=='__main__':main()
