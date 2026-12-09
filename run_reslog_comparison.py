"""Long held-out comparison including an execution oracle over four grasp sides."""
import json, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from skill_experiment import network, sample, geometry
from retrieval_skills import make_env, encode, execute

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'reslog'
N=120
START=20000
torch.set_num_threads(2)

def main():
    OUT.mkdir(exist_ok=True)
    ckpt=torch.load(ROOT/'results_v2/models.pt',map_location='cpu',weights_only=False)
    data=np.load(ROOT/'results_v2/data.npz')
    critic=network(data['features'].shape[1],1); critic.load_state_dict(ckpt['critic']); critic.eval()
    models={}
    for name in ('baseline','balanced'):
        models[name]=network(len(ckpt['cm'])+5,4); models[name].load_state_dict(ckpt['models'][name]); models[name].eval()
    xm,xs,cm,cs=[ckpt[k] for k in ('xm','xs','cm','cs')]
    env=make_env(1,'random'); rows=[]; t0=time.time()
    try:
      for ix,seed in enumerate(range(START,START+N)):
        s,_=env.reset(seed=seed); ctx=(torch.tensor(encode(s))-cm)/cs
        torch.manual_seed(seed); base=int(sample(models['baseline'],ctx,1)[0])
        torch.manual_seed(seed); candidates=sample(models['balanced'],ctx,16)
        feats=torch.tensor(np.asarray([geometry(s,int(side)) for side in candidates]))
        with torch.no_grad(): scores=critic((feats-xm)/xs).sigmoid().flatten().numpy()
        steered=int(candidates[int(np.argmax(scores))])
        # Oracle upper bound: execute each distinct side exactly once; choose a
        # successful side if any, otherwise the least-bad result by picked flag.
        side_results={}
        for side in range(4): side_results[side]=execute(env,s,side)[0]
        successful=[side for side,r in side_results.items() if r['success']]
        oracle_side=successful[0] if successful else max(side_results,key=lambda a:(side_results[a]['picked'],-a))
        for method,side,result in [
          ('Diffusion baseline',base,execute(env,s,base)[0]),
          ('Value steering',steered,execute(env,s,steered)[0]),
          ('Oracle over four sides',oracle_side,side_results[oracle_side])]:
          rows.append(dict(seed=seed,method=method,side=side,success=bool(result['success']),picked=bool(result['picked']),reason=result['reason']))
        if (ix+1)%10==0:
          print(f'{ix+1}/{N} scenes; elapsed {time.time()-t0:.1f}s',flush=True)
          (OUT/'progress.json').write_text(json.dumps({'completed_scenes':ix+1,'total_scenes':N,'elapsed_seconds':time.time()-t0},indent=2))
          (OUT/'per_scene_results.json').write_text(json.dumps(rows,indent=2))
    finally: env.close()
    (OUT/'per_scene_results.json').write_text(json.dumps(rows,indent=2))
    summary={m:{'successes':sum(r['success'] for r in rows if r['method']==m),'n':N,'rate':float(np.mean([r['success'] for r in rows if r['method']==m]))} for m in ('Diffusion baseline','Value steering','Oracle over four sides')}
    (OUT/'summary.json').write_text(json.dumps({'seeds':[START,START+N-1],'summary':summary,'oracle_definition':'Execute each of four grasp sides once per scene; select a successful complete retrieval if available, else a side that at least grasps the target. This is an execution-oracle upper bound, not a diffusion sampler.'},indent=2))
    fig,ax=plt.subplots(figsize=(8,5)); names=list(summary); rates=[summary[n]['rate'] for n in names]
    bars=ax.bar(names,rates,color=['#4C78A8','#F2A541','#54A24B'],width=.62)
    ax.set_ylim(0,1);ax.set_ylabel('Complete retrieval success rate');ax.set_title(f'ClutteredRetrieval2D (1 obstacle), {N} held-out scenes')
    ax.grid(axis='y',alpha=.25)
    for b,n in zip(bars,names): ax.text(b.get_x()+b.get_width()/2,b.get_height()+.025,f"{summary[n]['successes']}/{N} ({summary[n]['rate']:.1%})",ha='center',fontsize=10)
    fig.text(.5,.01,'Oracle evaluates all four sides per scene; learned methods execute one selected proposal.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.05,1,1));fig.savefig(OUT/'success_rate_comparison.png',dpi=200,bbox_inches='tight');plt.close(fig)
    print(json.dumps(summary,indent=2))

if __name__=='__main__': main()
