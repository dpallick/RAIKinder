"""Plain NumPy + Matplotlib plot for all measured obstacle counts.

Run after run_obstacle_sweep.py. Exports the underlying arrays as .npz.
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from run_obstacle_sweep import FOLDERS, METHODS, validated

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'plots'


def main():
    OUT.mkdir(exist_ok=True)
    counts=np.arange(1,11)
    seeds=np.arange(10000,10024)
    outcomes=np.empty((3,10,24),dtype=bool)
    for j,n in enumerate(counts):
        assert validated(int(n)),f'Missing experiment for {n} obstacles'
        rows=json.loads((FOLDERS[int(n)]/'metrics.json').read_text())
        for i,method in enumerate(METHODS):
            indexed={r['seed']:r for r in rows if r['method']==method}
            outcomes[i,j]=[indexed[int(seed)]['success'] for seed in seeds]
    rates=outcomes.mean(axis=2)
    # Wilson binomial intervals over scenes, not over training seeds.
    n=len(seeds);z=1.95996398454
    center=(rates+z*z/(2*n))/(1+z*z/n)
    half=z*np.sqrt(rates*(1-rates)/n+z*z/(4*n*n))/(1+z*z/n)
    low,high=center-half,center+half
    np.savez(OUT/'obstacle_sweep.npz',obstacle_counts=counts,methods=np.array(METHODS),
             seeds=seeds,success=outcomes,success_rate=rates,ci_low=low,ci_high=high)
    plt.style.use('default')
    fig,ax=plt.subplots(figsize=(8,5))
    labels=['Diffusion skill baseline','Balanced without steering','Balanced with steering']
    for i,label in enumerate(labels):
        ax.plot(counts,rates[i]*100,'o-',label=label)
    ax.set_xlabel('Number of obstacles')
    ax.set_ylabel('Success rate (%)')
    ax.set_title('Retrieval success vs. number of obstacles')
    ax.set_xticks(counts)
    ax.set_ylim(0,100)
    ax.grid(True,alpha=.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT/'success_vs_obstacles_1_to_10.png',dpi=180)
    fig.savefig(OUT/'success_vs_obstacles_1_to_10.svg')
    plt.close(fig)
    # Separate uncertainty plot so the requested main figure stays uncluttered.
    fig,ax=plt.subplots(figsize=(8,5))
    for i,label in enumerate(labels):
        line,=ax.plot(counts,rates[i]*100,'o-',label=label)
        ax.fill_between(counts,low[i]*100,high[i]*100,color=line.get_color(),alpha=.12)
    ax.set(xlabel='Number of obstacles',ylabel='Success rate (%)',title='Success rates with 95% Wilson intervals',xticks=counts,ylim=(0,100))
    ax.grid(True,alpha=.3);ax.legend();fig.tight_layout()
    fig.savefig(OUT/'success_vs_obstacles_1_to_10_intervals.png',dpi=180)
    plt.close(fig)
    print('Counts:',counts.tolist())
    for method,values in zip(METHODS,outcomes.sum(axis=2)):print(method,values.tolist(),'/24')

if __name__=='__main__':main()
