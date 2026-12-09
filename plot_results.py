"""Rebuild publication-style descriptive figures from saved evaluation outcomes.

Count sweep uses random layouts only. Every rate is based on 24 scenes and
one training seed; Wilson intervals quantify scene-level binomial uncertainty,
not training variability or paired differences between methods.
"""
import json
from pathlib import Path
from collections import Counter
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'plots'
METHODS = ['Diffusion skill baseline', 'Balanced without steering', 'Balanced with value steering']
LABELS = ['Diffusion skill baseline', 'Balanced · without steering', 'Balanced · with value steering']
COLORS = ['#3974b5', '#d48828', '#258573']
RUNS = {
    'random_1': ('results_v2', 1, 'random'),
    'random_3': ('results_o3', 3, 'random'),
    'random_10': ('results_o10', 10, 'random'),
    'corridor_3': ('results_corridor', 3, 'corridor'),
    'scattered_3': ('results_scattered', 3, 'scattered'),
}


def wilson(k, n):
    z = 1.95996398454
    p = k/n
    denominator = 1+z*z/n
    center = (p+z*z/(2*n))/denominator
    half = z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/denominator
    return center-half, center+half


def load_runs():
    runs = {}
    summary = []
    for key, (folder, count, layout) in RUNS.items():
        rows = json.loads((ROOT/folder/'metrics.json').read_text())
        config = json.loads((ROOT/folder/'config.json').read_text())
        assert config.get('obstructions', 1) == count
        assert config.get('layout', 'random') == layout
        assert config['scenes'] == 80
        runs[key] = rows
        expected = set(range(10000, 10024))
        for method in METHODS:
            group = [r for r in rows if r['method'] == method]
            assert len(group) == 24 and {r['seed'] for r in group} == expected
            k = sum(r['success'] for r in group)
            lo, hi = wilson(k, len(group))
            summary.append(dict(run=key, source=f'{folder}/metrics.json', method=method,
                                obstacles=count, layout=layout, successes=k, episodes=len(group),
                                success_rate=k/len(group), wilson_95_low=lo, wilson_95_high=hi))
    return runs, summary


def style(ax):
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_yticks(np.arange(0, 1.01, .2))
    ax.grid(axis='y', color='#dfe5eb', linewidth=.8)
    ax.set_axisbelow(True)
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines[['bottom', 'left']].set_color('#aeb9c4')


def save(fig, name):
    fig.savefig(OUT/f'{name}.png', dpi=200, facecolor='white')
    fig.savefig(OUT/f'{name}.svg', facecolor='white')
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':11, 'axes.labelcolor':'#263544',
                         'text.color':'#263544', 'axes.titlesize':17})
    runs, summary = load_runs()
    def entries(keys, method):
        return [next(r for r in summary if r['run']==key and r['method']==method) for key in keys]
    fig, ax = plt.subplots(figsize=(10.5, 6.5))
    fig.subplots_adjust(top=.76, bottom=.19, left=.10, right=.96)
    fig.suptitle('Retrieval success falls as clutter increases', x=.10, y=.97, ha='left', fontsize=19, fontweight='bold')
    fig.text(.10,.91,'Success rate by obstacle count · original random-layout environment', fontsize=12)
    for method, label, color in zip(METHODS,LABELS,COLORS):
        data=entries(['random_1','random_3','random_10'],method)
        rates=np.array([r['success_rate'] for r in data])
        errs=np.array([[r['success_rate']-r['wilson_95_low'] for r in data], [r['wilson_95_high']-r['success_rate'] for r in data]])
        ax.errorbar([1,3,10], rates, yerr=errs, label=label, color=color, marker='o',
                    linewidth=2.2, markersize=7, capsize=4, elinewidth=1.1)
    style(ax)
    ax.set(xlim=(.4,10.6),xticks=[1,3,10],xlabel='Number of obstacles',ylabel='Completed retrievals / evaluated scenes')
    ax.legend(loc='lower left',bbox_to_anchor=(-.01,1.03),ncol=3,frameon=False,fontsize=9)
    fig.text(.10,.075,'24 held-out scenes per point; models retrained for each count. One training seed.',fontsize=10)
    fig.text(.10,.04,'Bars: 95% Wilson intervals over scenes. Lines connect measured counts only; no intermediate counts were tested.',fontsize=9)
    save(fig,'success_vs_obstacle_count')

    fig,ax=plt.subplots(figsize=(10.5,6.5));fig.subplots_adjust(top=.76,bottom=.19,left=.10,right=.96)
    fig.suptitle('Obstacle placement changes the difficulty',x=.10,y=.97,ha='left',fontsize=19,fontweight='bold')
    fig.text(.10,.91,'Three obstacles in every scene · models retrained for each layout',fontsize=12)
    x=np.arange(3);width=.23
    for i,(method,label,color) in enumerate(zip(METHODS,LABELS,COLORS)):
        data=entries(['random_3','corridor_3','scattered_3'],method)
        rates=np.array([r['success_rate'] for r in data]);errs=np.array([[r['success_rate']-r['wilson_95_low'] for r in data],[r['wilson_95_high']-r['success_rate'] for r in data]])
        ax.bar(x+(i-1)*width,rates,width=width,color=color,label=label,yerr=errs,error_kw=dict(ecolor='#4b5563',capsize=3,lw=1))
        for px,r in zip(x+(i-1)*width,data):ax.text(px,.025,f"{r['successes']}/24",ha='center',va='bottom',color='white',fontsize=10,fontweight='bold')
    style(ax);ax.set_xticks(x,['Original random','Along the centerline','Scattered between\ntarget and goal']);ax.set_ylabel('Retrieval success rate')
    ax.legend(loc='lower left',bbox_to_anchor=(-.01,1.03),ncol=3,frameon=False,fontsize=9)
    fig.text(.10,.075,'24 held-out scenes per condition; one training seed. Bars show successes / 24.',fontsize=10)
    fig.text(.10,.04,'Error bars: 95% Wilson intervals. Layouts are different scene distributions, not identical tasks.',fontsize=9)
    save(fig,'success_by_layout')

    fig,ax=plt.subplots(figsize=(10.5,6.2));fig.subplots_adjust(top=.70,bottom=.20,left=.25,right=.96)
    fig.suptitle('Where retrieval attempts end',x=.08,y=.97,ha='left',fontsize=19,fontweight='bold')
    fig.text(.08,.91,'Latest scattered layout · three obstacles · 24 held-out scenes',fontsize=12)
    stages=['Success','Grasp planning failed','Grasp execution failed','Transport planning failed','Other / timeout']
    stagecolors=['#258573','#b8c5d2','#e4b45d','#b9655b','#807c99']
    counts=[]
    for method in METHODS:
        c=Counter()
        for r in runs['scattered_3']:
            if r['method'] != method:continue
            category='Success' if r['success'] else {'grasp_planning_failed':'Grasp planning failed','grasp_failed':'Grasp execution failed','transport_planning_failed':'Transport planning failed'}.get(r['reason'],'Other / timeout')
            c[category]+=1
        assert sum(c.values())==24
        counts.append(c)
    left=np.zeros(3)
    for stage,color in zip(stages,stagecolors):
        values=np.array([c[stage] for c in counts]);
        if not values.any():continue
        ax.barh(np.arange(3),values,left=left,color=color,label=stage,height=.57)
        for j,v in enumerate(values):
            if v:ax.text(left[j]+v/2,j,str(v),ha='center',va='center',fontsize=11)
        left+=values
    ax.set_yticks(range(3),['Diffusion skill\nbaseline','Balanced\nwithout steering','Balanced\nwith value steering']);ax.invert_yaxis()
    ax.set(xlim=(0,24),xticks=range(0,25,4),xlabel='Number of evaluation scenes')
    ax.spines[['top','right','left']].set_visible(False)
    ax.legend(loc='lower left',bbox_to_anchor=(-.24,1.03),ncol=2,frameon=False,fontsize=10)
    fig.text(.08,.08,'All three methods use diffusion grasp proposals and the same KinDER motion-planning skills.',fontsize=10)
    fig.text(.08,.04,'Failures are recorded as observed; no scenes or unsuccessful attempts are removed.',fontsize=9)
    save(fig,'failure_breakdown_scattered')
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2))
    print(f'Saved three PNG/SVG figures and audited summary to {OUT}')

if __name__=='__main__':main()
