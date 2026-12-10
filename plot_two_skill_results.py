"""Plot the saved two-skill PushT held-out CSV summaries."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def load_rows(path):
    with Path(path).open(newline='') as f:
        return list(csv.DictReader(f))


def plot_results(results_dir):
    results_dir=Path(results_dir)
    aggregate=load_rows(results_dir/'aggregate_summary.csv')
    first=load_rows(results_dir/'first_skill_samples.csv')
    second=load_rows(results_dir/'second_skill_rollouts.csv')
    starts=len({r['start_id'] for r in first})
    successes=sum(int(r['skill_b_success']) for r in second)
    trials=len(second)
    ns=[1,2,4,8]
    metrics={}
    for row in aggregate:
        metrics[(int(row['N']),row['metric'])]=(100*float(row['mean']),100*float(row['standard_error']))

    fig,axes=plt.subplots(1,2,figsize=(12,4.8),gridspec_kw={'width_ratios':[1.6,1]})
    ax=axes[0]
    series=[
        ('Unsteered (sample 0)','unsteered_sample0_b_success_rate','#777777','--'),
        ('Learned selector','learned_selected_b_success_rate','#2878B5','-'),
        ('Hand rule','hand_rule_selected_b_success_rate','#F28E2B','-.'),
        ('Empirical oracle','oracle_selected_b_success_rate','#2CA02C',':'),
    ]
    x=np.arange(len(ns))
    for label,key,color,style in series:
        means=np.array([metrics[(n,key)][0] for n in ns])
        errors=np.array([metrics[(n,key)][1] for n in ns])
        ax.errorbar(x,means,yerr=errors,label=label,color=color,linestyle=style,
                    marker='o',linewidth=2,markersize=5,capsize=3)
        for xx,yy in zip(x,means):
            if yy>0: ax.annotate(f'{yy:.2g}%',(xx,yy),xytext=(0,7),textcoords='offset points',
                                 ha='center',fontsize=8,color=color)
    ax.set_xticks(x,ns)
    ax.set_xlabel('First-skill candidates considered (N)')
    ax.set_ylabel('Selected continuation success (%)')
    ax.set_title('Success after the second skill')
    ax.set_ylim(0,1.5)
    ax.set_yticks(np.arange(0,1.51,.25))
    ax.grid(axis='y',alpha=.25)
    ax.legend(frameon=False,fontsize=8,loc='upper left')

    ax=axes[1]
    means=np.array([metrics[(n,'oracle_coverage')][0] for n in ns])
    errors=np.array([metrics[(n,'oracle_coverage')][1] for n in ns])
    bars=ax.bar(x,means,color='#59A14F',alpha=.85)
    ax.errorbar(x,means,yerr=errors,fmt='none',ecolor='#333333',capsize=3,linewidth=1)
    for bar,val in zip(bars,means):
        ax.text(bar.get_x()+bar.get_width()/2,val+.08,f'{val:.2g}%',ha='center',va='bottom',fontsize=9)
    ax.set_xticks(x,ns)
    ax.set_xlabel('First-skill candidates considered (N)')
    ax.set_ylabel('Held-out starts with any successful continuation (%)')
    ax.set_title('Oracle coverage')
    ax.set_ylim(0,3)
    ax.set_yticks(np.arange(0,3.1,.5))
    ax.grid(axis='y',alpha=.25)

    fig.suptitle(f'PushT two-skill experiment: {starts} held-out starts; {successes}/{trials} successful B rollouts',
                 fontsize=13,y=1.02)
    fig.text(.5,-.03,'Error bars show standard error across start states. Oracle uses the same four B trials per candidate and is an empirical upper bound.',
             ha='center',fontsize=8,color='#444444')
    fig.tight_layout()
    output=results_dir/'two_skill_results.png'
    fig.savefig(output,dpi=200,bbox_inches='tight')
    plt.close(fig)
    return output


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--results',default='reslog/pusht_two_skill_100')
    print(plot_results(p.parse_args().results))
