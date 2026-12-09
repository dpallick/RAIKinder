"""Fill in every random-layout obstacle count, retaining completed experiments."""
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import json

ROOT=Path(__file__).resolve().parent
FOLDERS={n:ROOT/('results_v2' if n==1 else f'results_o{n}') for n in range(1,11)}
METHODS=['Diffusion skill baseline','Balanced without steering','Balanced with value steering']

def validated(n):
    folder=FOLDERS[n]
    if not (folder/'metrics.json').exists():return False
    c=json.loads((folder/'config.json').read_text());rows=json.loads((folder/'metrics.json').read_text())
    assert c.get('obstructions',1)==n and c.get('layout','random')=='random'
    assert c['scenes']==80 and c['evaluation']==24
    for method in METHODS:
        group=[r for r in rows if r['method']==method]
        assert len(group)==24 and {r['seed'] for r in group}==set(range(10000,10024))
    return True

def run(n):
    folder=FOLDERS[n];folder.mkdir(exist_ok=True)
    print(f'Starting {n} obstacles',flush=True)
    with (folder/'run.log').open('w') as log:
        subprocess.run([sys.executable,str(ROOT/'skill_experiment.py'),'--obstructions',str(n),'--layout','random','--output',str(folder)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True,env={**os.environ,'MPLCONFIGDIR':f'/tmp/rai-mpl-{n}'})
    assert validated(n)
    print(f'Completed {n} obstacles',flush=True)

if __name__=='__main__':
    missing=[n for n in FOLDERS if not validated(n)]
    print('Missing counts:',missing,flush=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        tasks={pool.submit(run,n):n for n in missing}
        for task in as_completed(tasks):task.result()
    print('All ten counts validated',flush=True)
