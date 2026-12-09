"""Record the first three held-out scenes, including failures, for each method."""
import argparse,json
from pathlib import Path
import numpy as np
import imageio.v2 as iio
from PIL import Image,ImageDraw
from retrieval_skills import make_env,execute

parser=argparse.ArgumentParser();parser.add_argument('--results',default='results_v2');args=parser.parse_args()
out=Path(args.results);dest=out/'videos';dest.mkdir(exist_ok=True)
rows=json.loads((out/'metrics.json').read_text());config=json.loads((out/'config.json').read_text());obstructions=config.get('obstructions',1);env=make_env(obstructions,config.get("layout","random"));manifest=[]
for method,slug in [('Diffusion skill baseline','diffusion_baseline'),('Balanced without steering','without_steering'),('Balanced with value steering','with_steering')]:
    path=dest/f'{slug}.mp4';count=0
    with iio.get_writer(path,fps=20,codec='libx264',pixelformat='yuv420p') as writer:
        for seed in [10000,10001,10002]:
            row=next(r for r in rows if r['seed']==seed and r['method']==method)
            s,_=env.reset(seed=seed)
            if seed==10000:iio.imwrite(dest/f'{slug}_initial.png',env.render())
            def frame(state,phase,done):
                global count
                im=Image.fromarray(env.render()).convert('RGB');im.thumbnail((640,640));canvas=Image.new('RGB',(640,736),'white');canvas.paste(im,((640-im.width)//2,96))
                draw=ImageDraw.Draw(canvas);draw.text((12,10),method,fill='black');draw.text((12,30),f'{obstructions} obstacles | Scene {seed} | Grasp side {row["side"]} | {phase}',fill='black');draw.text((12,50),f'Actual retrieval success: {done}',fill='black');draw.text((12,70),'Diffusion grasp proposals + KinDER motion-planning skills',fill='black')
                arr=np.asarray(canvas);writer.append_data(arr);count+=1
                return arr
            result,actions,states=execute(env,s,row['side'],frame)
            assert result['success']==row['success'] and result['reason']==row['reason']
            last=frame(states[-1],result['reason'],result['success'])
            for _ in range(30):writer.append_data(last);count+=1
            if seed==10000:iio.imwrite(dest/f'{slug}_final.png',last)
    with iio.get_reader(path) as reader:
        assert reader.count_frames()==count
        assert reader.get_data(count-1).shape==(736,640,3)
    manifest.append(dict(file=path.name,frames=count,fps=20,seeds=[10000,10001,10002],method=method))
    print(path,count,'verified frames',flush=True)
env.close();(dest/'manifest.json').write_text(json.dumps(manifest,indent=2))
