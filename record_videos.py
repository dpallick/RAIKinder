"""Replay saved policies on a common held-out scene, recording every step."""
import argparse
import json
from pathlib import Path
import imageio.v2 as iio
from PIL import Image, ImageDraw
from experiment import features, net, potential, np, torch, kinder


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--results',default='results')
    p.add_argument('--seed',type=int,default=10000)
    args=p.parse_args()
    root=Path(args.results);out=root/'videos';out.mkdir(exist_ok=True)
    cfg=json.loads((root/'config.json').read_text())
    saved=torch.load(root/'models.pt',map_location='cpu',weights_only=True)
    critic=net(17,1);critic.load_state_dict(saved['critic']);critic.eval()
    denoise=net(18,5);denoise.load_state_dict(saved['diffusion']);denoise.eval()
    betas=torch.linspace(.0001,.08,32);alpha=1-betas;ab=alpha.cumprod(0)
    kinder.register_all_environments()
    env=kinder.make('kinder/ClutteredRetrieval2D-o1-v0',allow_state_access=True,render_mode='rgb_array').unwrapped
    metadata=[]
    for slug,label,n,steer in [('diffusion_baseline','Diffusion baseline (N=1)',1,False),('without_steering','Without steering (random of N)',cfg['candidates'],False),('with_steering','With value steering',cfg['candidates'],True)]:
        torch.manual_seed(args.seed);rng=np.random.default_rng(args.seed)
        s,_=env.reset(seed=args.seed);initial=potential(features(env,s));done=False;frames=0
        path=out/f'{slug}_seed{args.seed}.mp4'
        def frame(step):
            im=Image.fromarray(env.render()).convert('RGB');im.thumbnail((640,640))
            canvas=Image.new('RGB',(640,704),'white');canvas.paste(im,((640-im.width)//2,64))
            draw=ImageDraw.Draw(canvas);draw.text((16,12),label,fill='black')
            draw.text((16,34),f'Scene {args.seed} | Step {step} | Success: {done}',fill='black')
            return np.asarray(canvas)
        with iio.get_writer(path,fps=20,codec='libx264',pixelformat='yuv420p') as writer:
            writer.append_data(frame(0));frames+=1
            for chunk in range(cfg['horizon']):
                ctx=((torch.tensor(features(env,s))-saved['mean'])/saved['std']).repeat(n,1)
                z=torch.randn(n,5)
                with torch.no_grad():
                    for t in reversed(range(32)):
                        eps=denoise(torch.cat([ctx,z,torch.full((n,1),t/31)],1))
                        z=(z-betas[t]/(1-ab[t]).sqrt()*eps)/alpha[t].sqrt()
                        if t:z+=betas[t].sqrt()*torch.randn_like(z)
                    z=z.clamp(-1,1);score=critic(torch.cat([ctx,z],1)).flatten()
                idx=int(score.argmax()) if steer else int(rng.integers(n))
                action=(env.action_space.low+(z[idx].numpy()+1)*.5*(env.action_space.high-env.action_space.low)).astype(np.float32)
                env.set_state(s.copy())
                for _ in range(cfg['chunk']):
                    s,_,done,_,_=env.step(action)
                    writer.append_data(frame(frames));frames+=1
                    if done:break
                if done:break
        progress=float(potential(features(env,s))-initial)
        previous=[r for r in json.loads((root/'metrics.json').read_text()) if r['seed']==args.seed and r['method']==label]
        if previous:
            assert np.isclose(progress,previous[0]['progress'],atol=1e-5), (label,progress,previous)
            assert bool(done)==previous[0]['success']
        with iio.get_reader(path) as reader:
            assert reader.count_frames()==frames
            assert reader.get_data(0).shape==(704,640,3)
        metadata.append(dict(file=path.name,seed=args.seed,method=label,frames=frames,fps=20,success=bool(done),progress=progress))
        print(path,frames,'frames; replay verified',flush=True)
    env.close()
    (out/f'manifest_seed{args.seed}.json').write_text(json.dumps(metadata,indent=2))

if __name__=='__main__':main()
