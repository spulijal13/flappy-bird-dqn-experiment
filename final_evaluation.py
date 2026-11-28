"""Fresh evaluation of frozen checkpoints. Run from project root; never trains."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from dqn import DQNAgent, MODEL_CONFIGS
from train import evaluate_agent, set_seed, run_tag, TRAIN_SEEDS, STEPS, MAX_EPISODE_STEPS

REWARDS = ('default', 'combined_fixed', 'combined_adaptive')
KINDS = ('best', 'last')
SEED = 30000
N = 500
KEYS = ['reward_mode', 'model', 'training_seed', 'checkpoint']


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_csv(df, path):
    tmp = path.with_suffix('.tmp')
    df.to_csv(tmp, index=False)
    tmp.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--smoke', action='store_true', help='One existing checkpoint, two fresh games, separate output')
    a = p.parse_args()
    n = 2 if a.smoke else N
    out = Path('final_evaluation_smoke' if a.smoke else 'final_evaluation')
    jobs = [(r,m,s,k,Path('checkpoints')/run_tag(r)/f'{m}_seed{s}_{k}.pt')
            for r in REWARDS for m in MODEL_CONFIGS for s in TRAIN_SEEDS for k in KINDS]
    if a.smoke:
        jobs = jobs[:1]
    missing = [str(j[-1]) for j in jobs if not j[-1].is_file()]
    if missing:
        raise FileNotFoundError('Missing checkpoints:\n'+'\n'.join(missing))
    out.mkdir(exist_ok=True)
    raw = out/'per_checkpoint'; raw.mkdir(exist_ok=True)
    frames = []
    for i,(r,m,s,k,path) in enumerate(jobs,1):
        h = digest(path)
        dest = raw/f'{r}_{m}_{s}_{k}.csv'
        set_seed(SEED)
        agent, meta = DQNAgent.from_checkpoint(path)
        expected = dict(model=m,seed=s,run_tag=run_tag(r),checkpoint_type=k,reward_mode=r)
        if any(meta.get(key)!=value for key,value in expected.items()):
            raise ValueError(f'Metadata mismatch: {path}')
        step = agent.training_steps
        if not (0 < step <= STEPS) or (k=='last' and step!=STEPS):
            raise ValueError(f'Invalid checkpoint step: {path}')
        if dest.exists():
            df = pd.read_csv(dest)
            checks = dict(reward_mode=r,model=m,training_seed=s,checkpoint=k,training_steps=step,checkpoint_sha256=h)
            if len(df)!=n or list(df.eval_seed)!=list(range(SEED,SEED+n)) or any(not df[key].eq(value).all() for key,value in checks.items()):
                raise ValueError(f'Invalid cached evaluation: {dest}')
        else:
            x = evaluate_agent(agent,n,SEED,MAX_EPISODE_STEPS)
            df = pd.DataFrame(dict(reward_mode=r,model=m,training_seed=s,checkpoint=k,training_steps=step,
                checkpoint_sha256=h,eval_seed=range(SEED,SEED+n),pipes=x['scores'],raw_reward=x['rewards'],steps=x['lengths'],capped=x['capped']))
            atomic_csv(df,dest)
        del agent
        frames.append(df)
        print(f'[{i}/{len(jobs)}] {r} {m} {s} {k}: {df.pipes.mean():.3f}',flush=True)
    all_games = pd.concat(frames,ignore_index=True)
    atomic_csv(all_games,out/'episodes.csv')
    rows=[]
    for key,g in all_games.groupby(KEYS,sort=False):
        x=g.pipes
        rows.append(dict(zip(KEYS,key),mean_pipes=x.mean(),median_pipes=x.median(),max_pipes=x.max(),std_pipes=x.std(ddof=0),capped_episodes=g.capped.sum(),**{f'rate_{j}':(x>=j).mean() for j in (1,3,5,10)}))
    seeds=pd.DataFrame(rows); atomic_csv(seeds,out/'seed_summary.csv')
    if a.smoke: return
    group=['reward_mode','model','checkpoint']
    summary=seeds.groupby(group).agg(mean_pipes=('mean_pipes','mean'),seed_sd=('mean_pipes','std'),worst_seed=('mean_pipes','min'),max_pipes=('max_pipes','max'),**{f'rate_{j}':(f'rate_{j}','mean') for j in (1,3,5,10)}).reset_index()
    atomic_csv(summary,out/'condition_summary.csv')
    atomic_csv(summary.groupby(['reward_mode','checkpoint']).mean(numeric_only=True).reset_index(),out/'aggregate_summary.csv')
    pairs=[]
    for (m,k),g in seeds.groupby(['model','checkpoint']):
        wide=g.pivot(index='training_seed',columns='reward_mode',values='mean_pipes')
        for r,b in [('combined_adaptive','default'),('combined_adaptive','combined_fixed'),('combined_fixed','default')]:
            d=wide[r]-wide[b]; count=len(d); mean=d.mean(); sd=d.std(ddof=1); se=sd/np.sqrt(count); half=t.ppf(.975,count-1)*se
            # Exact paired sign-flip test (two-sided); assumes exchangeability under null.
            from itertools import product
            null=np.array([np.mean(d.to_numpy()*sign) for sign in product((-1,1),repeat=count)])
            pv=float(np.mean(np.abs(null)>=abs(mean)-1e-12))
            pairs.append(dict(model=m,checkpoint=k,reward=r,reference=b,n=count,mean_difference=mean,ci_low=mean-half,ci_high=mean+half, wins=int((d>0).sum()),ties=int((d==0).sum()),sign_flip_p=pv))
    paired=pd.DataFrame(pairs)
    # Holm adjustment across all reported pairwise tests.
    order=np.argsort(paired.sign_flip_p.to_numpy()); adj=np.empty(len(order)); running=0
    for rank,idx in enumerate(order):
        running=max(running,(len(order)-rank)*paired.sign_flip_p.iloc[idx]); adj[idx]=min(1,running)
    paired['holm_p']=adj; atomic_csv(paired,out/'paired_comparisons.csv')
    for k in KINDS:
        fig,ax=plt.subplots(figsize=(10,5)); x=np.arange(len(MODEL_CONFIGS))
        for i,r in enumerate(REWARDS):
            g=summary[(summary.reward_mode==r)&(summary.checkpoint==k)].set_index('model').loc[list(MODEL_CONFIGS)]
            ax.bar(x+(i-1)*.25,g.mean_pipes,.25,yerr=g.seed_sd,capsize=3,label=r)
        ax.set_xticks(x,list(MODEL_CONFIGS)); ax.set_ylabel('Mean pipes (error bars: seed SD)'); ax.set_title(f'Fresh evaluation: {k} checkpoint'); ax.legend(); fig.tight_layout(); fig.savefig(out/f'{k}_performance.png',dpi=180); plt.close(fig)
    curves=[]
    for r in REWARDS:
        for m in MODEL_CONFIGS:
            path=Path('results')/run_tag(r)/f'{m}_train.csv'
            df=pd.read_csv(path); df=df[df.event=='validation'].copy()
            if len(df)!=len(TRAIN_SEEDS)*20: raise ValueError(f'Unexpected validation count: {path}')
            df['reward_mode']=r; df['model']=m; curves.append(df)
    v=pd.concat(curves); c=v.groupby(['reward_mode','model','step']).eval_mean_pipes.agg(['mean','std']).reset_index(); atomic_csv(c,out/'learning_curves.csv')
    for m in MODEL_CONFIGS:
        fig,ax=plt.subplots(figsize=(8,5))
        for r in REWARDS:
            g=c[(c.model==m)&(c.reward_mode==r)]; x=g.step.to_numpy(); y=g['mean'].to_numpy(); sd=g['std'].to_numpy(); line,=ax.plot(x,y,label=r); ax.fill_between(x,y-sd,y+sd,alpha=.15,color=line.get_color())
        ax.set(xlabel='Training steps',ylabel='Validation mean pipes',title=m+' (bands: seed SD)'); ax.legend(); fig.tight_layout(); fig.savefig(out/f'learning_{m}.png',dpi=180); plt.close(fig)
    print(f'Complete: {len(all_games)} fresh episodes in {out}',flush=True)

if __name__=='__main__': main()
