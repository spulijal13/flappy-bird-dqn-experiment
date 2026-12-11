#!/usr/bin/env python3
"""Offline controller selection. No DQN training, checkpoint writes or evaluation leakage.
Run: python src/analyze_controller.py --input results
Requires numpy. Outputs CSV rankings, winner trajectories and JSON configuration.
"""
import argparse
import csv
import itertools
import json
from collections import defaultdict
from pathlib import Path
import numpy as np

ANCHORS = np.array([[1.5,1,.5],[.75,1.75,.5],[.75,1,1.25],[.5,.75,1.75]])
METHODS = ('stage','continuous','outcome')
WINDOWS = (25,50,100,200)
INTERVALS = (1000,2500,5000)
ALPHAS = (.1,.2,.3)
BOUNDS = ((.25,1.5),(.25,1.75),(.25,2),(.5,1.5),(.5,1.75),(.5,2),(.75,1.5),(.75,1.75),(.75,2))


def load_runs(path):
    runs = defaultdict(list)
    def read(handle):
        for row in csv.DictReader(handle):
            if row['event'] != 'episode':
                continue
            key = (row['reward_mode'],row['model'],int(row['training_seed']))
            runs[key].append(tuple(int(row[k]) for k in ('step','episode_steps','episode_pipes')))
    # Only original selection runs: later retraining folders must not change the analysis.
    for folder in ('default_reward','alignment_reward','pipe_reward','survival_reward'):
        for name in sorted((path/folder).glob('*_train.csv')):
            with name.open(encoding='utf-8-sig',newline='') as f: read(f)
    if not runs: raise ValueError('No consolidated training episodes found')
    for key, rows in runs.items():
        rows.sort()
        if any(b[0]<=a[0] for a,b in zip(rows,rows[1:])): raise ValueError(f'Duplicate episode steps: {key}')
    return {k:np.array(v,dtype=int) for k,v in runs.items()}


def observations(rows, window, interval):
    step,length,pipes = rows.T
    features = np.column_stack((length>50,pipes>=1,pipes,pipes==0,pipes==1,pipes>=2,(length<=50)&(pipes==0)))
    cs = np.vstack((np.zeros(7),np.cumsum(features,axis=0)))
    idx=[]; last=0
    for i in range(window-1,len(rows)):
        if step[i]-last>=interval:
            idx.append(i); last=step[i]
    idx=np.array(idx,dtype=int)
    return step[idx],(cs[idx+1]-cs[idx+1-window])/window


def targets(features, method):
    r,q,m,z,one,multi,early=features.T
    if method=='stage':
        stage=np.where(r<.5,0,np.where(q<.5,1,np.where(m<1.5,2,3)))
        return ANCHORS[stage]
    if method=='outcome':
        return np.column_stack((early,z-early,one,multi)) @ ANCHORS
    u=np.clip(r/.5,0,1); v=np.clip(q/.5,0,1); w=np.clip(m-.5,0,1)
    return np.column_stack((1-u,u*(1-v),u*v*(1-w),u*v*w)) @ ANCHORS


def bounded(target, low, high):
    # Scale the anchor deviations around 1, preserving sum=3 and shape.
    # Bounds are ceilings, not a requirement to reach both extremes.
    scale=min((1-low)/.5,(high-1)/.75)
    return 1+(target-1)*scale


def simulate(target, alpha):
    current=np.ones(3); result=[]
    for t in target:
        current=current+alpha*(t-current); result.append(current.copy())
    return np.asarray(result).reshape(-1,3)


def synthetic():
    # Four pure outcomes followed by regression; fixed duration per phase.
    rows=[]; step=0
    for length,pipes in [(40,0),(55,0),(85,1),(160,3),(40,0)]:
        end=step+40000
        while step+length<=end:
            step+=length; rows.append((step,length,pipes))
    return np.array(rows)


def metrics(steps, actual, target):
    if not len(actual): return (0., 2., 0.)
    movement=np.abs(np.diff(np.vstack((np.ones(3),actual)),axis=0)).sum()
    # Compare movement per 10k environment steps, not per update.
    return movement/max(steps[-1],1)*10000, np.abs(actual-target).sum(axis=1).mean(), np.abs(actual-1).sum(axis=1).mean()


def write_csv(path, rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=Path('results'))
    p.add_argument('--output',type=Path,default=Path('reports/controller_analysis'))
    a=p.parse_args(); a.output.mkdir(parents=True,exist_ok=True)
    runs=load_runs(a.input)
    # Preserve the original selection dataset when reading the final results tree.
    selection_rewards={'default','alignment_linear','pipe_quadratic_w0005','survival_exponential_w0025'}
    runs={k:v for k,v in runs.items() if k[0] in selection_rewards}
    print(f'{len(runs)} runs; {sum(map(len,runs.values()))} completed episodes')
    # Select using default models only; selected individual rewards are a separate stress check.
    primary={k:v for k,v in runs.items() if k[0]=='default'}
    if not primary: raise ValueError('Default runs required')
    syn=synthetic(); rankings=[]; cache={}
    for window,interval in itertools.product(WINDOWS,INTERVALS):
        obs={k:observations(v,window,interval) for k,v in runs.items()}
        ss,sf=observations(syn,window,interval)
        for method in METHODS:
            raw={k:(s,targets(f,method)) for k,(s,f) in obs.items()}
            st=targets(sf,method)
            for alpha,(low,high) in itertools.product(ALPHAS,BOUNDS):
                vals=[]; stress=[]
                for k,(s,t) in raw.items():
                    t=bounded(t,low,high); x=simulate(t,alpha)
                    assert np.allclose(x.sum(axis=1),3) and np.all(x>=low-1e-9) and np.all(x<=high+1e-9)
                    (vals if k in primary else stress).append(metrics(s,x,t))
                move,lag,contrast=np.mean(vals,axis=0)
                sm,sl,sc=metrics(ss,simulate(bounded(st,low,high),alpha),bounded(st,low,high))
                # Fixed reference anchors penalize controllers that merely shrink all changes.
                ref=targets(sf,'outcome'); sx=simulate(bounded(st,low,high),alpha)
                synthetic_error=float(np.abs(sx-ref).sum(axis=1).mean())
                # Explicit heuristic, not a prediction of trained performance.
                score=synthetic_error + .25*move + .25*lag + .5*max(0,.4-contrast)
                rankings.append(dict(method=method,window=window,interval=interval,alpha=alpha,low=low,high=high,score=score,historical_movement_per_10k=move,historical_tracking_error=lag,historical_contrast=contrast,synthetic_reference_error=synthetic_error,stress_tracking_error=float(np.mean(stress,axis=0)[1]) if stress else ''))
    rankings.sort(key=lambda r:r['score']); write_csv(a.output/'rankings.csv',rankings)
    winner=rankings[0]; print(json.dumps(winner,indent=2)); print(f'{len(rankings)} candidates tested')
    (a.output/'recommended_config.json').write_text(json.dumps(winner,indent=2)+'\n')
    trajectories=[]
    for k,rows in runs.items():
        s,f=observations(rows,winner['window'],winner['interval']); t=bounded(targets(f,winner['method']),winner['low'],winner['high']); x=simulate(t,winner['alpha'])
        for step,feat,weights,target in zip(s,f,x,t):
            trajectories.append(dict(reward_mode=k[0],model=k[1],seed=k[2],step=int(step),survival_rate=feat[0],first_pipe_rate=feat[1],mean_pipes=feat[2],survival=weights[0],alignment=weights[1],pipe=weights[2],target_survival=target[0],target_alignment=target[1],target_pipe=target[2]))
    write_csv(a.output/'winner_trajectories.csv',trajectories)
    print('Offline ranking only: cannot establish which controller improves DQN learning.')

if __name__=='__main__': main()
