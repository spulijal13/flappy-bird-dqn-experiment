"""Run frozen experiments safely; consolidate CSVs without deleting originals."""
import argparse
import csv
import subprocess
import sys
from pathlib import Path
from dqn import MODEL_CONFIGS
from train import TRAIN_SEEDS, STEPS, load_demonstrations, run_tag, EVAL_EVERY
from rewards import REWARD_MODES, default_models
from evaluate import EVAL_SEED, EVAL_EPISODES


def read(path):
    with path.open(newline='',encoding='utf-8-sig') as f: return list(csv.DictReader(f))


def write_atomic(path, rows):
    fields=list(dict.fromkeys(k for row in rows for k in row))
    tmp=path.with_suffix('.tmp')
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
    tmp.replace(path)


def valid_training(rows, smoke):
    expected=list(range(600,1201,600)) if smoke else list(range(EVAL_EVERY,STEPS+1,EVAL_EVERY))
    return [int(r['step']) for r in rows if r['event']=='validation']==expected


def valid_eval(rows, smoke):
    n=2 if smoke else EVAL_EPISODES
    episodes=[r for r in rows if r['record_type']=='episode']
    summaries=[r for r in rows if r['record_type']=='summary']
    return (len(episodes)==n and len(summaries)==1 and sorted(int(r['seed']) for r in episodes)==list(range(EVAL_SEED,EVAL_SEED+n)) and int(summaries[0]['eval_episodes'])==n and int(summaries[0]['eval_seed'])==EVAL_SEED)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--smoke',action='store_true'); p.add_argument('--reward',choices=REWARD_MODES,default='default'); p.add_argument('--model',choices=MODEL_CONFIGS)
    a=p.parse_args(); models=(a.model,) if a.model else default_models(a.reward)
    if any(m not in default_models(a.reward) for m in models): p.error('Model not registered for this reward')
    tag=run_tag(a.reward,a.smoke); seeds=(123,) if a.smoke else TRAIN_SEEDS
    cp=Path('checkpoints')/tag; out=Path('results')/tag; out.mkdir(parents=True,exist_ok=True)
    n=2 if a.smoke else EVAL_EPISODES
    for model in models:
        train_path=out/f'{model}_train.csv'; eval_path=out/f'{model}_eval.csv'
        old_train=read(train_path) if train_path.exists() else []; old_eval=read(eval_path) if eval_path.exists() else []
        all_train=[]; all_eval=[]
        for seed in seeds:
            prefix=f'{model}_seed{seed}'; log=out/f'{prefix}_train.csv'; best,last=(cp/f'{prefix}_{k}.pt' for k in ('best','last'))
            flags=['--model',model,'--seed',str(seed),'--reward',a.reward]+(['--smoke'] if a.smoke else [])
            meta=dict(reward_mode=a.reward,model=model,training_seed=seed)
            def select(rows): return [r for r in rows if r['model']==model and r['reward_mode']==a.reward and int(r['training_seed'])==seed]
            rows=select(old_train)
            if rows or log.exists() or best.exists() or last.exists():
                if not rows and log.exists(): rows=read(log)
                if not (best.exists() and last.exists() and valid_training(rows,a.smoke)): raise RuntimeError(f'Partial or inconsistent training: {prefix}; inspect before restarting')
                print(f'Skipping completed training: {prefix}',flush=True)
            else:
                if MODEL_CONFIGS[model][0]: load_demonstrations()
                subprocess.run([sys.executable,'train.py',*flags],check=True); rows=read(log)
                if not valid_training(rows,a.smoke): raise RuntimeError(f'Incomplete training: {prefix}')
            all_train.extend(dict(r,**meta) for r in rows)
            for kind in ('best','last'):
                erows=[r for r in select(old_eval) if r['checkpoint_type']==kind]
                stem=f'{prefix}_{kind}_eval_seed{EVAL_SEED}_n{n}'
                ep=out/f'{stem}.csv'; summary=out/f'{stem}_summary.csv'
                def raw_eval():
                    return [dict(r,record_type='episode') for r in read(ep)]+[dict(r,record_type='summary') for r in read(summary)]
                if not erows and ep.exists() and summary.exists(): erows=raw_eval()
                if erows:
                    if not valid_eval(erows,a.smoke): raise RuntimeError(f'Invalid evaluation: {stem}')
                    print(f'Skipping completed evaluation: {prefix} {kind}',flush=True)
                else:
                    if ep.exists() or summary.exists(): raise RuntimeError(f'Partial evaluation: {stem}; inspect before restarting')
                    subprocess.run([sys.executable,'evaluate.py',*flags,'--checkpoint',kind],check=True); erows=raw_eval()
                    if not valid_eval(erows,a.smoke): raise RuntimeError(f'Incomplete evaluation: {stem}')
                all_eval.extend(dict(r,**meta,checkpoint_type=kind) for r in erows)
        write_atomic(train_path,all_train); write_atomic(eval_path,all_eval)
        # Preserve original CSVs outside the active results tree. Never overwrite archived files.
        archive=Path('archive/raw_results')/tag; archive.mkdir(parents=True,exist_ok=True)
        for seed in seeds:
            prefix=f'{model}_seed{seed}'
            paths=[out/f'{prefix}_train.csv']
            for kind in ('best','last'):
                stem=f'{prefix}_{kind}_eval_seed{EVAL_SEED}_n{n}'
                paths.extend((out/f'{stem}.csv',out/f'{stem}_summary.csv'))
            for path in paths:
                dest=archive/path.name
                if path.exists() and not dest.exists(): path.rename(dest)
        print(f'Consolidated {model}: {train_path}, {eval_path}',flush=True)
    print(f'All runs complete: {out}',flush=True)

if __name__=='__main__': main()
