"""Merge trusted individual demonstration pickles and report dataset statistics."""
import argparse
import csv
import hashlib
import pickle
from pathlib import Path
from statistics import mean, median, pstdev


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('data/demonstrations'))
    p.add_argument('--folders', nargs='+', default=['a_epi', 'b_epi', 's_epi'])
    p.add_argument('--output', type=Path, default=Path('data/demonstrations/human_demos_all.pkl'))
    p.add_argument('--min-pipes', type=int, default=10)
    a = p.parse_args()
    report = a.output.with_suffix('.csv')
    if a.output.exists() or report.exists():
        p.error('Output already exists. Choose a new --output filename.')
    rows, episodes, seen = [], [], set()
    shape = None
    for folder in a.folders:
        files = sorted((a.root / folder).glob('episode_*.pkl'))
        if not files:
            p.error(f'No episode files in {a.root / folder}')
        for path in files:
            raw = path.read_bytes()
            digest = hashlib.sha256(raw).hexdigest()
            if digest in seen:
                raise ValueError(f'Byte-identical duplicate: {path}')
            seen.add(digest)
            ep = pickle.loads(raw)  # trusted teammate files only
            ts = ep['transitions']
            if not ts or len(ts) != ep['steps'] or not ts[-1][4] or any(t[4] for t in ts[:-1]):
                raise ValueError(f'Invalid episode length or termination: {path}')
            for s, act, r, ns, done in ts:
                if shape is None:
                    shape = getattr(s, 'shape', (len(s),))
                if getattr(s, 'shape', (len(s),)) != shape or getattr(ns, 'shape', (len(ns),)) != shape or act not in (0, 1):
                    raise ValueError(f'Incompatible observation or action: {path}')
            pipes = sum(float(t[2]) >= .9 for t in ts)
            if pipes != ep['pipes_passed'] or abs(sum(float(t[2]) for t in ts)-ep['reward']) > .001:
                raise ValueError(f'Reward or pipe count mismatch: {path}')
            if pipes < a.min_pipes:
                print(f'Skipped {path}: {pipes} pipes')
                continue
            flaps = sum(int(t[1]) for t in ts)
            rows.append(dict(player=folder, file=path.name, pipes=pipes, steps=len(ts), reward=ep['reward'], flaps=flaps, flap_rate=flaps/len(ts)))
            episodes.append(ep)
    if not episodes:
        p.error('No qualifying episodes')
    def summarize(label, rr):
        if not rr:
            print(f'{label}: no qualifying episodes'); return
        scores = [r['pipes'] for r in rr]
        steps = sum(r['steps'] for r in rr)
        flaps = sum(r['flaps'] for r in rr)
        print(f'{label}: {len(rr)} episodes, {steps} transitions, pipes mean={mean(scores):.2f}, median={median(scores):.2f}, SD={pstdev(scores):.2f}, min={min(scores)}, max={max(scores)}, mean steps={steps/len(rr):.2f}, flaps={flaps}, flap rate={flaps/steps:.2%}')
    for folder in a.folders:
        summarize(folder, [r for r in rows if r['player']==folder])
    summarize('ALL', rows)
    transitions = [t for ep in episodes for t in ep['transitions']]
    data = dict(transitions=transitions, episode_rewards=[e['reward'] for e in episodes], episode_pipes=[e['pipes_passed'] for e in episodes], episode_steps=[e['steps'] for e in episodes], num_episodes=len(episodes), num_transitions=len(transitions))
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open('xb') as f:
        pickle.dump(data, f)
    with report.open('x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f'Saved {a.output} and {report}; original files unchanged.')

if __name__ == '__main__':
    main()
