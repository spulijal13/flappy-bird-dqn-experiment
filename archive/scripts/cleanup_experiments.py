"""Run from the repository root. Dry run by default; --apply makes changes."""
import argparse
import csv
import re
import shutil
from pathlib import Path

KEEP = {
    'v3_frozen_default': ('baseline', 'demos', 'success', 'success_combined'),
    'v3_frozen_survival_exponential_w0025': ('baseline',),
    'v3_frozen_alignment_linear': ('baseline',),
    'v3_frozen_pipe_quadratic_w0005': ('baseline',),
}
SEEDS = (123, 456, 789, 1024, 2026)


def read(path):
    with path.open(newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        return list(reader.fieldnames or []), list(reader)


def merge(paths):
    fields, rows = [], []
    for path, metadata in paths:
        columns, data = read(path)
        if not data:
            raise ValueError(f'Empty CSV: {path}')
        for key in [*metadata, *columns]:
            if key not in fields:
                fields.append(key)
        for row in data:
            for key, value in metadata.items():
                if key in row and str(row[key]) != str(value):
                    raise ValueError(f'Metadata conflict: {path}: {key}')
            rows.append({**row, **metadata})
    return fields, rows


def write(path, table):
    fields, rows = table
    with path.open('x', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    root = Path.cwd()
    results = root / 'results'
    checkpoints = root / 'checkpoints'
    if not results.is_dir():
        raise SystemExit('Run from repository root (results/ missing).')
    moves, outputs = [], []
    for tag, models in KEEP.items():
        folder = results / tag
        if not folder.is_dir():
            raise SystemExit(f'Missing retained results: {folder}')
        raw = root / 'archive' / 'raw_results' / tag
        for model in models:
            train_out = folder / f'{model}_train.csv'
            eval_out = folder / f'{model}_eval.csv'
            if train_out.exists() or eval_out.exists():
                if train_out.exists() and eval_out.exists() and not any(folder.glob(f'{model}_seed[0-9]*.csv')):
                    print(f'Already consolidated: {tag}/{model}')
                    continue
                raise SystemExit(f'Partial consolidation or existing output: {tag}/{model}')
            train, evaluation = [], []
            for seed in SEEDS:
                prefix = f'{model}_seed{seed}'
                meta = {'reward_mode': tag.removeprefix('v3_frozen_'), 'model': model, 'training_seed': seed}
                train.append((folder / f'{prefix}_train.csv', meta))
                for kind in ('best', 'last'):
                    base = f'{prefix}_{kind}_eval_seed20000_n100'
                    for suffix, row_type in (('.csv', 'episode'), ('_summary.csv', 'summary')):
                        evaluation.append((folder / (base + suffix), {**meta, 'checkpoint_type': kind, 'record_type': row_type}))
            train_table, eval_table = merge(train), merge(evaluation)
            if len(eval_table[1]) != 1010:
                raise ValueError(f'Expected 1010 evaluation rows: {tag}/{model}')
            outputs.extend([(train_out, train_table), (eval_out, eval_table)])
            for source, _ in train + evaluation:
                moves.append((source, raw / source.name))
            print(f'{tag}/{model}: {len(train_table[1])} training rows, {len(eval_table[1])} evaluation rows')
    for directory in (results, checkpoints):
        if not directory.is_dir():
            print(f'Warning: {directory.name}/ missing; skipping')
            continue
        for folder in sorted(directory.iterdir()):
            if folder.is_dir() and folder.name not in KEEP and (folder.name.startswith('v3_frozen_') or folder.name in ('v2', 'v3') or 'smoke' in folder.name):
                moves.append((folder, root / 'archive' / directory.name / folder.name))
    for source, dest in moves:
        if not source.exists() or dest.exists():
            raise SystemExit(f'Missing source or archive conflict: {source} -> {dest}')
    for source, dest in moves:
        if source.is_dir():
            print(f'Archive: {source.relative_to(root)} -> {dest.relative_to(root)}')
    print(f'{len(outputs)} new CSVs; {len(moves)} archive moves.')
    if not args.apply:
        print('Dry run only. Use --apply to execute.')
        return
    # Write and verify all consolidated outputs before moving any original.
    for path, table in outputs:
        write(path, table)
        if len(read(path)[1]) != len(table[1]):
            raise RuntimeError(f'Output verification failed: {path}')
    for source, dest in moves:
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(source), str(dest))
    print('Finished. Original CSVs and rejected experiment folders are preserved in archive/.')


if __name__ == '__main__':
    main()
