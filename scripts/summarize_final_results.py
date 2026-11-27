#!/usr/bin/env python3
"""Summarize the retained course Test runs and the locked held-out evaluation."""

from dataclasses import asdict
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from ds340w_repro.checkpoints import PredictionRecord
from ds340w_repro.statistics import paired_bootstrap_accuracy_difference, wilson_interval


def read(path):
    return json.loads((ROOT/path).read_text(encoding='utf-8'))


def run(name, rank, seed, mode, records):
    manifest = read(f'data/manifests/retained-{name}.json')
    retained = Path(manifest['artifact_path'])
    if retained.is_dir():
        predictions = retained/'predictions.jsonl'
    else:
        predictions = ROOT/f'data/results/{name}/predictions.jsonl'
    if not predictions.exists() and seed == 42:
        pair = next(p for p in records if p['rank'] == rank)
        raw = pair['original' if mode == 'original' else 'modified']['predictions']
    else:
        raw = [json.loads(line) for line in predictions.read_text(encoding='utf-8').splitlines()]
    correct = sum(r['prediction'] == r['label'] for r in raw)
    if (len(raw) != 436 or len({r['test_id'] for r in raw}) != 436 or manifest['status'] != 'verified'
            or manifest['final_unseen_accessed'] is not False or correct != manifest['correct_count']):
        raise ValueError(f'Unverified or inconsistent Test result: {name}')
    ci = wilson_interval(correct, len(raw))
    return {'experiment_id':name, 'rank':rank, 'seed':seed, 'mode':mode,
            'correct_count':correct, 'rows':len(raw), 'accuracy_percent':100*correct/len(raw),
            'wilson_95_percent':[100*ci.lower,100*ci.upper], 'checkpoint_step':manifest['checkpoint_step'],
            'runtime_minutes':manifest['original_process_wall_seconds']/60}, [PredictionRecord(**r) for r in raw]


def main():
    comparison = read('data/results/scaling-comparison/comparison.json')
    runs, predictions = {}, {}
    for rank in (2,4,8,16):
        original = 'baseline-r8-lr1e-4-eb16' if rank == 8 else f'rank-r{rank}'
        for name, mode in [(original,'original'), (f'scaling-r{rank}-seed42','modified')]:
            runs[name], predictions[name] = run(name, rank, 42, mode, comparison['runs'])
    for rank in (8,16):
        for seed in (17,23):
            name = f'confirmation-r{rank}-seed{seed}'
            runs[name], predictions[name] = run(name,rank,seed,'original',comparison['runs'])
    by_seed = []
    for rank in (8,16):
        selected = sorted((r for r in runs.values() if r['mode']=='original' and r['rank']==rank),key=lambda r:r['seed'])
        accuracy = [r['accuracy_percent'] for r in selected]
        by_seed.append({'rank':rank, 'seeds':[r['seed'] for r in selected],
                        'correct_counts':[r['correct_count'] for r in selected],
                        'mean_accuracy_percent':statistics.mean(accuracy),'sample_sd_pp':statistics.stdev(accuracy)})
    bootstrap = {}
    for rank in (2,4,16):
        ci = paired_bootstrap_accuracy_difference(predictions['baseline-r8-lr1e-4-eb16'], predictions[f'rank-r{rank}'])
        bootstrap[str(rank)] = asdict(ci)
    result = {'course_test_runs':list(runs.values()), 'original_confirmations':by_seed,
              'paired_bootstrap_vs_original_rank8_proportions':bootstrap,
              'total_training_process_hours':sum(r['runtime_minutes'] for r in runs.values())/60,
              'final_validation_unseen':read('data/results/final-evaluation/summary.json')}
    path = ROOT/'data/results/final-evaluation/project-summary.json'
    path.write_text(json.dumps(result, indent=2, sort_keys=True)+'\n',encoding='utf-8',newline='\n')
    print(json.dumps({'confirmations':by_seed,'paired_intervals':bootstrap,
                      'training_process_hours':result['total_training_process_hours']}, indent=2))


if __name__ == '__main__':
    main()
