#!/usr/bin/env python3
"""Lock and evaluate the preselected original LoRA checkpoints on Validation (Unseen)."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from ds340w_repro.advance_fixed_cell import _select_rank, _verified_result
from ds340w_repro.config_schema import ResolvedConfig
from ds340w_repro.data.create_sst2_split import PRIVATE_INDICES_FILENAME
from ds340w_repro.data.materialize_sst2 import load_local_pinned_sst2
from ds340w_repro.run_opendelta import prepare_execution_tree, verify_model_snapshot_binding
from ds340w_repro.statistics import wilson_interval
from collect_retained_result import _predict_test

MANIFESTS = ROOT / 'data/manifests'
LOCK = MANIFESTS / 'FINAL_EVAL_LOCK.json'
TAG = 'final-eval-lock'
RECOVERY_LOCK = MANIFESTS / 'FINAL_EVAL_RECOVERY_LOCK.json'
RECOVERY_TAG = 'final-eval-recovery'
PUBLIC_RESULT = ROOT / 'data/results/final-evaluation/summary.json'
PRIVATE = Path.home() / '.local/share/ds340w-private'
LEDGER = PRIVATE / 'final-evaluation-attempt.json'
COMMAND = 'python scripts/final_evaluation.py evaluate'
RANK_RUNS = {2:'rank/rank-r2', 4:'rank/rank-r4', 8:'baseline/baseline-r8-lr1e-4-eb16', 16:'rank/rank-r16'}


def git(*args):
    return subprocess.check_output(['git', '-C', str(ROOT), *args], text=True).strip()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write_new(path, payload):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(payload, stream, indent=2, sort_keys=True)
        stream.write('\n')


def verify_run(relative):
    path = ROOT / f'configs/resolved/{relative}.json'
    name = path.stem
    return _verified_result(manifest_path=MANIFESTS / f'retained-{name}.json',
                            config_path=path, expected_experiment_id=name)


def evidence():
    sweep = {rank: verify_run(rel) for rank, rel in RANK_RUNS.items()}
    counts = {rank: result['correct_count'] for rank, result in sweep.items()}
    selected = _select_rank(counts)
    selection = read(MANIFESTS / 'rank-selection.json')
    if (selection['selected_rank'] != selected or selected != 16
            or selection['selected_checkpoint_sha256'] != sweep[selected]['artifact_directory_sha256']):
        raise ValueError('The selected checkpoint must match the predeclared rank decision')
    confirmed = {f'{rank}/{seed}': verify_run(f'confirmation/confirmation-r{rank}-seed{seed}')
                 for rank in (8, selected) for seed in (17, 23)}
    candidates = [{'role': role, 'rank': rank, 'seed': 42, 'config': RANK_RUNS[rank],
                   'config_sha256': sweep[rank]['config_sha256'],
                   'checkpoint_step': sweep[rank]['checkpoint_step'],
                   'artifact_directory_sha256': sweep[rank]['artifact_directory_sha256']}
                  for role, rank in [('baseline', 8), ('selected_rank', selected)]]
    return {'candidates': candidates, 'sweep_correct': {str(r): n for r, n in counts.items()},
            'confirmation_correct': {key: row['correct_count'] for key, row in confirmed.items()},
            'source_lock_sha256': digest(MANIFESTS/'source-lock.json'),
            'patch_series_sha256': digest(ROOT/'patches/series.json'),
            'split_manifest_sha256': digest(MANIFESTS/'sst2-split-manifest.json'),
            'test_indices_sha256': digest(MANIFESTS/'sst2-test-indices.json')}


def require_clean():
    if git('status', '--porcelain=v1', '--untracked-files=all'):
        raise RuntimeError('Commit the code and evidence before the final evaluation')


def commitment():
    value = read(MANIFESTS / 'sst2-validation-commitment.json')
    if value != read(MANIFESTS / 'sst2-split-manifest.json')['partitions']['Validation (Unseen)']:
        raise ValueError('Public commitments disagree')
    return value


def build_lock():
    require_clean()
    if LEDGER.exists() or PUBLIC_RESULT.exists() or git('tag', '--list', TAG):
        raise FileExistsError('A final session or tag already exists')
    materials = evidence()
    write_new(LOCK, {**materials, 'schema_version': 1, 'locked': True,
                     'git_commit': git('rev-parse', 'HEAD'),
                     'created_at_utc': datetime.now(timezone.utc).isoformat(),
                     'private_unseen_indices_sha256': commitment()['sha256'],
                     'resolved_config_sha256': [c['config_sha256'] for c in materials['candidates']],
                     'evaluation_command': COMMAND})


def build_recovery_lock():
    require_clean()
    original = read(LOCK)
    if (not LEDGER.exists() or PUBLIC_RESULT.exists() or git('tag', '--list', RECOVERY_TAG)
            or read(LEDGER).get('lock_commit') != git('rev-parse', f'{TAG}^{{commit}}')
            or read(LEDGER).get('lock_sha256') != digest(LOCK)):
        raise ValueError('Recovery requires the failed original session and no published score')
    materials = evidence()
    if any(original.get(key) != value for key, value in materials.items()):
        raise ValueError('Recovery candidates and data must match the original lock')
    configs = adapter_config_hashes(materials)
    write_new(RECOVERY_LOCK, {**original, 'git_commit':git('rev-parse', 'HEAD'),
              'created_at_utc':datetime.now(timezone.utc).isoformat(),
              'first_lock_sha256':digest(LOCK), 'first_attempt_sha256':digest(LEDGER),
              'adapter_config_sha256':configs,
              'recovery_reason':'The first model failed to load before prediction. The native checkpoint weights are identical. Stage the saved adapter configuration beside them in a temporary directory.'})


def adapter_config_hashes(materials):
    return {Path(c['config']).name: digest(ROOT/'artifacts/runs'/Path(c['config']).name/'delta/config.json')
            for c in materials['candidates']}


def evaluate():
    require_clean()
    if PUBLIC_RESULT.exists():
        raise FileExistsError('A final result already exists')
    recovery = RECOVERY_LOCK.exists()
    lock_path, tag = (RECOVERY_LOCK, RECOVERY_TAG) if recovery else (LOCK, TAG)
    head = git('rev-parse', 'HEAD')
    lock = read(lock_path)
    if (git('rev-parse', f'{tag}^{{commit}}') != head or git('rev-parse', 'HEAD^') != lock['git_commit']
            or git('diff-tree', '--no-commit-id', '--name-only', '-r', 'HEAD') != lock_path.relative_to(ROOT).as_posix()
            or lock.get('schema_version') != 1 or lock.get('locked') is not True
            or lock.get('evaluation_command') != COMMAND):
        raise ValueError('The clean HEAD must be the tagged lock commit')
    materials = evidence()
    if any(lock.get(key) != value for key, value in materials.items()):
        raise ValueError('Experiment evidence has changed since lock-in')
    if lock['private_unseen_indices_sha256'] != commitment()['sha256']:
        raise ValueError('Private commitment does not match the lock')
    if recovery:
        if (lock['first_lock_sha256'] != digest(LOCK) or not LEDGER.exists()
                or lock['first_attempt_sha256'] != digest(LEDGER)
                or lock['adapter_config_sha256'] != adapter_config_hashes(materials)):
            raise ValueError('The original lock, failed attempt or adapter metadata has changed')
    elif LEDGER.exists():
        raise FileExistsError('A final session already started')
    cache = Path.home()/'.cache/ds340w'
    configs = [ResolvedConfig.from_json((ROOT/f"configs/resolved/{c['config']}.json").read_text())
               for c in lock['candidates']]
    for config in configs:
        verify_model_snapshot_binding(config, ROOT, cache)
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required on the original training environment')
    # Technical setup finishes before the session reads any private indices.
    with tempfile.TemporaryDirectory(prefix='ds340w-final-') as directory:
        scratch = Path(directory)
        runtime = prepare_execution_tree(ROOT, scratch/'opendelta')
        sys.path.insert(0, str(runtime.root))
        if recovery:
            old_ledger = LEDGER.with_name('final-evaluation-first-attempt.json')
            os.link(LEDGER, old_ledger)
            LEDGER.unlink()
        write_new(LEDGER, {'status':'started', 'lock_commit':head, 'lock_sha256':digest(lock_path)})
        private_path = PRIVATE / PRIVATE_INDICES_FILENAME
        if private_path.stat().st_mode & 0o777 != 0o600 or digest(private_path) != commitment()['sha256']:
            raise ValueError('Private index permissions or commitment failed')
        indices = read(private_path)['source_indices']
        test_ids = read(MANIFESTS/'sst2-test-indices.json')['source_indices']
        if (len(indices) != 436 or len(set(indices)) != 436 or set(indices) & set(test_ids)
                or set(indices) | set(test_ids) != set(range(872))):
            raise ValueError('Final split integrity check failed')
        dataset = load_local_pinned_sst2()['validation']
        rows = [dataset[index] for index in indices]
        if any(row['idx'] != index or row['label'] not in (0, 1) for row, index in zip(rows, indices)):
            raise ValueError('Pinned SST-2 rows differ from the locked indices')
        heldout = scratch/'validation.jsonl'
        heldout.write_text(''.join(json.dumps(r, sort_keys=True)+'\n' for r in rows), encoding='utf-8')
        scores, by_checkpoint, aligned = [], {}, None
        for candidate, config in zip(lock['candidates'], configs):
            key = candidate['artifact_directory_sha256']
            if key not in by_checkpoint:
                name = config.experiment_id
                artifact = Path(read(MANIFESTS/f'retained-{name}.json')['artifact_path'])
                stage = scratch / name
                (stage / 'delta').mkdir(parents=True)
                shutil.copyfile(ROOT/'artifacts/runs'/name/'delta/config.json', stage/'delta/config.json')
                shutil.copyfile(artifact/'native-checkpoint/pytorch_model.bin', stage/'delta/pytorch_model.bin')
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                started = time.perf_counter()
                ids, labels, predictions, loss = _predict_test(output_dir=stage, config=config, test_path=heldout)
                torch.cuda.synchronize()
                if aligned is not None and (ids, labels) != aligned:
                    raise ValueError('Final predictions do not align')
                aligned = (ids, labels)
                correct = sum(a == b for a, b in zip(labels, predictions))
                ci = wilson_interval(correct, len(labels))
                by_checkpoint[key] = {'correct_count':correct, 'rows':len(labels), 'accuracy_percent':100*correct/len(labels),
                                      'wilson_95_percent':[100*ci.lower, 100*ci.upper], 'eval_loss':loss,
                                      'evaluation_seconds_including_load':time.perf_counter()-started,
                                      'peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30,
                                      'peak_reserved_gib':torch.cuda.max_memory_reserved()/2**30}
            scores.append({**candidate, **by_checkpoint[key]})
        if evidence() != materials or digest(private_path) != lock['private_unseen_indices_sha256']:
            raise ValueError('Post-evaluation integrity check failed')
        report = {'schema_version':1, 'status':'verified', 'partition':'Validation (Unseen)',
                  'lock_commit':head, 'lock_sha256':digest(lock_path), 'source_content_sha256':digest(heldout),
                  'initial_attempt':lock.get('recovery_reason'),
                  'positive_rows':sum(r['label'] for r in rows), 'negative_rows':sum(r['label']==0 for r in rows),
                  'results':scores, 'difference_percentage_points':scores[1]['accuracy_percent']-scores[0]['accuracy_percent'],
                  'paper_reference_percent':94.04, 'close_reproduction_margin_pp':1.0,
                  'close_reproduction':abs(scores[0]['accuracy_percent']-94.04)<=1.0}
        write_new(PUBLIC_RESULT, report)
        LEDGER.write_text(json.dumps({'status':'complete','lock_commit':head,'result_sha256':digest(PUBLIC_RESULT)})+'\n')
        print(json.dumps(report, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('lock', 'lock-recovery', 'evaluate'))
    action = parser.parse_args().action
    os.environ.update({'HF_DATASETS_OFFLINE':'1', 'HF_HUB_OFFLINE':'1', 'TRANSFORMERS_OFFLINE':'1',
                       'CUBLAS_WORKSPACE_CONFIG':':4096:8'})
    for key in ('DS340W_PRIVATE_ROOT', 'DS340W_SST2_FINAL_FILE'):
        os.environ.pop(key, None)
    {'lock':build_lock, 'lock-recovery':build_recovery_lock, 'evaluate':evaluate}[action]()
