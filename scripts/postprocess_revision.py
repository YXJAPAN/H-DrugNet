"""CPU-only reviewer analyses of completed, fixed-checkpoint predictions."""
import argparse
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]


def write_json(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2))
    temp.replace(path)


def write_csv(path, rows):
    if not rows:
        return
    columns = list(dict.fromkeys(key for row in rows for key in row))
    temp = path.with_suffix('.tmp')
    with temp.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT/'experiments/revision_suite')
    parser.add_argument('--output', type=Path, default=ROOT/'experiments/reviewer_postprocessing')
    parser.add_argument('--variants', nargs='+', default=['main'])
    parser.add_argument('--max-runs', type=int, default=0)
    parser.add_argument('--timeout-minutes', type=float, default=30)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    lock = (args.output/'.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    runs = sorted(p.parent for v in args.variants for p in (args.root/v).glob('*/fold*/result.json'))
    if args.max_runs:
        runs = runs[:args.max_runs]
    if not runs:
        raise ValueError('No completed predictions found')
    state = {'status': 'RUNNING', 'runs': {}, 'started_at': time.time(),
             'scope': 'Fixed completed predictions only; no training, tuning or test calibration.'}
    sensitivity, chemical = [], []
    for run in runs:
        identifier = str(run.relative_to(args.root))
        state['runs'][identifier] = {'status': 'RUNNING'}
        write_json(args.output/'status.json', state)
        try:
            config = json.loads((run/'config.json').read_text())
            required = ['pu_sensitivity.json', 'kde_calibration.json']
            if config['scene'] == 'cold':
                required.append('chemical_strata.json')
            signature = {name: hashlib.sha256((run/name).read_bytes()).hexdigest()
                         for name in ['config.json', 'result.json', 'predictions.npz',
                                      'validation_predictions.npz', 'split_masks.npz']}
            signature['analyzer'] = hashlib.sha256((ROOT/'scripts/analyze_run.py').read_bytes()).hexdigest()
            marker = run/'analysis/reviewer_postprocessing_provenance.json'
            reusable = marker.exists() and json.loads(marker.read_text()) == signature
            if not reusable or not all((run/'analysis'/name).exists() for name in required):
                log = args.output/(identifier.replace('/', '_')+'.log')
                with log.open('a') as handle:
                    subprocess.run([sys.executable, str(ROOT/'scripts/analyze_run.py'), '--run', str(run.resolve())],
                                   cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT, check=True,
                                   timeout=args.timeout_minutes*60,
                                   env={**os.environ, 'PYTHONPATH': str(ROOT/'src'),
                                        'OMP_NUM_THREADS': '2', 'OPENBLAS_NUM_THREADS': '2'})
                write_json(marker, signature)
            base = {'run': identifier, 'variant': run.parent.parent.name,
                    'scene': config['scene'], 'fold': config['fold']}
            pu = json.loads((run/'analysis/pu_sensitivity.json').read_text())
            sensitivity.append({**base, 'candidate_protocol': 'all_unobserved', **pu['all_candidates']})
            # Average resamples within each fold; never count resamples as independent folds.
            for ratio in [1, 5]:
                subset = [x for x in pu['resamples'] if x['unobserved_per_positive'] == ratio]
                metrics = {key: sum(float(x[key]) for x in subset)/len(subset)
                           for key in ['pu_micro_auc', 'pu_macro_map', 'pu_macro_ndcg10']
                           if all(x.get(key) is not None for x in subset)}
                sensitivity.append({**base, 'candidate_protocol': f'1:{ratio}',
                                    'resamples_within_fold': len(subset), **metrics})
            if config['scene'] == 'cold':
                strata = json.loads((run/'analysis/chemical_strata.json').read_text())
                chemical.extend({**base, **row} for row in strata['bins'])
            state['runs'][identifier] = {'status': 'COMPLETED', 'reused': reusable}
        except Exception:
            state['runs'][identifier] = {'status': 'FAILED', 'traceback': traceback.format_exc()}
        write_json(args.output/'status.json', state)
    write_csv(args.output/'pu_sensitivity_fold_metrics.csv', sensitivity)
    write_csv(args.output/'cold_chemical_strata_fold_metrics.csv', chemical)
    state['finished_at'] = time.time()
    state['status'] = 'FAILED' if any(x['status'] == 'FAILED' for x in state['runs'].values()) else 'COMPLETED'
    state['interpretation'] = ('CSV rows retain fold identity and stratum sample counts. '
                               'Unobserved entries are not confirmed negatives. '
                               'No independence or significance claim follows from resampling or overlapping CV folds.')
    write_json(args.output/'status.json', state)
    print(json.dumps({'status': state['status'], 'runs': len(runs), 'output': str(args.output)}))
    if state['status'] == 'FAILED':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
