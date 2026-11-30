#!/usr/bin/env python3
"""Update a descriptive KDE figure from saved validation predictions, CPU only.

No model loading, inference, training, test-based calibration or best-fold choice.
Original figure/scripts remain in the separate original_backup directory.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import shutil
from datetime import datetime, timezone

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import numpy as np
from scipy.optimize import brentq
from scipy.stats import gaussian_kde
import scipy

ROOT = Path(__file__).resolve().parents[1]
COLORS = ['#808080', '#0000ff', '#008000', '#ff0000', '#b3b300']


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def rel(path):
    try:
        return str(Path(path).resolve().relative_to(ROOT))
    except ValueError:
        return str(Path(path).resolve())


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')


def write_csv(path, records):
    with Path(path).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def calibrate(scores):
    """The existing analyze_run.py rule, without invoking its other analyses."""
    result = {'kernel': 'Gaussian', 'bandwidth': 'Scott',
              'class_counts': [len(x) for x in scores],
              'class_medians': [float(np.median(x)) for x in scores]}
    try:
        if any(len(x) < 2 or np.std(x) < 1e-8 for x in scores):
            raise ValueError('Insufficient or constant validation class scores')
        medians = np.asarray(result['class_medians'])
        if not (np.diff(medians) > 0).all():
            raise ValueError('Validation class medians are not strictly increasing')
        estimates = [gaussian_kde(x, bw_method='scott') for x in scores]
        thresholds = []
        for i in range(4):
            grid = np.linspace(medians[i], medians[i + 1], 257)
            values = estimates[i](grid) - estimates[i + 1](grid)
            roots = [brentq(lambda z: float(estimates[i](z)[0] - estimates[i + 1](z)[0]), a, b)
                     for a, b, fa, fb in zip(grid[:-1], grid[1:], values[:-1], values[1:])
                     if fa * fb < 0]
            if not roots:
                raise ValueError(f'No adjacent density crossing between class{i+1}and{i+2}medians')
            midpoint = (medians[i] + medians[i + 1]) / 2
            thresholds.append(min(roots, key=lambda z: abs(z - midpoint)))
        if not (np.diff(thresholds) > 0).all():
            raise ValueError('Nonmonotone thresholds')
        result.update(status='CALIBRATED_ON_VALIDATION', thresholds=thresholds)
    except (ValueError, np.linalg.LinAlgError) as exc:
        result.update(status='UNAVAILABLE_NO_TEST_CALIBRATION', reason=str(exc))
    return result


def load_run(path):
    config = json.loads((path / 'config.json').read_text())
    result = json.loads((path / 'result.json').read_text())
    if result['result_type'] != 'EXPERIMENT' or config.get('smoke_batches', 0):
        raise ValueError(f'Not an accepted full experiment: {path}')
    with np.load(path / 'validation_predictions.npz') as artifact:
        prediction = artifact['prediction'].copy()
        labels = artifact['labels'].copy()
        mask = artifact['evaluation_mask'].copy()
    with np.load(path / 'split_masks.npz') as split:
        if not np.array_equal(mask, split['validation']):
            raise ValueError(f'Validation prediction mask mismatch: {path}')
        if (mask & split['train']).any() or (mask & split['test']).any():
            raise ValueError(f'Validation overlap: {path}')
    if not np.isfinite(prediction[mask]).all():
        raise ValueError(f'Nonfinite validation predictions: {path}')
    observed = mask & (labels > 0)
    if not np.isin(labels[observed], np.arange(1, 6)).all():
        raise ValueError('Unexpected observed class')
    history = [json.loads(line) for line in (path / 'history.jsonl').read_text().splitlines()]
    selected = next(row for row in history if row['epoch'] == result['selected_epoch'])
    rmse = float(np.sqrt(np.mean((prediction[observed] - labels[observed]) ** 2)))
    if not math.isclose(rmse, selected['validation']['rmse'], abs_tol=1e-6):
        raise ValueError(f'Validation snapshot does not match selected epoch: {path}')
    scores = [prediction[mask & (labels == c)] for c in range(1, 6)]
    calibration = calibrate(scores)
    recorded = json.loads((path / 'analysis/kde_calibration.json').read_text())
    if calibration['status'] != recorded['status'] or calibration.get('reason') != recorded.get('reason'):
        raise ValueError(f'Calibration recomputation disagrees with saved result: {path}')
    # Fit all class densities independently of the stricter threshold rule.
    densities = [gaussian_kde(values, bw_method='scott') for values in scores]
    sources = {rel(path / name): sha256(path / name) for name in
               ['config.json', 'result.json', 'history.jsonl', 'split_masks.npz',
                'validation_predictions.npz', 'analysis/kde_calibration.json', 'best.pt']}
    info = {'run': rel(path), 'scene': config['scene'], 'fold': config['fold'],
            'pooling': config['pooling'], 'depth': config['depth'], 'lr': config['lr'],
            'alpha': config['alpha'], 'clusters': config['clusters'],
            'seed': config['seed'], 'selected_epoch': result['selected_epoch'],
            'validation_observed_rmse_recomputed': rmse,
            'validation_entries': int(mask.sum()), 'observed_entries': int(observed.sum()),
            'unobserved_entries_excluded': int((mask & (labels == 0)).sum()),
            'class_counts': [len(x) for x in scores], 'calibration': calibration,
            'all_five_KDEs_fit': True, 'source_sha256': config['source_sha256'],
            'training_script_sha256': config['training_script_sha256'], 'file_sha256': sources}
    return info, prediction, labels, observed, scores, densities


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root', type=Path, default=ROOT / 'experiments/revision_suite/main')
    parser.add_argument('--scene', choices=['warm', 'cold'], default='warm')
    parser.add_argument('--output', type=Path, default=ROOT / 'manuscript/figs/figure2.pdf')
    parser.add_argument('--record-dir', type=Path, default=ROOT / 'results/kde_revision_2026-11-29')
    args = parser.parse_args()
    args.record_dir.mkdir(parents=True, exist_ok=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    audits, models, source_records, class_records = [], {}, [], []
    for scene in ['warm', 'cold']:
        models[scene] = []
        for fold in range(10):
            run = args.run_root / scene / f'fold{fold}'
            info, prediction, labels, mask, scores, densities = load_run(run)
            audits.append(info)
            models[scene].append((scores, densities))
            for c, (values, estimate) in enumerate(zip(scores, densities), 1):
                class_records.append({'scene': scene, 'fold': fold, 'class': c, 'n': len(values),
                                      'mean': float(values.mean()), 'median': float(np.median(values)),
                                      'sample_sd': float(values.std(ddof=1)),
                                      'minimum': float(values.min()), 'maximum': float(values.max()),
                                      'scott_factor': float(estimate.factor),
                                      'bandwidth_score_units': float(np.sqrt(estimate.covariance[0, 0]))})
            if scene == args.scene:
                drug, effect = np.where(mask)
                source_records.extend({'fold': fold, 'drug_id': int(i), 'side_effect_id': int(j),
                                       'observed_class': int(labels[i, j]),
                                       'prediction': float(prediction[i, j])} for i, j in zip(drug, effect))
    all_scores = np.concatenate([score for scores, _ in models[args.scene] for score in scores])
    # Preserve original visible limits where they cover all observed predictions.
    xlo = min(-0.5, math.floor(float(all_scores.min()) * 2) / 2)
    xhi = max(6.0, math.ceil(float(all_scores.max()) * 2) / 2)
    grid = np.linspace(xlo, xhi, 2049)
    per_fold = np.asarray([[estimate(grid) for estimate in densities]
                          for _, densities in models[args.scene]])
    mean_density = per_fold.mean(axis=0)
    # Equal fold weight per class; all observations enter the corresponding fit.
    visible_mass = [float(np.mean([estimates[c].integrate_box_1d(xlo, xhi)
                                   for _, estimates in models[args.scene]])) for c in range(5)]
    if not np.isfinite(mean_density).all() or not (mean_density >= 0).all():
        raise ValueError('Invalid KDE values')
    plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['DejaVu Sans'], 'font.size': 27,
                         'axes.labelsize': 32, 'xtick.labelsize': 27, 'ytick.labelsize': 27,
                         'legend.fontsize': 26, 'axes.linewidth': 1.8, 'pdf.fonttype': 42,
                         'ps.fonttype': 42, 'svg.fonttype': 'none', 'axes.unicode_minus': False})
    # Same PDF canvas dimensions/aspect as the archived figure (1240x822 pt).
    width_pt, height_pt = 1240, 822
    fig = plt.figure(figsize=(width_pt / 72, height_pt / 72))
    ax = fig.add_axes([0.080, 0.095, 0.905, 0.885])
    for index, color in enumerate(COLORS):
        ax.plot(grid, mean_density[index], color=color, linewidth=3.0,
                label=f'frequency={index+1}')
    ax.set_xlabel('Predicted Frequency Score', labelpad=10)
    ax.set_ylabel('Density', labelpad=10)
    ax.set_xlim(xlo, xhi)
    ymax = max(1.0, math.ceil(float(mean_density.max()) / 0.2) * 0.2)
    ax.set_ylim(0, ymax)
    ax.set_xticks(np.arange(math.ceil(xlo), math.floor(xhi) + 1))
    ax.yaxis.set_major_locator(MultipleLocator(0.2 if ymax <= 2 else 0.5))
    ax.set_axisbelow(True)
    legend = ax.legend(loc='upper right', frameon=True, facecolor='white', edgecolor='#cccccc', framealpha=1)
    # Split grid paths around the legend rather than drawing hidden strokes
    # through its text. This preserves the visible dotted-grid appearance.
    fig.canvas.draw()
    legend_box = legend.get_window_extent(fig.canvas.get_renderer()).transformed(ax.transData.inverted())
    grid_style = {'color': '#d9d9d9', 'linestyle': ':', 'linewidth': 1.0, 'zorder': 0}
    for x in ax.get_xticks():
        if not xlo <= x <= xhi:
            continue
        if legend_box.x0 <= x <= legend_box.x1:
            ax.plot([x, x], [0, legend_box.y0], **grid_style)
            ax.plot([x, x], [legend_box.y1, ymax], **grid_style)
        else:
            ax.plot([x, x], [0, ymax], **grid_style)
    for y in ax.get_yticks():
        if not 0 < y < ymax:
            continue
        if legend_box.y0 <= y <= legend_box.y1:
            ax.plot([xlo, legend_box.x0], [y, y], **grid_style)
            ax.plot([legend_box.x1, xhi], [y, y], **grid_style)
        else:
            ax.plot([xlo, xhi], [y, y], **grid_style)
    fig.canvas.draw()
    plot_area = [float(v) for v in ax.get_window_extent().transformed(fig.dpi_scale_trans.inverted()).bounds]
    dump(args.record_dir / 'figure2.alignment.json', {
        'status': 'NOT_APPLICABLE_SINGLE_PANEL', 'panel_count': 1,
        'reason': 'The actual original figure is one axes; no multi-panel comparison is present.',
        'final_plot_area_inches': plot_area})
    if args.output.exists():
        backup = args.record_dir / 'previous_revised_exports'
        backup.mkdir(exist_ok=True)
        digest = sha256(args.output)[:12]
        destination = backup / f'{args.output.stem}_{digest}.pdf'
        if not destination.exists():
            shutil.copy2(args.output, destination)
    metadata = {'Title': 'KDE of Predicted Frequency Distributions',
                'Subject': 'Fixed-configuration H-DrugNet validation predictions, ten-fold mean class-conditional KDE; no thresholds',
                'Creator': 'scripts/update_kde_figure.py', 'CreationDate': None, 'ModDate': None}
    fig.savefig(args.output, format='pdf', metadata=metadata)
    fig.savefig(args.record_dir / 'figure2.svg', format='svg')
    fig.savefig(args.record_dir / 'figure2.png', dpi=300)
    plt.close(fig)
    shutil.copy2(args.output, args.record_dir / 'figure2.pdf')
    write_csv(args.record_dir / 'validation_observed_predictions.csv', source_records)
    write_csv(args.record_dir / 'fold_class_summary.csv', class_records)
    write_csv(args.record_dir / 'kde_curves.csv', [
        {'score': float(x), **{f'class_{c+1}_density': float(mean_density[c, k]) for c in range(5)}}
        for k, x in enumerate(grid)])
    np.savez_compressed(args.record_dir / 'fold_kde_curves.npz', score_grid=grid,
                        fold_class_density=per_fold, mean_class_density=mean_density)
    counts = [sum(r['observed_class'] == c for r in source_records) for c in range(1, 6)]
    unique = len({(r['drug_id'], r['side_effect_id']) for r in source_records})
    audit_counts = {s: {'runs': 10,
                        'unavailable_calibrations': sum(a['calibration']['status'] == 'UNAVAILABLE_NO_TEST_CALIBRATION'
                                                        for a in audits if a['scene'] == s),
                        'all_five_KDEs_fit': sum(a['all_five_KDEs_fit'] for a in audits if a['scene'] == s)}
                    for s in ['warm', 'cold']}
    dump(args.record_dir / 'calibration_recheck.json', {'scope': 'fixed-configuration main model only',
         'rule_source_sha256': sha256(ROOT / 'scripts/analyze_run.py'),
         'counts': audit_counts, 'runs': audits})
    manifest = {'figure': rel(args.output), 'model': 'H-DrugNet', 'configuration': 'corrected fixed configuration',
                'scene': args.scene, 'outer_folds': list(range(10)), 'prediction_set': 'inner validation',
                'checkpoint_selection': 'validation observed-entry RMSE', 'classes': [1, 2, 3, 4, 5],
                'source_observation_events': len(source_records), 'unique_drug_effect_pairs': unique,
                'class_observation_events': counts, 'kernel': 'Gaussian', 'bandwidth': 'Scott within each fold and class',
                'aggregation': 'Equal-weight arithmetic mean of ten fold-specific normalized KDEs per class',
                'repeated_validation_membership': 'Same drug-effect pair may recur across fold models; not independent observations.',
                'uncertainty': 'Descriptive mean density only; no confidence interval or inferential test.',
                'data_exclusions': 'Only validation entries with labels1–5; label0 and all training/test supervision excluded.',
                'selection': 'All10folds; no performance-selected fold or prediction subsampling.',
                'calibration_thresholds_drawn': False, 'retraining': False, 'inference': False,
                'external_baselines_in_original_figure': False, 'canvas_points': [1240, 822],
                'x_limits': [xlo, xhi], 'y_limits': [0, ymax], 'class_visible_probability_mass': visible_mass,
                'original_style_inheritance': 'single panel, grey/blue/green/red/yellow-olive class palette, dotted grid, upper-right legend, original aspect/canvas',
                'documented_style_changes': 'Vector text; slightly increased margins and font sizes for >=5pt glyphs at89mm width; density range follows actual curves.',
                'fonts_native_minimum_pt': 26, 'planned_placement_width_mm': 89,
                'minimum_font_at_planned_width_pt': 26 * (89 / 25.4 * 72) / 1240,
                'versions': {'numpy': np.__version__, 'scipy': scipy.__version__, 'matplotlib': matplotlib.__version__},
                'scientific_scope': 'Describes class-conditional validation score distributions and overlap; not independent test accuracy, calibrated probabilities, valid thresholds, or classification superiority.',
                'script_sha256': sha256(Path(__file__)), 'output_sha256': sha256(args.output),
                'source_runs': [a for a in audits if a['scene'] == args.scene]}
    dump(args.record_dir / 'source_manifest.json', manifest)
    print(json.dumps({'figure': rel(args.output), 'calibration_recheck': audit_counts,
                      'validation_observation_events': len(source_records), 'unique_pairs': unique,
                      'class_counts': counts, 'limits': [xlo, xhi, ymax],
                      'visible_probability_mass': visible_mass}, indent=2), flush=True)


if __name__ == '__main__':
    main()
