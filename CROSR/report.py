"""Render CROSR results from saved predictions, including earlier experiments."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, auc, confusion_matrix, roc_curve


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches='tight')
    plt.close(fig)


def render(output, embeddings=None, *, data=None, curve=None):
    info = json.loads((output / 'metrics.json').read_text())
    data = pd.DataFrame(data) if data is not None else pd.read_csv(output / 'predictions.csv')
    classes = info['known_classes']
    standard = dict(enumerate(['Conv', 'LDPC', 'Turbo', 'Polar', 'BCH', 'Ham'], 1))
    names = [standard.get(c, str(c)) for c in classes]
    known = data.label >= 0
    cm_dir = output / 'confusion_matrices'
    acc_dir = output / 'accuracy_curves'
    for directory in (cm_dir, acc_dir):
        directory.mkdir(exist_ok=True)
    for mode, frame, column, labels, ticks, color in (
        ('closed', data[known], 'closed_prediction', list(range(len(names))), names, 'Greens'),
        ('osr', data, 'open_prediction', [*range(len(names)), -1], names + ['Unknown'], 'Blues'),
    ):
        matrix = confusion_matrix(frame.label, frame[column], labels=labels)
        stem = cm_dir / f'{mode}_confusion_matrix'
        if mode == "osr":
            pd.DataFrame(matrix, index=ticks, columns=ticks).to_csv(stem.with_suffix('.csv'))
        fractions = matrix / matrix.sum(axis=1, keepdims=True).clip(min=1)
        display = ConfusionMatrixDisplay(fractions, display_labels=ticks)
        display.plot(cmap=color, values_format='.2f', xticks_rotation=45)
        display.ax_.set_title(f'CROSR {mode.upper()} Confusion Matrix')
        save(display.figure_, stem.with_suffix('.png'))

    if curve is None:
        curve = pd.read_csv(output / 'oscr.csv')[['fpr', 'ccr']].to_numpy().T
    fig, ax = plt.subplots()
    ax.plot(*curve, color='darkorange', label=f"OSCR = {info['OSCR']/100:.4f}")
    ax.plot([0, 1], [0, 1], '--', color='navy')
    ax.set(xlabel='FPR (Unknown accepted)', ylabel='CCR (Known correctly classified)', title='OSCR Curve')
    ax.legend()
    save(fig, output / 'oscr_curve.png')

    fig, ax = plt.subplots()
    for snr, group in data.groupby('snr'):
        unknown = group.label == -1
        if unknown.nunique() == 2:
            x, y, _ = roc_curve(unknown, group.unknown_probability)
            ax.plot(x, y, label=f'{snr:g} dB (AUC = {auc(x, y):.3f})')
    ax.plot([0, 1], [0, 1], 'k--', label='Chance')
    ax.set(xlabel='FPR', ylabel='TPR', title='Detection ROC Curves at Different SNRs')
    ax.legend()
    save(fig, output / 'snr_roc_curves.png')

    fig, ax = plt.subplots()
    for mask, name in ((known, 'Known'), (~known, 'Unknown')):
        ax.hist(data.loc[mask, 'unknown_probability'], bins=np.linspace(0, 1, 41),
                density=True, alpha=.55, label=name)
    ax.axvline(info['threshold'], linestyle='--', color='black', label='Threshold')
    ax.set(xlabel='OpenMax unknown probability', ylabel='Density', title='OSR Score Distribution')
    ax.legend()
    save(fig, output / 'osr_score_distribution.png')

    fig, ax = plt.subplots(figsize=(10, 6))
    for mask, name, color in ((known, 'Known Classes', 'royalblue'),
                              (~known, 'Unknown Classes', 'crimson')):
        ax.hist(data.loc[mask, 'unknown_probability'], bins=np.linspace(0, 1, 51),
                density=True, alpha=.4, label=name, color=color)
    ax.axvline(info['threshold'], color='red', linestyle=':',
               label=f"Global threshold: {info['threshold']:.4f}")
    ax.set(xlabel='OpenMax unknown probability', ylabel='Density',
           title='EVT Outlier Probability Distribution\n(0=Likely Known, 1=Likely Unknown)')
    ax.legend()
    ax.grid(alpha=.3)
    save(fig, output / 'evt_probability_distribution.png')

    # The reference counts rejected known samples as errors in the per-SNR table.
    correct = data[known].assign(correct=data.label == data.open_prediction)
    table = correct.pivot_table(index='label', columns='snr', values='correct').reindex(range(len(names)))
    table.index = names
    snrs = table.columns.to_numpy()
    angles = np.linspace(0, 2*np.pi, len(snrs), endpoint=False)
    for radar in (False, True):
        fig, ax = plt.subplots(subplot_kw={'polar': radar})
        for name, row in table.iterrows():
            if radar:
                ax.plot(np.r_[angles, angles[0]], np.r_[row, row.iloc[0]], '.-', label=name)
            else:
                ax.plot(snrs, row, 'o-', label=f"{name} (Avg:{row.mean():.1%})")
        ax.set_ylim(0, 1.05)
        if radar:
            ax.set_title(f"Coarse Accuracy Radar Chart\n(Closed OA: {info['ACC']:.2f}%)")
        else:
            ax.set_title(f"Coarse-level Recognition Accuracy vs SNR\n(Open OA: {info['open_ACC']:.2f}%)")
        ax.grid(alpha=.4)
        if radar:
            ax.set_xticks(angles, labels=[f'{s:g} dB' for s in snrs])
        else:
            ax.set(xlabel='SNR (dB)', ylabel='Accuracy')
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        kind = 'radar' if radar else 'linear'
        save(fig, acc_dir / f'coarse_accuracy_{kind}.png')
    table.columns = [f'{s}dB' for s in snrs]
    table['AvgAcc'] = table.mean(axis=1)
    table.to_csv(acc_dir / 'coarse_accuracy_data.csv', float_format='%.4f')

    if embeddings is not None and len(data) >= 3:
        from sklearn.manifold import TSNE
        from sklearn.preprocessing import normalize
        idx = np.random.default_rng(info['seed']).choice(len(data), min(3000, len(data)), replace=False)
        xy = TSNE(random_state=info['seed'], perplexity=min(30, len(idx)-1)).fit_transform(normalize(embeddings[idx]))
        fig, ax = plt.subplots()
        for label, name in enumerate(names + ['Unknown']):
            mask = data.label.to_numpy()[idx] == (label if label < len(names) else -1)
            ax.scatter(*xy[mask].T, s=10, alpha=.65, label=name)
        ax.legend()
        save(fig, output / 'tsne_visualization.png')
    print(f"Closed OA {info['ACC']:.2f}% | Open OA {info['open_ACC']:.2f}% | "
          f"AUROC {info['AUROC']:.2f}% | OSCR {info['OSCR']:.2f}% | Macro-F1 {info['macro_F1']:.2f}%")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    render(parser.parse_args().results)
