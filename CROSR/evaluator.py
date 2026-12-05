import json

import numpy as np
import torch
from scipy.special import softmax
from scipy.stats import weibull_min
from sklearn.metrics import auc, f1_score, roc_auc_score


@torch.inference_mode()
def extract(model, loader, device, z_weight):
    model.eval()
    activations, labels, snrs = [], [], []
    for x, y, snr in loader:
        logits, latent = model(x.to(device), reconstruct=False)
        activations.append(torch.cat((logits, latent * z_weight), dim=1).cpu().numpy())
        labels.append(y.numpy())
        snrs.append(snr.numpy())
    return tuple(np.concatenate(parts) for parts in (activations, labels, snrs))


class OpenMax:
    def __init__(self, num_classes, tail_size, backend):
        self.num_classes = num_classes
        self.tail_size = tail_size
        self.backend = backend
        self.models = {}
        self.skipped_classes = {}
        if backend == 'libmr':
            import libmr

            self.mr_type = libmr.MR

    def fit(self, activations, labels):
        self.models.clear()
        self.skipped_classes.clear()
        predictions = activations[:, :self.num_classes].argmax(axis=1)
        for label in range(self.num_classes):
            samples = activations[(labels == label) & (predictions == label)]
            if len(samples) < 2:
                self.skipped_classes[label] = len(samples)
                print(f'OpenMax class {label}: {len(samples)} correct training samples; '
                      'skipping Weibull attenuation for this class.')
                continue
            center = samples.mean(axis=0)
            distances = np.linalg.norm(samples - center, axis=1).astype(np.float64)
            tail = np.sort(distances)[-self.tail_size:]
            if self.backend == 'libmr':
                model = self.mr_type()
                model.fit_high(tail, len(tail))
                if not model.is_valid:
                    raise ValueError(f'LibMR could not fit the tail for mapped class {label}.')
            else:
                # Approximate the location-shifted high-tail fit with SciPy.
                shift = tail[0] - 1.0
                shifted = tail - shift
                if np.ptp(shifted) == 0:
                    shape, scale = 1.0, float(shifted[0])
                else:
                    shape, _, scale = weibull_min.fit(shifted, floc=0)
                model = (shape, shift, scale)
            self.models[label] = (center, model)
            print(f'OpenMax class {label}: {len(samples)} correct training samples, tail={len(tail)}')

    def predict(self, activations):
        # The original eval_openmax_z.py normalizes across the augmented vector,
        # attenuates the known-class entries, then assigns the remaining mass to unknown.
        known = softmax(activations.astype(np.float64), axis=1)[:, :self.num_classes]
        for label, (center, model) in self.models.items():
            distances = np.linalg.norm(activations - center, axis=1).astype(np.float64)
            weights = (
                model.w_score_vector(distances) if self.backend == 'libmr'
                else weibull_min.cdf(distances, *model)
            )
            known[:, label] *= 1.0 - np.clip(weights, 0.0, 1.0)
        unknown = np.clip(1.0 - known.sum(axis=1), 0.0, 1.0)
        return known.argmax(axis=1), unknown


def metrics(labels, closed, predicted, scores, threshold):
    known = labels >= 0
    unknown = ~known
    opened = np.where(scores > threshold, -1, predicted)
    result = {
        'ACC': 100.0 * float(np.mean(closed[known] == labels[known])) if known.any() else None,
        'open_ACC': 100.0 * float(np.mean(opened == labels)),
        'macro_F1': 100.0 * float(f1_score(labels, opened, average='macro', zero_division=0)),
        'known_acceptance': float(np.mean(opened[known] >= 0)) if known.any() else None,
        'unknown_recall': float(np.mean(opened[unknown] == -1)) if unknown.any() else None,
        'n_known': int(known.sum()),
        'n_unknown': int(unknown.sum()),
        'AUROC': None,
        'OSCR': None,
    }
    if known.any() and unknown.any():
        result['AUROC'] = 100.0 * roc_auc_score(unknown, scores)
        fpr, ccr = oscr_curve(labels, predicted, scores)
        result['OSCR'] = 100.0 * auc(fpr, ccr)
    return result


def oscr_curve(labels, predicted, scores):
    unknown = labels == -1
    correct = ~unknown & (labels == predicted)
    order = np.argsort(scores, kind='stable')
    sorted_scores = scores[order]
    ends = np.r_[np.flatnonzero(np.diff(sorted_scores)), len(order) - 1]
    fpr = np.r_[0.0, np.cumsum(unknown[order])[ends] / unknown.sum()]
    ccr = np.r_[0.0, np.cumsum(correct[order])[ends] / (~unknown).sum()]
    return fpr, ccr


def evaluate(model, loaders, cfg, device, classes, checkpoint_epoch):
    num_classes = len(classes)
    openmax = OpenMax(num_classes, cfg.tail_size, cfg.evt_backend)
    activations, labels, _ = extract(model, loaders['train'], device, cfg.z_weight)
    openmax.fit(activations, labels)

    val, _, _ = extract(model, loaders['val'], device, cfg.z_weight)
    _, val_scores = openmax.predict(val)
    # Choose the lowest empirical threshold that retains at least the target fraction.
    threshold_index = max(0, int(np.ceil(cfg.known_recall * len(val_scores))) - 1)
    threshold = float(np.sort(val_scores)[threshold_index])

    known = extract(model, loaders['test'], device, cfg.z_weight)
    unknown = extract(model, loaders['unknown_test'], device, cfg.z_weight)
    activations, labels, snrs = (np.concatenate(parts) for parts in zip(known, unknown))
    closed = activations[:, :num_classes].argmax(axis=1)
    predicted, scores = openmax.predict(activations)

    result = metrics(labels, closed, predicted, scores, threshold)
    result.update(
        skipped_classes_correct_counts=openmax.skipped_classes,
        threshold=threshold, validation_known_acceptance=float(np.mean(val_scores <= threshold)),
        known_recall_target=cfg.known_recall, evt_backend=cfg.evt_backend, tail_size=cfg.tail_size,
        z_weight=cfg.z_weight, known_classes=classes, checkpoint_epoch=checkpoint_epoch,
        stratify=cfg.stratify, seed=cfg.seed, known_dir=str(cfg.known_dir),
        unknown_dir=str(cfg.unknown_dir),
    )
    output = cfg.save_dir / 'results'
    output.mkdir(parents=True, exist_ok=True)
    (output / 'metrics.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')

    data = dict(snr=snrs, label=labels, closed_prediction=closed,
                unknown_probability=scores, open_prediction=np.where(scores > threshold, -1, predicted))
    from CROSR.report import render
    render(output, activations, data=data, curve=oscr_curve(labels, predicted, scores))
    print(f'Results written to {output}')
