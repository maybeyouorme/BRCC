import json

import numpy as np
import torch
from sklearn.metrics import roc_curve
from sklearn.covariance import LedoitWolf
from scipy.linalg import solve_triangular

from ConOSR.report import render
from CROSR.evaluator import metrics, oscr_curve


DEFAULT_SCORE = 'mahalanobis'


@torch.inference_mode()
def collect(model, loader, device):
    model.eval()
    batches = []
    for x, labels, snr in loader:
        features = model.encode(x.to(device))
        score, pred = model.classifier(features).max(1)
        batches.append((labels.numpy(), pred.cpu().numpy(), score.cpu().numpy(), snr.numpy(), features.cpu().numpy()))
    return tuple(np.concatenate(parts) for parts in zip(*batches))


def calibrate(model, loader, classes, device):
    labels, pred, score, _, _ = collect(model, loader, device)
    thresholds = []
    for i in range(classes):
        correct = score[(labels == i) & (pred == i)]
        thresholds.append(float(np.percentile(correct, 5)) if len(correct) else 0.0)
    return thresholds


def fit_feature_distance(model, loaders, classes, device):
    """用已知训练集估计类中心与共享类内协方差。"""
    labels, _, _, _, features = collect(model, loaders['train'], device)
    features = features.astype(np.float64)
    centers = np.stack([features[labels == i].mean(axis=0) for i in range(classes)])
    covariance = LedoitWolf(assume_centered=True).fit(features - centers[labels]).covariance_
    factor = np.linalg.cholesky(covariance + np.eye(features.shape[1]) * 1e-12)

    def distance(x):
        distances = []
        for center in centers:
            whitened = solve_triangular(factor, (x - center).T, lower=True)
            distances.append(np.sum(whitened ** 2, axis=0))
        return np.min(distances, axis=0)

    # 在正确分类的已知验证样本上按预测类标定 95% 接受阈值。
    labels, pred, _, _, features = collect(model, loaders['val'], device)
    scores = distance(features)
    correct = labels == pred
    reference = scores[correct] if correct.any() else scores
    cutoffs = []
    for i in range(classes):
        group = scores[correct & (pred == i)]
        cutoffs.append(np.percentile(group if group.size else reference, 95))
    return distance, np.asarray(cutoffs)


def evaluate(model, loaders, thresholds, device, output, classes, seed, score_method=DEFAULT_SCORE):
    known = collect(model, loaders['test'], device)
    unknown = collect(model, loaders['unknown_test'], device)
    labels, pred, score, snrs, embeddings = (np.concatenate(pair) for pair in zip(known, unknown))
    # 公共指标使用严格大于判拒，nextafter 对齐原算法的小于等于判拒。
    if score_method == 'mahalanobis':
        distance, thresholds = fit_feature_distance(model, loaders, len(classes), device)
        unknown_score = distance(embeddings)
        cutoffs = thresholds[pred]
    else:
        unknown_score = -score
        thresholds = -np.asarray(thresholds)
        cutoffs = np.nextafter(thresholds[pred], -np.inf)

    def summarize(mask):
        return metrics(labels[mask], pred[mask], pred[mask], unknown_score[mask], cutoffs[mask])

    result = summarize(np.ones(len(labels), dtype=bool))
    result['score_method'] = score_method
    result['max_logit_quantiles'] = {
        name: np.percentile(score[mask], [5, 50, 95]).tolist()
        for name, mask in [('known', labels >= 0), ('unknown', labels == -1)]
    }
    result['by_snr'] = {str(s): summarize(snrs == s) for s in np.unique(snrs)}
    output.mkdir(parents=True, exist_ok=True)
    (output / 'metrics.json').write_text(json.dumps(result, indent=2))
    fpr, tpr, threshold = roc_curve(labels == -1, unknown_score)
    np.savetxt(output / 'roc.csv', np.column_stack([fpr, tpr, threshold]),
               delimiter=',', header='fpr,tpr,threshold', comments='')
    np.savetxt(output / 'oscr.csv', np.column_stack(oscr_curve(labels, pred, unknown_score)),
               delimiter=',', header='fpr,ccr', comments='')
    opened = np.where(unknown_score > cutoffs, -1, pred)
    recall = [np.mean(opened[labels == i] == i) if np.any(labels == i) else np.nan
              for i in range(len(classes))]
    print(f"已知类平均召回率: {np.nanmean(recall):.2%}")
    for label, value in zip(classes, recall):
        print(f"类别 {label} 实际召回率: {value:.2%}")
    data = dict(label=labels, closed_prediction=pred, open_prediction=opened,
                unknown_score=unknown_score, snr=snrs)
    render(output, embeddings, data, oscr_curve(labels, pred, unknown_score), result,
           classes, thresholds, seed)
