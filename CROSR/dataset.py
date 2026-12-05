import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset, TensorDataset

from open_recognition.dataset import ChannelCodeDataset


def load_codes(directory):
    datasets = [ChannelCodeDataset(path) for path in sorted(directory.glob('*.mat'))]
    if not datasets:
        raise FileNotFoundError(f'No .mat files found in {directory}')
    return tuple(
        np.concatenate([getattr(dataset, field) for dataset in datasets])
        for field in ('features', 'coarse_labels', 'fine_labels', 'snrs')
    )


def make_splits(cfg, device):
    x, coarse, fine, snrs = load_codes(cfg.known_dir)
    x_unknown, unknown_classes, _, unknown_snrs = load_codes(cfg.unknown_dir)
    if x.shape[1] != x_unknown.shape[1]:
        raise ValueError('Known and unknown LLR sequences must have the same length.')
    overlap = np.intersect1d(coarse, unknown_classes)
    if overlap.size:
        raise ValueError(f'Known and unknown directories share coarse labels: {overlap.tolist()}')

    classes, labels = np.unique(coarse, return_inverse=True)
    stratification = fine if cfg.stratify == 'fine' else labels
    train, remaining = train_test_split(
        np.arange(len(x)), test_size=0.2, random_state=cfg.seed, stratify=stratification
    )
    val, test = train_test_split(
        remaining, test_size=0.5, random_state=cfg.seed, stratify=stratification[remaining]
    )
    _, unknown_test = train_test_split(
        np.arange(len(x_unknown)), test_size=0.5, random_state=cfg.seed
    )

    known = TensorDataset(torch.from_numpy(x), torch.from_numpy(labels), torch.from_numpy(snrs))
    unknown = TensorDataset(
        torch.from_numpy(x_unknown),
        torch.full((len(x_unknown),), -1, dtype=torch.long),
        torch.from_numpy(unknown_snrs),
    )
    subsets = {
        'train': Subset(known, train.tolist()),
        'val': Subset(known, val.tolist()),
        'test': Subset(known, test.tolist()),
        'unknown_test': Subset(unknown, unknown_test.tolist()),
    }
    loaders = {
        name: DataLoader(
            subset, batch_size=cfg.batch_size, shuffle=name == 'train',
            pin_memory=device.type == 'cuda',
            generator=torch.Generator().manual_seed(cfg.seed),
        )
        for name, subset in subsets.items()
    }
    print('Split sizes:', {name: len(subset) for name, subset in subsets.items()})
    print('Known class order:', classes.tolist())
    return loaders, classes.tolist(), x.shape[1]
