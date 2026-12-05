"""Run the CROSR baseline on channel-code LLR sequences."""

import argparse
import sys
from pathlib import Path

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from CROSR.config import Config


def parse_args():
    defaults = Config()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('train', 'eval', 'both'), default='both')
    for option in ('known_dir', 'unknown_dir', 'save_dir'):
        parser.add_argument('--' + option.replace('_', '-'), type=Path, default=getattr(defaults, option))
    for option in ('seed', 'batch_size', 'epochs', 'patience', 'tail_size'):
        parser.add_argument('--' + option.replace('_', '-'), type=int, default=getattr(defaults, option))
    for option in ('learning_rate', 'recon_weight', 'z_weight', 'known_recall'):
        parser.add_argument('--' + option.replace('_', '-'), type=float, default=getattr(defaults, option))
    parser.add_argument('--stratify', choices=('fine', 'coarse'), default=defaults.stratify)
    parser.add_argument('--evt-backend', choices=('scipy', 'libmr'), default=defaults.evt_backend)
    parser.add_argument('--device', help='cpu, cuda, cuda:0, etc. Default: select automatically')
    args = vars(parser.parse_args())
    mode = args.pop('mode')
    cfg = Config(**args)
    if not (min(cfg.batch_size, cfg.epochs, cfg.patience) > 0 and cfg.tail_size >= 2):
        parser.error('batch size, epochs and patience must be positive, and tail size at least 2')
    if not (cfg.learning_rate > 0 and cfg.recon_weight > 0 and cfg.z_weight > 0):
        parser.error('learning rate, reconstruction weight and latent weight must be positive')
    if not 0 < cfg.known_recall <= 1:
        parser.error('known recall must be in (0, 1]')
    return mode, cfg


def main():
    mode, cfg = parse_args()

    import torch

    from CROSR.dataset import make_splits
    from CROSR.evaluator import evaluate
    from CROSR.models import CROSRNet
    from CROSR.train import calibrate_batchnorm, train_model

    checkpoint_path = cfg.save_dir / 'best_model.pth'
    if mode == 'eval' and not checkpoint_path.is_file():
        raise FileNotFoundError(f'Run training before evaluation. Missing {checkpoint_path}')
    if cfg.evt_backend == 'libmr' and mode != 'train':
        try:
            import libmr
        except ImportError as error:
            raise RuntimeError('--evt-backend libmr requires the libmr package.') from error

    torch.manual_seed(cfg.seed)
    device = torch.device(cfg.device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    loaders, classes, seq_len = make_splits(cfg, device)
    metadata = {
        'classes': classes, 'seq_len': seq_len, 'seed': cfg.seed, 'stratify': cfg.stratify,
        'known_dir': str(cfg.known_dir.resolve()),
    }
    model = CROSRNet(len(classes)).to(device)
    print(f'CROSR | device={device} | sequence length={seq_len} | '
          f'parameters={sum(p.numel() for p in model.parameters()):,}')

    if mode in ('train', 'both'):
        cfg.save_dir.mkdir(parents=True, exist_ok=True)
        train_model(model, loaders, cfg, device, metadata)
    if mode in ('eval', 'both'):
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
        if checkpoint['data'] != metadata:
            raise ValueError('Checkpoint and evaluation data disagree on the known-data split or labels.')
        model.load_state_dict(checkpoint['model'])
        if not checkpoint.get('batchnorm_calibrated', False):
            print('Calibrating legacy BatchNorm statistics on known training samples.')
            calibrate_batchnorm(model, loaders['train'], device, cfg.seed)
        evaluate(model, loaders, cfg, device, classes, checkpoint['epoch'])


if __name__ == '__main__':
    main()


"""
默认1个未知类:
conda activate lyb_brcc
cd /data/project_lyb/BRCC/CROSR
python main.py --mode both
只训练用 --mode train,已有模型时只评估用 --mode eval。

python main.py --mode both \
  --unknown-dir '/data/project_lyb/Open data/matfile/3unknown_codes' \
  --save-dir ./checkpoints3  
"""