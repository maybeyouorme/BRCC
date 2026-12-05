import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from open_recognition.config import Config
from CROSR.config import DATA_ROOT
from CROSR.dataset import make_splits
from ConOSR.evaluator import DEFAULT_SCORE, calibrate, evaluate
from ConOSR.models import ConOSRNet
from ConOSR.train import train_model


def main():
    defaults = Config()
    parser = argparse.ArgumentParser(description='LLR 信道编码开集识别 ConOSR 对比实验')
    parser.add_argument('--mode', choices=['train', 'eval', 'both'], default='both')
    parser.add_argument('--score', choices=['max-logit', 'mahalanobis'], default=DEFAULT_SCORE,
                        help='默认使用马氏距离扩展，max-logit 用于复现原始 ConOSR 评分')
    parser.add_argument('--known-dir', type=Path, default=DATA_ROOT / '12dBknown_codes')
    parser.add_argument('--unknown-dir', type=Path, default=DATA_ROOT / '1unknown_codes')
    parser.add_argument('--save-dir', type=Path, default=Path(__file__).resolve().parent / 'checkpoints1')
    parser.add_argument('--epochs', type=int, default=defaults.epochs, help="两个阶段合计的最大轮数")
    parser.add_argument('--classifier-epochs', type=int, default=20)
    parser.add_argument('--batch-size', type=int, default=defaults.batch_size)
    parser.add_argument('--learning-rate', type=float, default=defaults.learning_rate)
    parser.add_argument('--patience', type=int, default=defaults.patience)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    cfg = parser.parse_args()
    cfg.stratify = 'fine'
    if min(cfg.epochs, cfg.classifier_epochs, cfg.batch_size, cfg.patience) < 1:
        parser.error('epochs and batch size must be positive')
    if cfg.mode != 'eval' and cfg.epochs <= cfg.classifier_epochs:
        parser.error('--epochs must exceed --classifier-epochs to allow encoder training')
    device = torch.device(cfg.device)
    torch.manual_seed(cfg.seed)
    loaders, classes, length = make_splits(cfg, device)
    if len(classes) < 2:
        parser.error('ConOSR requires at least two known classes')
    model = ConOSRNet(len(classes)).to(device)
    path = cfg.save_dir / 'model.pth'
    protocol = dict(classes=classes, length=length, seed=cfg.seed, known_dir=str(cfg.known_dir.resolve()))
    if cfg.mode in ('train', 'both'):
        train_model(model, loaders, len(classes), cfg, device)
        thresholds = calibrate(model, loaders['val'], len(classes), device)
        cfg.save_dir.mkdir(parents=True, exist_ok=True)
        torch.save(dict(model=model.state_dict(), thresholds=thresholds, protocol=protocol), path)
    else:
        state = torch.load(path, map_location=device)
        if state['protocol'] != protocol:
            raise ValueError('Known data, class mapping, sequence length or split seed differs from checkpoint')
        model.load_state_dict(state['model'])
        thresholds = state['thresholds']
    if cfg.mode in ('both', 'eval'):
        output = cfg.save_dir / ('results' if cfg.score == 'max-logit' else 'results_mahalanobis')
        print(f"OSR score: {cfg.score} | Results: {output}", flush=True)
        evaluate(model, loaders, thresholds, device, output, classes, cfg.seed, cfg.score)


if __name__ == '__main__':
    main()
"""
conda activate lyb_brcc
python main.py --mode both

python main.py --mode both \
  --unknown-dir "/data/project_lyb/Open data/matfile/4unknown_codes" \
  --save-dir ConOSR/checkpoints4
"""