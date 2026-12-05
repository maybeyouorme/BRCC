from itertools import islice

from tqdm import tqdm

import torch
from torch.nn import functional as F


def run_epoch(model, loader, cfg, device, optimizer=None, epoch=None):
    training = optimizer is not None
    model.train(training)
    totals = dict(loss=0.0, classification=0.0, reconstruction=0.0, accuracy=0.0)
    batches = tqdm(loader, desc=f"Epoch {epoch}/{cfg.epochs} Training") if training else loader
    with torch.set_grad_enabled(training):
        for x, y, _ in batches:
            x, y = x.to(device), y.to(device)
            logits, reconstructed = model(x)
            classification = F.cross_entropy(logits, y)
            reconstruction = F.mse_loss(reconstructed, x)
            loss = classification + cfg.recon_weight * reconstruction
            if training:
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                batches.set_postfix(Loss=f"{loss.item():.4f}",
                                    CoarseAcc=f"{(logits.argmax(1) == y).float().mean().item():.3f}",
                                    Recon=f"{reconstruction.item():.6f}")
            totals['loss'] += loss.item() * len(y)
            totals['classification'] += classification.item() * len(y)
            totals['reconstruction'] += reconstruction.item() * len(y)
            totals['accuracy'] += (logits.argmax(1) == y).sum().item()
    return {key: value / len(loader.dataset) for key, value in totals.items()}


@torch.no_grad()
def calibrate_batchnorm(model, train_loader, device, seed):
    """Estimate inference-time moments on a reproducible subset of known training data."""
    loader = torch.utils.data.DataLoader(
        train_loader.dataset, batch_size=train_loader.batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    model.eval()
    layers = [layer for layer in model.modules() if isinstance(layer, torch.nn.BatchNorm1d)]
    momenta = [layer.momentum for layer in layers]
    try:
        for layer in layers:
            layer.reset_running_stats()
            layer.momentum = None
            layer.train()
        for x, _, _ in islice(loader, 16):
            model(x.to(device), reconstruct=False)
    finally:
        for layer, momentum in zip(layers, momenta):
            layer.momentum = momentum
        model.eval()


def train_model(model, loaders, cfg, device, metadata):
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=10, min_lr=1e-6
    )
    print("--- Start CROSR Training ---")
    print(f"Total Epochs: {cfg.epochs}, Device: {device}, Patience: {cfg.patience}")
    best_loss = float('inf')
    best_epoch = 0
    for epoch in range(1, cfg.epochs + 1):
        train = run_epoch(model, loaders['train'], cfg, device, optimizer, epoch)
        calibrate_batchnorm(model, loaders['train'], device, cfg.seed)
        val = run_epoch(model, loaders['val'], cfg, device)
        previous_lr = optimizer.param_groups[0]['lr']
        print(f"\n[Epoch {epoch}/{cfg.epochs}]")
        print(f"  Train Loss: {train['loss']:.4f} (Recon: {train['reconstruction']:.6f}, "
              f"CoarseAcc: {train['accuracy']:.2%})")
        print(f"  Val Loss  : {val['loss']:.4f} (CoarseAcc: {val['accuracy']:.2%})")
        scheduler.step(val['loss'])
        next_lr = optimizer.param_groups[0]['lr']
        if next_lr < previous_lr:
            print(f"  Learning rate reduced to {next_lr:g}")
        if val['loss'] < best_loss:
            best_loss, best_epoch = val['loss'], epoch
            temp_path = cfg.save_dir / 'best_model.tmp'
            torch.save({'model': model.state_dict(), 'data': metadata, 'epoch': epoch,
                        'batchnorm_calibrated': True}, temp_path)
            temp_path.replace(cfg.save_dir / 'best_model.pth')
            print(f"✅ Best Model Saved! (Epoch {best_epoch})")
        else:
            print(f"ℹ️ No improvement ({epoch - best_epoch}/{cfg.patience})")
        if best_epoch == 0:
            raise RuntimeError('Training produced no finite validation loss.')
        if epoch - best_epoch >= cfg.patience:
            print(f"Early Stopping! Best Epoch: {best_epoch}")
            break
    print(f"Training Finished. Best Val Loss: {best_loss:.4f} at Epoch {best_epoch}")
