from copy import deepcopy

import torch
from tqdm import tqdm
import torch.nn.functional as F


def augment(x):
    # 保留符号与序列顺序，每个样本独立扰动 LLR 幅度。
    gain = x.new_empty(len(x), 1).uniform_(0.9, 1.1)
    return x * gain


def smooth_labels(labels, classes, smoothing):
    targets = F.one_hot(labels, classes).float()
    return targets * (1 - smoothing) + (1 - targets) * smoothing / (classes - 1)


def contrastive_loss(model, x, targets):
    perm = torch.randperm(len(x), device=x.device)
    lam = torch.rand((), device=x.device)  # Beta(1, 1)
    projections = []
    for _ in range(2):
        view = augment(x)
        mixed = lam * view + (1 - lam) * view[perm]
        projections.append(model.projector(model.encode(torch.cat([view, mixed]))))
    z = F.normalize(torch.cat(projections))
    labels = F.normalize(torch.cat([targets, lam * targets + (1 - lam) * targets[perm]]))
    weights = (labels @ labels.T).repeat(2, 2)
    diagonal = torch.eye(len(z), dtype=torch.bool, device=x.device)
    weights = weights.masked_fill(diagonal, 0)
    logits = (z @ z.T) / 0.1
    normalizer = logits.masked_fill(diagonal, -torch.inf).logsumexp(1, keepdim=True)
    return -((weights * (logits - normalizer)).sum(1) / weights.sum(1)).sum()


def run_epoch(model, loader, classes, device, phase, optimizer=None):
    training = optimizer is not None
    model.train(training)
    if phase == 'Classifier':
        model.encoder.eval()
    total = 0.0
    with torch.set_grad_enabled(training):
        for x, y, _ in loader:
            x, y = x.to(device), y.to(device)
            if phase == 'Contrastive':
                loss = contrastive_loss(model, x, smooth_labels(y, classes, 0.2)) / (4 * len(x))
            else:
                with torch.no_grad():
                    features = model.encode(augment(x) if training else x)
                logits = model.classifier(features)
                loss = -(logits.log_softmax(1) * smooth_labels(y, classes, 0.1)).sum(1).mean()
            batch_loss = loss.item()
            if training:
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                stats = {'Loss': f'{batch_loss:.4f}'}
                if phase == 'Contrastive':
                    stats['Ctrst'] = f'{batch_loss:.4f}'
                else:
                    accuracy = (logits.argmax(1) == y).float().mean().item()
                    stats['CoarseAcc'] = f'{accuracy:.3f}'
                if isinstance(loader, tqdm):
                    loader.set_postfix(stats)
            total += batch_loss
    return total / len(loader)


def train_model(model, loaders, classes, cfg, device):
    stages = [('Contrastive', cfg.epochs - cfg.classifier_epochs),
              ('Classifier', cfg.classifier_epochs)]
    print(f"DEBUG: Training with {classes} coarse classes")
    for phase, epochs in stages:
        print(f"--- Start OSR Training ({phase}) ---")
        print(f"Total Epochs: {epochs}, Device: {device}")
        parameters = (list(model.encoder.parameters()) + list(model.projector.parameters())
                      if phase == 'Contrastive' else model.classifier.parameters())
        model.zero_grad(set_to_none=True)
        optimizer = torch.optim.Adam(parameters, lr=cfg.learning_rate, weight_decay=1e-5)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=10, min_lr=1e-6)
        best_loss = float('inf')
        best_state = None
        for epoch in range(1, epochs + 1):
            with tqdm(loaders['train'], desc=f"Epoch {epoch}/{epochs} Training") as pbar:
                train_loss = run_epoch(model, pbar, classes, device, phase, optimizer)
            # 固定验证增强与 Mixup，使不同轮次的验证损失可比。
            devices = [next(model.parameters()).device] if device.type == 'cuda' else []
            with torch.random.fork_rng(devices=devices):
                torch.random.default_generator.manual_seed(cfg.seed)
                if devices:
                    with torch.cuda.device(devices[0]):
                        torch.cuda.manual_seed(cfg.seed)
                val_loss = run_epoch(model, loaders['val'], classes, device, phase)
            scheduler.step(val_loss)
            print(f"\n[Epoch {epoch}/{epochs}]")
            print(f"  Train Loss: {train_loss:.4f}")
            print(f"  Val Loss  : {val_loss:.4f}")
            if val_loss < best_loss:
                best_loss, best_epoch = val_loss, epoch
                best_state = deepcopy(model.state_dict())
                print(f"✅ Best Model Saved! (Epoch {best_epoch})")
            elif best_state is None:
                raise ValueError(f'{phase} validation loss is not finite')
            else:
                print(f"ℹ️ No improvement ({epoch - best_epoch}/{cfg.patience})")
            if epoch - best_epoch >= cfg.patience:
                print(f"Early Stopping! Best Epoch: {best_epoch}")
                break
        model.load_state_dict(best_state)
        print(f"\nTraining Finished. Best Val Loss: {best_loss:.4f} at Epoch {best_epoch}")
