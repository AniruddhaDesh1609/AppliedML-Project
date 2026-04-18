import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def accuracy_from_logits(logits, targets):
    preds = logits.argmax(dim=1)
    correct = (preds == targets).sum().item()
    return correct, targets.size(0)


def _gradient_snapshot(model):
    gradient_norms = [param.grad.detach().norm(2).item() for param in model.parameters() if param.grad is not None]
    if not gradient_norms:
        return {
            "grad_norm_mean": 0.0,
            "grad_norm_max": 0.0,
            "grad_norm_first": 0.0,
            "grad_norm_last": 0.0,
        }
    return {
        "grad_norm_mean": float(np.mean(gradient_norms)),
        "grad_norm_max": float(np.max(gradient_norms)),
        "grad_norm_first": float(gradient_norms[0]),
        "grad_norm_last": float(gradient_norms[-1]),
    }


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    gradient_sums = {
        "grad_norm_mean": 0.0,
        "grad_norm_max": 0.0,
        "grad_norm_first": 0.0,
        "grad_norm_last": 0.0,
    }
    batch_count = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        gradient_stats = _gradient_snapshot(model)
        optimizer.step()

        batch_size = labels.size(0)
        batch_correct, batch_total = accuracy_from_logits(logits, labels)
        total_loss += loss.item() * batch_size
        correct += batch_correct
        total += batch_total
        for key, value in gradient_stats.items():
            gradient_sums[key] += value
        batch_count += 1

    stats = {"loss": total_loss / total, "accuracy": correct / total}
    for key, total_value in gradient_sums.items():
        stats[key] = total_value / max(batch_count, 1)
    return stats


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        logits = model(images)
        loss = criterion(logits, labels)

        batch_size = labels.size(0)
        batch_correct, batch_total = accuracy_from_logits(logits, labels)
        total_loss += loss.item() * batch_size
        correct += batch_correct
        total += batch_total

    return {"loss": total_loss / total, "accuracy": correct / total}


def fit_model(
    model,
    train_loader,
    validation_loader,
    criterion,
    optimizer,
    scheduler,
    device,
    epochs,
    checkpoint_path,
    checkpoint_metadata=None,
):
    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    history = {
        "epoch": [],
        "train_loss": [],
        "train_accuracy": [],
        "validation_loss": [],
        "validation_accuracy": [],
        "epoch_time": [],
        "learning_rate": [],
        "grad_norm_mean": [],
        "grad_norm_max": [],
        "grad_norm_first": [],
        "grad_norm_last": [],
    }
    best_acc = -1.0
    best_epoch = -1
    total_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        epoch_start = time.perf_counter()
        train_stats = train_one_epoch(model, train_loader, criterion, optimizer, device)
        validation_stats = evaluate(model, validation_loader, criterion, device)
        if scheduler is not None:
            scheduler.step()

        epoch_time = time.perf_counter() - epoch_start
        lr = optimizer.param_groups[0]["lr"]

        history["epoch"].append(epoch)
        history["train_loss"].append(train_stats["loss"])
        history["train_accuracy"].append(train_stats["accuracy"])
        history["validation_loss"].append(validation_stats["loss"])
        history["validation_accuracy"].append(validation_stats["accuracy"])
        history["epoch_time"].append(epoch_time)
        history["learning_rate"].append(lr)
        history["grad_norm_mean"].append(train_stats["grad_norm_mean"])
        history["grad_norm_max"].append(train_stats["grad_norm_max"])
        history["grad_norm_first"].append(train_stats["grad_norm_first"])
        history["grad_norm_last"].append(train_stats["grad_norm_last"])

        if validation_stats["accuracy"] > best_acc:
            best_acc = validation_stats["accuracy"]
            best_epoch = epoch
            payload = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "validation_accuracy": best_acc,
                "validation_loss": validation_stats["loss"],
            }
            if checkpoint_metadata:
                payload.update(checkpoint_metadata)
            torch.save(payload, checkpoint_path)

        print(
            f"Epoch {epoch:02d}/{epochs} | "
            f"train loss {train_stats['loss']:.4f} acc {train_stats['accuracy']:.4f} | "
            f"val loss {validation_stats['loss']:.4f} acc {validation_stats['accuracy']:.4f} | "
            f"grad {train_stats['grad_norm_mean']:.4f} | "
            f"{epoch_time:.1f}s"
        )

    history["total_time"] = time.perf_counter() - total_start
    history["best_validation_accuracy"] = best_acc
    history["best_epoch"] = best_epoch
    return history


def save_history_json(history, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(history, f, indent=2)


def save_history_csv(history, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = [k for k, v in history.items() if isinstance(v, list)]
    rows = zip(*(history[k] for k in keys))
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(keys)
        writer.writerows(rows)


def load_checkpoint_into_model(model, checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    return checkpoint
