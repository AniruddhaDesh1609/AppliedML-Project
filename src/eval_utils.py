import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix


@torch.no_grad()
def collect_predictions(model, loader, device):
    model.eval()
    y_true = []
    y_pred = []
    confidence = []

    for images, labels in loader:
        images = images.to(device)
        logits = model(images)
        probabilities = torch.softmax(logits, dim=1)
        conf, preds = probabilities.max(dim=1)

        y_true.extend(labels.cpu().numpy().tolist())
        y_pred.extend(preds.cpu().numpy().tolist())
        confidence.extend(conf.cpu().numpy().tolist())

    return {
        "y_true": np.array(y_true),
        "y_pred": np.array(y_pred),
        "confidence": np.array(confidence),
    }


def make_confusion_matrix(y_true, y_pred):
    return confusion_matrix(y_true, y_pred)


def make_classification_report(y_true, y_pred, class_names):
    return classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )


def make_per_class_accuracy(y_true, y_pred, class_names):
    rows = []
    for class_index, class_name in enumerate(class_names):
        mask = y_true == class_index
        total = int(mask.sum())
        correct = int((y_pred[mask] == class_index).sum())
        accuracy = correct / total if total else 0.0
        rows.append(
            {
                "class": class_name,
                "correct": correct,
                "total": total,
                "accuracy": accuracy,
            }
        )
    return rows


def make_misclassification_distribution(y_true, y_pred, class_names):
    rows = []
    for class_index, class_name in enumerate(class_names):
        mask = y_true == class_index
        total = int(mask.sum())
        mistakes = int((y_pred[mask] != class_index).sum())
        rows.append(
            {
                "class": class_name,
                "misclassified": mistakes,
                "total": total,
                "misclassification_rate": mistakes / total if total else 0.0,
            }
        )
    return rows


@torch.no_grad()
def collect_prediction_examples(model, loader, device, max_items=16, correct=True):
    model.eval()
    examples = []

    for images, labels in loader:
        device_images = images.to(device)
        logits = model(device_images)
        probabilities = torch.softmax(logits, dim=1)
        confidence, preds = probabilities.max(dim=1)
        labels_cpu = labels.cpu()
        preds_cpu = preds.cpu()
        confidence_cpu = confidence.cpu()

        for i in range(images.size(0)):
            is_correct = preds_cpu[i].item() == labels_cpu[i].item()
            if is_correct == correct:
                examples.append(
                    {
                        "image": images[i].cpu(),
                        "label": labels_cpu[i].item(),
                        "prediction": preds_cpu[i].item(),
                        "confidence": confidence_cpu[i].item(),
                    }
                )
            if len(examples) >= max_items:
                return examples

    return examples


def save_json(data, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(data, f, indent=2)
