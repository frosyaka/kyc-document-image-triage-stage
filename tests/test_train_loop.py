import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from src.training.losses import build_cross_entropy_loss, compute_class_weights
from src.training.train_loop import train_model, train_one_epoch
from src.training.validate import validate


class TinyImageDataset(Dataset):
    def __init__(self, num_samples=12, num_classes=2):
        generator = torch.Generator().manual_seed(42)
        self.images = torch.randn(num_samples, 3, 8, 8, generator=generator)
        self.labels = torch.tensor(
            [index % num_classes for index in range(num_samples)],
            dtype=torch.long,
        )

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return {
            "image": self.images[index],
            "label": int(self.labels[index]),
            "sample_id": f"sample_{index}",
        }


def _build_tiny_model(num_classes=2):
    return nn.Sequential(
        nn.Flatten(),
        nn.Linear(3 * 8 * 8, num_classes),
    )


def test_train_one_epoch_returns_metrics():
    dataset = TinyImageDataset(num_samples=8, num_classes=2)
    loader = DataLoader(dataset, batch_size=4, shuffle=False)

    model = _build_tiny_model(num_classes=2)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    device = torch.device("cpu")

    metrics = train_one_epoch(
        model=model,
        dataloader=loader,
        criterion=criterion,
        optimizer=optimizer,
        device=device,
        use_tqdm=False,
    )

    assert set(metrics.keys()) == {
        "loss",
        "accuracy",
        "macro_f1",
        "weighted_f1",
    }
    assert metrics["loss"] >= 0.0
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert 0.0 <= metrics["macro_f1"] <= 1.0
    assert 0.0 <= metrics["weighted_f1"] <= 1.0


def test_validate_returns_metrics_and_predictions():
    dataset = TinyImageDataset(num_samples=8, num_classes=2)
    loader = DataLoader(dataset, batch_size=4, shuffle=False)

    model = _build_tiny_model(num_classes=2)
    criterion = nn.CrossEntropyLoss()
    device = torch.device("cpu")

    metrics = validate(
        model=model,
        dataloader=loader,
        criterion=criterion,
        device=device,
    )

    assert metrics["loss"] >= 0.0
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert 0.0 <= metrics["macro_f1"] <= 1.0
    assert 0.0 <= metrics["weighted_f1"] <= 1.0
    assert len(metrics["y_true"]) == 8
    assert len(metrics["y_pred"]) == 8
    assert len(metrics["confidence"]) == 8
    assert metrics["probabilities"].shape == (8, 2)


def test_train_model_saves_best_and_last_checkpoints(tmp_path):
    train_dataset = TinyImageDataset(num_samples=12, num_classes=2)
    val_dataset = TinyImageDataset(num_samples=8, num_classes=2)

    train_loader = DataLoader(train_dataset, batch_size=4, shuffle=False)
    val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False)

    model = _build_tiny_model(num_classes=2)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=1,
    )

    result = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        device=torch.device("cpu"),
        num_epochs=2,
        checkpoint_dir=tmp_path,
        class_to_idx={"A": 0, "B": 1},
        config={"experiment_name": "tiny_train_loop_test"},
        monitor="val_macro_f1",
        early_stopping_patience=2,
        use_tqdm=False,
    )

    assert (tmp_path / "best.pt").exists()
    assert (tmp_path / "last.pt").exists()
    assert result["best_epoch"] >= 1
    assert result["best_score"] >= 0.0
    assert len(result["history"]) >= 1


def test_compute_class_weights_and_build_loss():
    labels = [0, 0, 0, 1]
    weights = compute_class_weights(labels=labels, num_classes=2)

    assert weights.shape == (2,)
    assert weights[1] > weights[0]

    criterion = build_cross_entropy_loss(class_weights=weights, device=torch.device("cpu"))
    assert isinstance(criterion, nn.CrossEntropyLoss)
