import torch
import torch.nn as nn

from src.training.checkpointing import load_checkpoint, save_checkpoint


def test_checkpoint_save_load_contains_required_fields(tmp_path):
    model = nn.Linear(4, 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    checkpoint_path = tmp_path / "best.pt"

    save_checkpoint(
        path=checkpoint_path,
        model=model,
        optimizer=optimizer,
        epoch=1,
        best_val_macro_f1=0.5,
        class_to_idx={"A": 0, "B": 1},
        config={"experiment_name": "checkpoint_unit_test"},
    )

    checkpoint = load_checkpoint(
        path=checkpoint_path,
        model=None,
        optimizer=None,
        map_location="cpu",
    )

    assert checkpoint_path.exists()
    assert "model_state_dict" in checkpoint
    assert "optimizer_state_dict" in checkpoint
    assert "epoch" in checkpoint
    assert "best_val_macro_f1" in checkpoint
    assert "class_to_idx" in checkpoint
    assert "config" in checkpoint
    assert checkpoint["config"]["experiment_name"] == "checkpoint_unit_test"
