import torch
import torch.nn as nn

from src.training.checkpointing import load_checkpoint, save_checkpoint


def test_checkpoint_save_load(tmp_path):
    model = nn.Linear(4, 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    checkpoint_path = tmp_path / "checkpoint.pt"

    save_checkpoint(
        path=checkpoint_path,
        model=model,
        optimizer=optimizer,
        epoch=3,
        best_val_macro_f1=0.75,
        class_to_idx={"A": 0, "B": 1},
        config={"experiment_name": "unit_test"},
    )

    assert checkpoint_path.exists()

    loaded_model = nn.Linear(4, 2)
    loaded_optimizer = torch.optim.AdamW(loaded_model.parameters(), lr=1e-3)

    checkpoint = load_checkpoint(
        path=checkpoint_path,
        model=loaded_model,
        optimizer=loaded_optimizer,
        map_location="cpu",
    )

    assert checkpoint["epoch"] == 3
    assert checkpoint["best_val_macro_f1"] == 0.75
    assert checkpoint["class_to_idx"] == {"A": 0, "B": 1}
    assert checkpoint["config"]["experiment_name"] == "unit_test"

    for original_parameter, loaded_parameter in zip(
        model.parameters(),
        loaded_model.parameters(),
    ):
        assert torch.equal(original_parameter, loaded_parameter)
