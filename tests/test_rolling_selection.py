"""Rolling windows share weights, but validation losses need not be comparable."""
from types import SimpleNamespace

import pytest
import torch
from torch.utils.data import DataLoader

from training.trainer import RollingWindowTrainer


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.zeros(()))

    def forward(self, x):
        return {"rank_score": x, "vol_pred": self.scale.expand_as(x)}


def samples(target):
    return [
        {
            "x": torch.tensor([x]),
            "rank_target": torch.tensor([x]),
            "vol_target": torch.tensor([target]),
            "date": "2026-01-02",
        }
        for x in (0.0, 1.0)
    ]


def make_trainer(tmp_path, second_val):
    config = SimpleNamespace(
        DEVICE="cpu", LEARNING_RATE=0.05, WEIGHT_DECAY=0.0,
        LAMBDA_VOL=1.0, LAMBDA_DECOMP=0.0, INPUT_DIM=1,
        PATIENCE=1, BATCH_SIZE=2, EPOCHS=2,
    )

    def generate(start, *_):
        # The second window improves, but even its minimum loss is larger
        # than the first window's. Each batch has one valid ranking pair.
        if start == 0:
            return samples(0.15), samples(0.15), samples(0.15)
        return samples(3.0), samples(second_val), samples(3.0)

    trainer = RollingWindowTrainer(
        TinyModel(), config, generate, window_size=30, step_size=10,
        train_loader=DataLoader(samples(0.15), batch_size=2), log_dir=tmp_path,
    )
    if trainer.writer is not None:
        trainer.writer.close()
        trainer.writer = None
    return trainer


def test_higher_loss_window_keeps_its_own_best_weights(tmp_path):
    trainer = make_trainer(tmp_path, second_val=3.0)
    model = trainer.train_rolling(total_days=50)

    # Two Adam updates per window. A stale first-window checkpoint gives ~0.10.
    assert 0.19 < model.scale.item() < 0.21
    assert trainer.best_val_loss == pytest.approx((3.0 - model.scale.item()) ** 2)
    assert trainer.patience_counter == 0
    assert len(trainer.window_results) == 2


def test_current_window_can_restore_its_first_epoch(tmp_path):
    trainer = make_trainer(tmp_path, second_val=0.0)
    model = trainer.train_rolling(total_days=50)

    # The second update worsens validation. Keep window 2 epoch 1 (~0.15).
    assert 0.14 < model.scale.item() < 0.16
    assert trainer.best_val_loss == pytest.approx(model.scale.item() ** 2)


@pytest.mark.parametrize("nonfinite", [float("nan"), float("inf")])
def test_nonfinite_validation_cannot_reuse_old_checkpoint(tmp_path, nonfinite):
    trainer = make_trainer(tmp_path, second_val=nonfinite)
    with pytest.raises(RuntimeError, match="validation"):
        trainer.train_rolling(total_days=50)
    assert len(trainer.window_results) == 1
