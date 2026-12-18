from dataclasses import replace

import pytest
import torch

from pfns.batch_shape_sampler import BatchShapeSamplerConfig
from pfns.model.criterions import CrossEntropyConfig
from pfns.model.model_config import ModelConfig
from pfns.optimizer import OptimizerConfig
from pfns.priors.data_loading import StandardDataLoader
from pfns.priors.prior import AdhocPriorConfig
from pfns.train import MainConfig, load_config, save_checkpoint, train

CONFIG = MainConfig(
    priors=[AdhocPriorConfig(prior_names="associative_recall")],
    optimizer=OptimizerConfig(optimizer="adamw", lr=0.001),
    model=ModelConfig(criterion=CrossEntropyConfig(num_classes=10), emsize=8, nhid=16, nlayers=1, nhead=2),
    batch_shape_sampler=BatchShapeSamplerConfig(batch_size=2, max_seq_len=8, min_single_eval_pos=3, max_num_features=2),
    epochs=1, steps_per_epoch=3, validation_period=1, test_steps_per_epoch=1, scheduler="constant",
    train_mixed_precision=False, train_state_dict_save_path="checkpoint.pt", train_state_dict_load_path="checkpoint.pt",
)


@pytest.mark.parametrize("num_workers", [0, 2])
def test_validation_data_and_resume(num_workers, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    batches, original_iter = [], StandardDataLoader.__iter__

    def record(loader):
        for batch in original_iter(loader):
            batches.append((batch.step, batch.x.clone()))
            yield batch

    def run(config, first):
        batches.clear()
        train(config, device="cpu")
        assert [step for step, _ in batches] == [first, first + 1, first + 2, first]
        assert not torch.equal(batches[0][1], batches[-1][1])  # the validation batch is not a training batch

    monkeypatch.setattr(StandardDataLoader, "__iter__", record)
    run(replace(CONFIG, num_workers=num_workers), 10000)
    run(replace(load_config("checkpoint.pt"), epochs=2), 20000)  # resumes instead of replaying epoch 1


def test_failed_save_keeps_previous_checkpoint(tmp_path, monkeypatch):
    path = tmp_path / "checkpoint.pt"
    path.write_bytes(b"previous")
    model = torch.nn.Linear(2, 1)

    def fail(checkpoint, destination):
        open(destination, "wb").write(b"incomplete")
        raise OSError("disk full")

    monkeypatch.setattr(torch, "save", fail)
    with pytest.raises(OSError):
        save_checkpoint(model, CONFIG.optimizer.create_optimizer(model.parameters()), path, 2, CONFIG)
    assert path.read_bytes() == b"previous" and list(tmp_path.iterdir()) == [path]
