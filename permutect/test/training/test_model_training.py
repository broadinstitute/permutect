import itertools
from types import SimpleNamespace

import pytest
import torch
from torch.utils.tensorboard import SummaryWriter

from permutect.architecture.artifact_model import ArtifactModel
from permutect.architecture.artifact_model import load_model
from permutect.data.memory_mapped_data import MemoryMappedData
from permutect.data.reads_dataset import ReadsDataset
from permutect.test.host_reads import permutect_calls
from permutect.test.test_file_names import PREPROCESSED_DATA
from permutect.test.test_file_names import RELEASE_ARTIFACT_MODEL
from permutect.training import model_training
from permutect.training.balancer import Balancer
from permutect.training.downsampler import Downsampler
from permutect.training.downsampler import DownsamplingCollate
from permutect.utils.enums import Epoch


@pytest.fixture(scope="module")
def memory_mapped_data():
    return MemoryMappedData.load_from_tarfile(PREPROCESSED_DATA)


def run_validation_epoch(memory_mapped_data, tensorboard_dir, monkeypatch, epoch, epochs_per_evaluation, last_epoch):
    """
    run one validation epoch on small subsets of the data
    return whether the training Balancer changed and how many times the model was evaluated
    """
    device = torch.device("cpu")
    model = load_model(RELEASE_ARTIFACT_MODEL, device=device)
    train_dataset = ReadsDataset(memory_mapped_data, num_folds=10, folds_to_use=[0])
    valid_dataset = ReadsDataset(memory_mapped_data, num_folds=10, folds_to_use=[1])
    num_sources = train_dataset.num_sources()

    balancer = Balancer(num_sources=num_sources, device=device).to(device=device, dtype=model._dtype)
    downsampler = Downsampler(num_sources=num_sources).to(device=device, dtype=model._dtype)
    downsampler.optimize_downsampling_balance(train_dataset.count_totals_slvcd.to(device=device))
    collate = DownsamplingCollate(downsampler, model_training.DOWNSAMPLINGS_PER_BATCH)
    balancer_state_before = {name: tensor.clone() for name, tensor in balancer.state_dict().items()}

    evaluations = []

    def evaluate_model_spy(*args, **kwargs):
        evaluations.append(args)
        return evaluate_model(*args, **kwargs)

    evaluate_model = model_training.evaluate_model
    monkeypatch.setattr(model_training, "evaluate_model", evaluate_model_spy)

    # a validation epoch doesn't use the checkpoint, optimizer, or scheduler
    model_training.train_one_epoch(
        balancer,
        checkpoint=None,
        device=device,
        epoch=epoch,
        epoch_type=Epoch.VALID,
        epochs_per_evaluation=epochs_per_evaluation,
        last_epoch=last_epoch,
        model=model,
        num_sources=num_sources,
        summary_writer=SummaryWriter(tensorboard_dir),
        train_loader=train_dataset.make_data_loader(batch_size=64, collate_fn=collate),
        train_optimizer=None,
        train_scheduler=None,
        valid_loader=valid_dataset.make_data_loader(batch_size=64, collate_fn=collate),
    )

    balancer_changed = any(
        not torch.equal(tensor, balancer_state_before[name]) for name, tensor in balancer.state_dict().items()
    )
    return balancer_changed, len(evaluations)


def test_validation_and_evaluation_do_not_update_the_training_balancer(memory_mapped_data, tmp_path, monkeypatch):
    # the last epoch, when plots and the evaluation are due
    balancer_changed, num_evaluations = run_validation_epoch(
        memory_mapped_data, tmp_path, monkeypatch, epoch=1, epochs_per_evaluation=5, last_epoch=1
    )
    assert num_evaluations == 1
    assert not balancer_changed


def test_evaluation_only_runs_when_plots_are_due(memory_mapped_data, tmp_path, monkeypatch):
    _, num_evaluations = run_validation_epoch(
        memory_mapped_data, tmp_path, monkeypatch, epoch=1, epochs_per_evaluation=5, last_epoch=2
    )
    assert num_evaluations == 0


def test_validation_records_no_autograd_graph(memory_mapped_data, tmp_path, monkeypatch):
    # validation never backpropagates, so recording a graph for it would only waste time and memory
    logits_require_grad = []
    compute_batch_losses = ArtifactModel.compute_batch_losses

    def compute_batch_losses_spy(self, output, batch):
        logits_require_grad.append(output.logits_b.requires_grad)
        return compute_batch_losses(self, output, batch)

    monkeypatch.setattr(ArtifactModel, "compute_batch_losses", compute_batch_losses_spy)
    run_validation_epoch(memory_mapped_data, tmp_path, monkeypatch, epoch=1, epochs_per_evaluation=5, last_epoch=2)
    assert logits_require_grad and not any(logits_require_grad)


def count_permutect_value_reads(memory_mapped_data, num_batches: int, tensorboard_dir, monkeypatch) -> int:
    """
    the number of .item() and .tolist() calls by permutect's own code in a training epoch with num_batches batches of 16
    data, whose downsamplings were drawn beforehand, as the DataLoader's workers draw them
    """
    device = torch.device("cpu")
    model = load_model(RELEASE_ARTIFACT_MODEL, device=device)
    data = list(itertools.islice(memory_mapped_data.generate(), 16 * num_batches))
    collate = DownsamplingCollate(Downsampler(num_sources=1), model_training.DOWNSAMPLINGS_PER_BATCH)
    batches = [collate(data[n * 16 : (n + 1) * 16]) for n in range(num_batches)]
    optimizer = torch.optim.AdamW(model.parameters())
    with permutect_calls(monkeypatch, "item", "tolist") as calls:
        # not the first epoch, which doesn't report very large losses, nor one that makes plots
        model_training.train_one_epoch(
            Balancer(num_sources=1, device=device),
            checkpoint=SimpleNamespace(
                save_checkpoint_if_needed=lambda *a: None, load_checkpoint_if_needed=lambda *a: None
            ),
            device=device,
            epoch=2,
            epoch_type=Epoch.TRAIN,
            epochs_per_evaluation=5,
            last_epoch=3,
            model=model,
            num_sources=1,
            summary_writer=SummaryWriter(tensorboard_dir),
            train_loader=batches,
            train_optimizer=optimizer,
            train_scheduler=model_training.cosine_decay_schedule(optimizer, 3, 2 * num_batches),
            valid_loader=None,
        )
    return len(calls)


def test_training_reads_no_values_for_each_batch(memory_mapped_data, tmp_path, monkeypatch):
    # .item() and .tolist() make the CPU wait for the GPU, so permutect's training code reads values once per epoch,
    # not for each batch.  PyTorch's optimizers also call .item() every step, but on step counters on the CPU, which
    # don't wait.
    one_batch = count_permutect_value_reads(memory_mapped_data, 1, tmp_path / "one", monkeypatch)
    assert count_permutect_value_reads(memory_mapped_data, 3, tmp_path / "three", monkeypatch) == one_batch


def test_the_learning_rate_is_constant_then_decays_along_a_cosine():
    optimizer = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))], lr=0.001)
    num_epochs, steps_per_epoch = 8, 4
    schedule = model_training.cosine_decay_schedule(optimizer, num_epochs, steps_per_epoch)
    rates = []  # the learning rate of each step
    for _ in range(num_epochs * steps_per_epoch):
        rates.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        schedule.step()

    final_fraction = model_training.FINAL_LEARNING_RATE_FRACTION
    decay_start = (num_epochs - model_training.NUM_DECAY_EPOCHS) * steps_per_epoch
    decay_steps = model_training.NUM_DECAY_EPOCHS * steps_per_epoch
    assert all(rate == 0.001 for rate in rates[: decay_start + 1])
    assert all(earlier > later for earlier, later in zip(rates[decay_start:], rates[decay_start + 1 :]))
    assert rates[decay_start + decay_steps // 2] == pytest.approx(0.001 * (1 + final_fraction) / 2)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.001 * final_fraction)


def test_a_training_shorter_than_the_decay_decays_from_the_start_in_every_parameter_group():
    groups = [{"params": [torch.nn.Parameter(torch.zeros(1))], "lr": lr} for lr in (0.001, 0.01)]
    optimizer = torch.optim.AdamW(groups)
    schedule = model_training.cosine_decay_schedule(optimizer, num_epochs=2, steps_per_epoch=3)
    optimizer.step()
    schedule.step()
    rate, other_rate = (group["lr"] for group in optimizer.param_groups)
    assert rate < 0.001 and other_rate == pytest.approx(10 * rate)
