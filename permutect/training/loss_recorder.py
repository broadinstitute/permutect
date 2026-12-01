import torch

from permutect.architecture.artifact_model import BatchLosses
from permutect.architecture.artifact_model import BatchOutput
from permutect.data.batch import Batch
from permutect.data.batch import BatchProperty
from permutect.metrics.loss_metrics import LossMetrics
from permutect.misc_utils import all_reduce_sum_


class LossRecorder:
    def __init__(self, device, num_sources: int):
        self.primary_metrics = LossMetrics(num_sources=num_sources, device=device)
        self.count_metrics = LossMetrics(num_sources=num_sources, device=device)
        self.num_sources = num_sources
        # sums over batches of the feature clustering's density terms, by name, and the number of batches
        self.density_totals = {}
        self.num_density_batches = torch.zeros((), device=device)

    def record(self, output: BatchOutput, losses: BatchLosses, batch: Batch):
        is_labeled_b = batch.get_is_labeled_mask()
        labeled_weights = is_labeled_b * output.weights
        unlabeled_weights = (1 - is_labeled_b) * output.weights

        self.primary_metrics.record(batch, losses.supervised_losses_b, labeled_weights)
        self.primary_metrics.record(batch, losses.unsupervised_losses_b, unlabeled_weights)
        self.count_metrics.record(batch, losses.alt_count_losses_b, output.weights)
        if losses.density_record:
            for name, value in losses.density_record.items():
                self.density_totals[name] = self.density_totals.get(name, 0) + value.detach()
            self.num_density_batches += 1

    def all_reduce(self):
        """
        In distributed training, sum the totals and counts over processes so that every process has the losses of all
        the data, and so makes the same learning rate and checkpoint decisions
        """
        for metrics in (self.primary_metrics, self.count_metrics):
            all_reduce_sum_(metrics.totals_slvra)
            all_reduce_sum_(metrics.counts_slvra)
        # every process has the same density terms, in the same order
        for name in sorted(self.density_totals):
            all_reduce_sum_(self.density_totals[name])
        all_reduce_sum_(self.num_density_batches)

    def mean_loss(self) -> float:
        """
        Mean over labels of each label's average semi-supervised loss.  Labels without data, such as artifact and
        variant when all data are unlabeled, are skipped instead of contributing 0/0 = NaN.  NaN only if there are no data.
        """
        totals_l = self.primary_metrics.totals_slvra.get_marginal(BatchProperty.LABEL)
        counts_l = self.primary_metrics.counts_slvra.get_marginal(BatchProperty.LABEL)
        has_data_l = counts_l > 0
        return torch.mean(totals_l[has_data_l] / counts_l[has_data_l]).item()

    def output_results(self, epoch_type, epoch, summary_writer, generate_plots):
        self.primary_metrics.put_on_cpu()
        self.count_metrics.put_on_cpu()
        self.primary_metrics.write_marginals(epoch_type, epoch, summary_writer, prefix="semisupervised-loss")
        self.count_metrics.write_marginals(epoch_type, epoch, summary_writer, prefix="alt-count-loss")
        self.primary_metrics.print_marginals(f"Semisupervised loss, {epoch_type.name} epoch {epoch}.")
        if self.density_totals:
            means = {name: (total / self.num_density_batches).item() for name, total in self.density_totals.items()}
            for name, mean in means.items():
                summary_writer.add_scalar(f"feature-clustering-density/{epoch_type.name}/{name}", mean, epoch)
            print(
                "Feature clustering density terms, mean per batch: "
                + ", ".join(f"{k} {v:.4f}" for k, v in means.items())
            )

        if generate_plots:
            self.primary_metrics.make_plots(summary_writer, "semisupervised loss", epoch_type, epoch)
            self.primary_metrics.make_plots(summary_writer, "total weight", epoch_type, epoch, plot_type="counts")
            self.count_metrics.make_plots(summary_writer, "alt count prediction loss", epoch_type, epoch)
