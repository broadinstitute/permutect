"""
Fast checks of scripts/permutect_cohort.wdl's tasks, which need neither Cromwell nor Docker: that CallSamples gives
call_samples permutect.wdl's inputs, that its outputs are the files call_samples keeps, and that CountSamples and
GatherStatus count and gather as call_samples does.
"""

import fnmatch
import os
import re
import shlex
import sys
from collections import defaultdict

import pytest

from permutect.test.wdl.test_wdl_scripts import SCRIPTS_DIR
from permutect.test.wdl.test_wdl_scripts import fill_placeholders
from permutect.test.wdl.test_wdl_scripts import run_bash
from permutect.test.wdl.test_wdl_scripts import task_command
from permutect.test.wdl.test_wdl_scripts import task_output_globs
from permutect.test.wdl.test_wdl_scripts import task_text
from permutect.tools import call_samples

COHORT_WDL = os.path.join(SCRIPTS_DIR, "permutect_cohort.wdl")

# a fake call_samples that writes its arguments to arguments.txt, separated by NULs
RECORD_ARGUMENTS = "#!/bin/bash\nprintf '%s\\0' \"$@\" > arguments.txt\n"


def call_samples_task_arguments(working_dir, **inputs):
    """call_samples' parsed arguments from the CallSamples task, given inputs that override these"""
    defaults = {
        "sample_list": "samples.tsv",
        "first_sample": 8,
        "num_samples": 4,
        "reads_mode": "download",
        "attempts": 2,
        "reference": ["ref.fasta", "ref.fasta.fai"],
        "intervals": [],
        "germline_resource": [],
        "common_variants_vcf": [],
        "blacklist_vcf": [],
        "force_call_vcf": [],
        "force_call_filtered_alleles": False,
        "artifact_model": "artifact.pt",
        "run_orientation_filter": False,
        "hairpin_filter": False,
        "batch_size": 2048,
        "split_mnvs": False,
        "cpu": 2,
        "samples_at_once": 1,
    }
    command = fill_placeholders(task_command(COHORT_WDL, "CallSamples"), defaultdict(lambda: None, defaults | inputs))
    result = run_bash(command, working_dir, {"call_samples": RECORD_ARGUMENTS})
    assert result.returncode == 0, result.stderr.decode()
    arguments = (working_dir / "arguments.txt").read_text().split("\0")[:-1]
    return call_samples.parse_arguments(arguments)


def test_call_samples_task_without_optional_inputs(tmp_path):
    args = call_samples_task_arguments(tmp_path)
    assert (args.sample_list, args.first_sample, args.num_samples, args.reads_mode) == ("samples.tsv", 8, 4, "download")
    assert (args.reference, args.artifact_model, args.batch_size) == ("ref.fasta", "artifact.pt", 2048)
    assert (args.cpus, args.samples_at_once, args.attempts) == (2, 1, 2)
    assert (args.output_dir, args.work_dir, args.status_table) == ("outputs", "work", "status.tsv")
    assert args.intervals == args.evaluation_intervals == []
    for name in (
        "evaluation_masks",
        "germline_resource",
        "common_variants",
        "panel_of_normals",
        "force_call_vcf",
        "dragstr_model",
        "slippage_model",
        "replication_timing",
        "regional_default_allele_frequencies",
        "checkpoint_dir",
        "gcs_project_for_requester_pays",
        "num_workers",
        "filtering_processes",
        "num_spectrum_iterations",
        "spectrum_learning_rate",
        "spectrum_batch_size",
        "propose_variants_extra_args",
        "segment_pileups_extra_args",
        "filter_variants_extra_args",
        "concordance_header",
    ):
        assert getattr(args, name) is None, name
    for name in ("force_call_filtered_alleles", "run_orientation_filter", "hairpin_filter", "split_mnvs"):
        assert getattr(args, name) is False, name


def test_call_samples_task_with_every_input(tmp_path):
    inputs = {
        "reads_mode": "stream",
        "checkpoint_dir": "gs://bucket/checkpoints",
        "attempts": 3,
        "intervals": ["targets.interval_list", "drivers.bed"],
        "evaluation_intervals": ["confident.bed", "confident_drivers.bed"],
        "evaluation_masks": "masks.bed",
        "germline_resource": ["gnomad.vcf.gz", "gnomad.vcf.gz.tbi"],
        "common_variants_vcf": ["common.vcf.gz", "common.vcf.gz.tbi"],
        "blacklist_vcf": ["pon.vcf", "pon.vcf.idx"],
        "force_call_vcf": ["force.vcf.gz", "force.vcf.gz.tbi"],
        "force_call_filtered_alleles": True,
        "dragstr_model": "dragstr.txt",
        "run_orientation_filter": True,
        "slippage_model": "slippage.pt",
        "replication_timing": "timing.bedgraph.gz",
        "regional_default_allele_frequencies": "regional.bed.gz",
        "hairpin_filter": True,
        # quotes that keep words together, and an argument that starts with a dash and has no space
        "propose_variants_extra_args": "--max-reads-per-alignment-start 50 --tag 'two words' --flag=x",
        "segment_pileups_extra_args": "--num_iterations 3",
        "permutect_filtering_extra_args": '--label "a b"',
        "batch_size": 64,
        "num_workers": 1,
        "filtering_processes": 3,
        "num_spectrum_iterations": 5,
        "spectrum_learning_rate": 0.001,
        "spectrum_batch_size": 32,
        "concordance_header": "tumor-only   cohort",
        "split_mnvs": True,
        "gcs_project_for_requester_pays": "billed-project",
        "cpu": 8,
        "samples_at_once": 4,
    }
    args = call_samples_task_arguments(tmp_path, **inputs)
    assert (args.reads_mode, args.checkpoint_dir, args.attempts) == ("stream", "gs://bucket/checkpoints", 3)
    assert args.intervals == ["targets.interval_list", "drivers.bed"]
    assert args.evaluation_intervals == ["confident.bed", "confident_drivers.bed"]
    # each VCF without its index, which the tools find beside it
    assert (args.germline_resource, args.common_variants) == ("gnomad.vcf.gz", "common.vcf.gz")
    assert (args.panel_of_normals, args.force_call_vcf) == ("pon.vcf", "force.vcf.gz")
    assert args.evaluation_masks == "masks.bed"
    assert (args.dragstr_model, args.slippage_model) == ("dragstr.txt", "slippage.pt")
    assert args.replication_timing == "timing.bedgraph.gz"
    assert args.regional_default_allele_frequencies == "regional.bed.gz"
    for name in ("force_call_filtered_alleles", "run_orientation_filter", "hairpin_filter", "split_mnvs"):
        assert getattr(args, name) is True, name
    assert (args.batch_size, args.num_workers, args.filtering_processes) == (64, 1, 3)
    assert (args.num_spectrum_iterations, args.spectrum_learning_rate, args.spectrum_batch_size) == (5, 0.001, 32)
    assert (args.cpus, args.samples_at_once, args.gcs_project_for_requester_pays) == (8, 4, "billed-project")
    # the extra arguments split into the words that the shell splits them into in permutect.wdl's tasks
    assert shlex.split(args.propose_variants_extra_args) == [
        "--max-reads-per-alignment-start",
        "50",
        "--tag",
        "two words",
        "--flag=x",
    ]
    assert shlex.split(args.segment_pileups_extra_args) == ["--num_iterations", "3"]
    assert shlex.split(args.filter_variants_extra_args) == ["--label", "a b"]
    # as PermutectFiltering's echo writes it
    assert args.concordance_header == "tumor-only cohort"


def test_call_samples_task_outputs_are_the_files_that_call_samples_keeps():
    globs = task_output_globs(COHORT_WDL, "CallSamples")
    kept = {
        "output_vcfs": call_samples.OUTPUT_VCF,
        "output_vcf_indices": call_samples.OUTPUT_VCF_INDEX,
        "contamination_tables": call_samples.CONTAMINATION_TABLE,
        "tumor_segments": call_samples.TUMOR_SEGMENTS,
        "proposal_stats": call_samples.PROPOSAL_STATS,
        "concordance_summaries": call_samples.CONCORDANCE_SUMMARY,
        "sample_logs": call_samples.SAMPLE_LOG,
        "failed_sample_logs": call_samples.FAILED_LOG,
    }
    assert set(globs) == set(kept)
    # each sample's file, as call_samples names it in the output directory, matches its glob and no other
    names = [f"outputs/{ordinal:06d}.{name}" for ordinal in (1, 123456) for name in kept.values()]
    for output, pattern in globs.items():
        assert {name for name in names if fnmatch.fnmatch(name, pattern)} == {
            f"outputs/{ordinal:06d}.{kept[output]}" for ordinal in (1, 123456)
        }, output
    task = task_text(COHORT_WDL, "CallSamples")
    assert re.search(r'File status_table = "status\.tsv"', task)
    assert "--output_dir outputs" in task and "--status_table status.tsv" in task


def count_samples(
    working_dir,
    sample_list_text: str,
    max_samples: int = 100,
    reads_mode: str | None = "download",
    num_intervals: int = 1,
):
    (working_dir / "samples.tsv").write_text(sample_list_text)
    inputs = {"sample_list": "samples.tsv", "max_samples": max_samples, "reads_mode": reads_mode}
    inputs["num_intervals"] = num_intervals
    command = fill_placeholders(task_command(COHORT_WDL, "CountSamples"), inputs)
    # the image's python, with Permutect
    fake_python = f'#!/bin/bash\nexec {shlex.quote(sys.executable)} "$@"\n'
    return run_bash(command, working_dir, {"python": fake_python})


def test_count_samples_counts_as_call_samples_reads():
    assert re.search(r'Int num_samples = read_int\("num_samples\.txt"\)', task_text(COHORT_WDL, "CountSamples"))


@pytest.mark.parametrize(
    "text, max_samples, reads_mode, error",
    [
        ("sample_id\treads\nS1\ta.cram\n\nS2\tb.cram\n  \nS3\tc.cram\n", 3, "download", None),
        ("sample_id\treads\nS1\ta.cram\nS2\tb.cram\n", 1, "download", "more than max_samples"),
        ("sample_id\treads\n\n", 100, "download", "no samples"),
        ("sample_id\treads\nSECRET\ta.cram\nSECRET\tb.cram\n", 100, "download", "row 2's sample_id"),
        ("sample_id\treads\nS1\ta.cram\n", 100, "fast", "reads_mode must be"),
        ("sample_id\treads\nS1\ta.cram\nS2\tb.cram\nS3\tc.cram\n", 100, "slices", None),
    ],
)
def test_count_samples(tmp_path, text, max_samples, reads_mode, error):
    result = count_samples(tmp_path, text, max_samples, reads_mode)
    if error is None:
        assert result.returncode == 0, result.stderr.decode()
        assert (tmp_path / "num_samples.txt").read_text().strip() == "3"
    else:
        assert result.returncode != 0
        assert error in result.stderr.decode() and "SECRET" not in result.stderr.decode()


def test_slices_mode_needs_intervals(tmp_path):
    result = count_samples(tmp_path, "sample_id\treads\nS1\ta.cram\n", reads_mode="slices", num_intervals=0)
    assert result.returncode != 0 and "needs intervals" in result.stderr.decode()


@pytest.mark.parametrize(
    "rows, reads_mode, num_intervals, expected",
    [
        ("S1\ta.cram\nS2\tb.cram\n", None, 1, "slices"),
        ("S1\ta.cram\nS2\tb.bam\n", None, 1, "download"),
        ("S1\ta.cram\n", None, 0, "download"),
        ("S1\ta.cram\n", "stream", 1, "stream"),
        ("S1\ta.cram\n", "download", 1, "download"),
    ],
)
def test_count_samples_chooses_the_reads_mode(tmp_path, rows, reads_mode, num_intervals, expected):
    # by default slices, if there are intervals and every sample's reads are a CRAM, and otherwise download
    result = count_samples(tmp_path, "sample_id\treads\n" + rows, reads_mode=reads_mode, num_intervals=num_intervals)
    assert result.returncode == 0, result.stderr.decode()
    assert (tmp_path / "reads_mode.txt").read_text() == expected + "\n"
    assert 'String chosen_reads_mode = read_string("reads_mode.txt")' in task_text(COHORT_WDL, "CountSamples")
    with open(COHORT_WDL) as file:
        assert "reads_mode = CountSamples.chosen_reads_mode," in file.read()


def test_call_samples_task_in_slices_mode(tmp_path):
    args = call_samples_task_arguments(tmp_path, reads_mode="slices", intervals=["territory.bed"])
    assert (args.reads_mode, args.intervals, args.slice_merge_gap_mb) == ("slices", ["territory.bed"], 1.0)
    # the disk holds samples_at_once + 1 samples' slices, by default 0.6 of the largest sample's reads
    with open(COHORT_WDL) as file:
        wdl = file.read()
    assert 'else if reads_mode == "slices" then (samples_at_once + 1) * ceil(reads_gb * slice_fraction) else 0' in wdl
    assert "Float slice_fraction = 0.6" in wdl


def test_the_chunks_cover_the_sample_list_once(tmp_path):
    # the workflow's chunks, from these expressions, of lists of 1 to 9 samples
    with open(COHORT_WDL) as file:
        wdl = file.read()
    # by default 24 samples to a VM with checkpoints and 8 without
    assert "Int vm_samples = select_first([samples_per_vm, if defined(checkpoint_dir_hack) then 24 else 8])" in wdl
    assert "Int num_vms = (CountSamples.num_samples + vm_samples - 1) / vm_samples" in wdl
    assert "first_sample = vm * vm_samples," in wdl and "num_samples = vm_samples," in wdl
    for num_samples in range(1, 10):
        rows = "".join(f"S{n}\tr{n}.cram\n" for n in range(num_samples))
        (tmp_path / "samples.tsv").write_text("sample_id\treads\n" + rows)
        for samples_per_vm in range(1, 5):
            num_vms = (num_samples + samples_per_vm - 1) // samples_per_vm
            chunks = [
                call_samples.read_sample_list(str(tmp_path / "samples.tsv"), vm * samples_per_vm, samples_per_vm)
                for vm in range(num_vms)
            ]
            assert [sample.ordinal for chunk in chunks for sample in chunk] == list(range(1, num_samples + 1))
            assert all(chunks)


def test_gather_status(tmp_path):
    header = "\t".join(call_samples.STATUS_COLUMNS) + "\n"
    tables = []
    for chunk, rows in enumerate([["1\tA\tdone\n", "2\tB\tfailed\n"], ["3\tC\tdone_earlier\n"]]):
        (tmp_path / f"status-{chunk}.tsv").write_text(header + "".join(rows))
        tables.append(f"status-{chunk}.tsv")
    command = fill_placeholders(task_command(COHORT_WDL, "GatherStatus"), {"status_tables": tables})
    result = run_bash(command, tmp_path)
    assert result.returncode == 0, result.stderr.decode()
    assert (tmp_path / "status.tsv").read_text() == header + "1\tA\tdone\n2\tB\tfailed\n3\tC\tdone_earlier\n"
