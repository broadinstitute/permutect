"""
Tests of call_samples, which calls many samples tumor-only as permutect.wdl calls one with one scatter.  Fake tools,
first on the PATH, record their arguments, with each file argument as its contents' MD5, and write outputs.
"""

import hashlib
import io
import json
import os
import re
import stat
import subprocess
import sys
import urllib.error
from collections import defaultdict
from functools import partial

import pytest

from permutect.test.utils.test_cram_slices import write_cram
from permutect.test.wdl.test_wdl_scripts import PERMUTECT_WDL
from permutect.test.wdl.test_wdl_scripts import fill_placeholders
from permutect.test.wdl.test_wdl_scripts import run_bash
from permutect.test.wdl.test_wdl_scripts import task_command
from permutect.tools import call_samples
from permutect.utils import cram_slices

# The fake tools: each records its call in $FAKE_CALLS as JSON, writes its outputs, whose contents depend on the tool and
# the output's argument, and exits with 1 if $FAKE_FAIL names the tool, optionally with the sample's directory as in
# filter_variants:000002, or only on its first call in a directory if $FAKE_FAIL_ONCE does.  propose_variants sleeps
# $FAKE_SLEEP seconds and writes $FAKE_CALLABLE callable sites in its stats, which merge_proposals copies, as it
# copies the tables of pileups, from the first scatter.  propose_variants' outputs depend on the scatter, so that
# merging the scatters in another order gives other files.
FAKE_TOOL = """#!{python}
import hashlib, json, os, shutil, sys, time

tool, args, start = os.path.basename(sys.argv[0]), sys.argv[1:], time.time()


def normalized(argument):
    # a file argument by its contents, which are the same wherever the file is and whatever its name
    if os.path.isfile(argument):
        with open(argument, "rb") as file:
            return "file:" + hashlib.md5(file.read()).hexdigest()
    return argument


def write(path, text):
    with open(path, "w") as file:
        file.write(text)


def value(flag):
    return args[args.index(flag) + 1] if flag in args else None


directory = os.path.basename(os.getcwd())
for variable in ("FAKE_FAIL", "FAKE_FAIL_ONCE"):
    for failing in filter(None, os.environ.get(variable, "").split(",")):
        name, _, where = failing.partition(":")
        if name == tool and where in ("", directory):
            marker = os.path.join(os.environ["FAKE_STATE"], tool + "." + directory)
            if variable == "FAKE_FAIL" or not os.path.exists(marker):
                write(marker, "")
                sys.exit(1)

outputs = {{
    "propose_variants": ["-O", "--permutect-test-dataset", "--f1r2-tar-gz"],
    "bcftools": ["-o"],
    "merge_proposals": ["--output_vcf"],
    "segment_pileups": [
        "--output", "--plot", "--normal_output", "--normal_plot", "--contamination_table", "--germline_model"
    ],
    "learn_read_orientation_model": ["--output"],
    "pre_permutect_filtering": ["--output"],
    "filter_variants": ["--output"],
    "concordance": ["-summary", "-filter-analysis"],
}}[tool]
for flag in outputs:
    if value(flag) is not None:
        write(value(flag), " ".join(filter(None, (tool, flag, value("--scatter-index")))) + "\\n")
if tool == "propose_variants":
    time.sleep(float(os.environ.get("FAKE_SLEEP", "0")))
    callable_sites = os.environ.get("FAKE_CALLABLE", "3000000001")
    write(value("-O") + ".stats", "statistic\\tvalue\\ncallable\\t" + callable_sites + "\\nseq_error_bases\\t0.25\\n")
    write(value("-O") + ".tbi", "index of " + normalized(value("-O")) + "\\n")
    write("contigs.table", "contigs\\n")
    write("read-groups.table", "read groups\\n")
    for sample in ("tumor", "normal"):
        if value(f"--{{sample}}-pileup-summaries") is not None:
            header = f"#<METADATA>SAMPLE={{sample}}\\ncontig\\tposition\\tref_count\\talt_count\\t"
            header += "other_alt_count\\tallele_frequency\\n"
            write(value(f"--{{sample}}-pileup-summaries"), header + "chr20\\t100\\t10\\t0\\t0\\t0.1\\n")
elif tool == "bcftools" and args[0] == "index":
    write(args[-1] + ".tbi", "index of " + normalized(args[-1]) + "\\n")
elif tool == "bcftools" and "-o" not in args:
    sys.stdout.write("bcftools stdout\\n")
elif tool == "filter_variants":
    os.makedirs(value("--tensorboard_dir"), exist_ok=True)
    if value("--output").endswith(".gz"):
        write(value("--output") + ".tbi", "index of " + normalized(value("--output")) + "\\n")
elif tool == "merge_proposals":
    write(value("--output_vcf") + ".tbi", "index of " + normalized(value("--output_vcf")) + "\\n")
    for source, destination in (
        ("--stats", "--output_stats"),
        ("--tumor_pileups", "--output_tumor_pileups"),
        ("--normal_pileups", "--output_normal_pileups"),
    ):
        if not value(source).startswith("--"):
            shutil.copyfile(value(source), value(destination))

environment = {{name: os.environ.get(name) for name in os.environ["FAKE_ENVIRONMENT"].split(",")}}
call = {{"tool": tool, "args": [normalized(argument) for argument in args], "directory": directory}}
call |= {{"start": start, "end": time.time(), "environment": environment}}
with open(os.environ["FAKE_CALLS"], "a") as calls:
    calls.write(json.dumps(call) + "\\n")
"""

FAKE_TOOLS = (
    "propose_variants",
    "bcftools",
    "merge_proposals",
    "segment_pileups",
    "learn_read_orientation_model",
    "pre_permutect_filtering",
    "filter_variants",
    "concordance",
)
RECORDED_ENVIRONMENT = (
    "HTS_AUTH_LOCATION",
    "GCS_OAUTH_TOKEN",
    "GCS_REQUESTER_PAYS_PROJECT",
    "OMP_NUM_THREADS",
)


def install_fake_tools(tmp_path, monkeypatch):
    """the fake tools first on the PATH; returns a function that reads their calls so far"""
    bin_dir, state_dir = tmp_path / "fake-bin", tmp_path / "fake-state"
    bin_dir.mkdir()
    state_dir.mkdir()
    for tool in FAKE_TOOLS:
        (bin_dir / tool).write_text(FAKE_TOOL.format(python=sys.executable))
        (bin_dir / tool).chmod(0o755)
    calls_file = tmp_path / "fake-calls.jsonl"
    monkeypatch.setenv("PATH", str(bin_dir) + os.pathsep + os.environ["PATH"])
    monkeypatch.setenv("FAKE_CALLS", str(calls_file))
    monkeypatch.setenv("FAKE_STATE", str(state_dir))
    monkeypatch.setenv("FAKE_ENVIRONMENT", ",".join(RECORDED_ENVIRONMENT))
    for variable in ("FAKE_FAIL", "FAKE_FAIL_ONCE", "FAKE_SLEEP", "FAKE_CALLABLE", *RECORDED_ENVIRONMENT):
        monkeypatch.delenv(variable, raising=False)

    def calls() -> list[dict]:
        return [json.loads(line) for line in calls_file.read_text().splitlines()] if calls_file.exists() else []

    return calls


@pytest.fixture
def fake_tools(tmp_path, monkeypatch):
    return install_fake_tools(tmp_path, monkeypatch)


def make_files(directory, *names) -> list[str]:
    """files with distinct contents, as absolute paths"""
    paths = []
    for name in names:
        path = directory / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(name + "\n")
        paths.append(str(path))
    return paths


def write_sample_list(path, rows: list[dict], columns=("sample_id", "reads", "reads_index", "truth_vcf")) -> str:
    lines = ["\t".join(columns)] + ["\t".join(row.get(column) or "" for column in columns) for row in rows]
    path.write_text("\n".join(lines) + "\n")
    return str(path)


def run_call_samples(*arguments) -> list[call_samples.Status]:
    return call_samples.main_without_parsing(call_samples.parse_arguments([str(a) for a in arguments]))


# ---- the sample list ----


def test_read_sample_list(tmp_path):
    text = "reads\tsample_id\ttruth_vcf\n\na.cram\tS-1\t\n  \nb.bam\tS_2.x\ttruth.vcf.gz\nc.cram\tS3\t\n"
    (tmp_path / "samples.tsv").write_text(text)
    samples = call_samples.read_sample_list(str(tmp_path / "samples.tsv"))
    assert [(s.ordinal, s.sample_id, s.reads, s.reads_index, s.truth_vcf) for s in samples] == [
        (1, "S-1", "a.cram", None, None),
        (2, "S_2.x", "b.bam", None, "truth.vcf.gz"),
        (3, "S3", "c.cram", None, None),
    ]
    # chunks, by the samples' positions, which keep their ordinals in the whole list
    chunk = call_samples.read_sample_list(str(tmp_path / "samples.tsv"), first_sample=1, num_samples=5)
    assert [(s.ordinal, s.sample_id) for s in chunk] == [(2, "S_2.x"), (3, "S3")]
    assert call_samples.read_sample_list(str(tmp_path / "samples.tsv"), first_sample=4, num_samples=2) == []


@pytest.mark.parametrize(
    "text, error",
    [
        ("", "empty"),
        ("sample_id\treads_index\nSECRET1\tx.crai\n", "lacks the columns ['reads']"),
        ("sample_id\treads\nSECRET1\tx.cram\nSECRET1\ty.cram\n", "row 2's sample_id is that of an earlier row"),
        ("sample_id\treads\nSECRET/1\tx.cram\n", "row 1's sample_id must be"),
        ("sample_id\treads\nSECRET1\t \n", "row 1 has no reads"),
        ("sample_id\treads\nSECRET1\tx.cram\textra\n", "row 1 of the sample list doesn't have one value per column"),
        ("sample_id\treads\tsex\nSECRET1\tx.cram\n", "row 1 of the sample list doesn't have one value per column"),
    ],
)
def test_read_sample_list_rejects_a_bad_list_without_naming_its_samples(tmp_path, text, error):
    (tmp_path / "samples.tsv").write_text(text)
    with pytest.raises(ValueError, match=error.replace("[", r"\[").replace("]", r"\]")) as raised:
        call_samples.read_sample_list(str(tmp_path / "samples.tsv"))
    assert "SECRET" not in str(raised.value) and "x.cram" not in str(raised.value)


# ---- calling as permutect.wdl calls ----

# the options of the equivalence test: everything, or nothing optional
ALL_OPTIONS, NO_OPTIONS = "all options", "no options"


def run_permutect_wdl_tasks(directory, inputs: dict, cpus: int) -> dict:
    """
    Run the commands of permutect.wdl's tasks for a tumor-only run with one scatter, each in its own directory, as Cromwell
    would, with the fake tools.  Returns the outputs that call_samples keeps, by its names.
    """
    task_dirs = {}

    def run_task(task: str, task_inputs: dict) -> str:
        task_dirs[task] = directory / task
        task_dirs[task].mkdir()
        command = fill_placeholders(task_command(PERMUTECT_WDL, task), defaultdict(lambda: None, task_inputs))
        # no GCP metadata server, as curl finds it
        result = run_bash(command, task_dirs[task], {"curl": "#!/bin/bash\nexit 6\n"})
        assert result.returncode == 0, f"{task}: {result.stderr.decode()}"
        return str(task_dirs[task])

    def with_index(vcf):
        return [vcf, vcf + ".tbi"] if vcf else []

    proposals = run_task(
        "ProposeVariants",
        {
            "tumor_reads": [inputs["reads"], inputs["reads_index"]],
            "normal_reads": [],
            "germline_resource": with_index(inputs["germline_resource"]),
            "blacklist_vcf": with_index(inputs["panel_of_normals"]),
            "common_variants_vcf": with_index(inputs["common_variants"]),
            "truth_vcf": with_index(inputs["truth_vcf"]),
            "truth_supplement_vcf": [],
            "force_call_vcf": with_index(inputs["force_call_vcf"]),
            "force_call_filtered_alleles": inputs["force_call_filtered_alleles"],
            "reference": [inputs["reference"], inputs["reference"] + ".fai"],
            "make_training_dataset": False,
            "run_ob_filter": inputs["run_orientation_filter"],
            "dragstr_model": inputs["dragstr_model"],
            "propose_variants_extra_args": inputs["propose_variants_extra_args"],
            "pileups_min_population_af": 0.01,
            "pileups_max_population_af": 0.99,
            "intervals": inputs["intervals"],
            "scatter_count": 1,
            "scatter_index": 0,
        },
    )
    pileups = [proposals + "/tumor-pileups.table"] if inputs["common_variants"] else []
    merged = run_task(
        "MergeProposals",
        {
            "input_vcfs": [proposals + "/output.vcf.gz"],
            "stats": [proposals + "/output.vcf.gz.stats"],
            "tumor_pileups": pileups,
            "normal_pileups": [],
        },
    )
    datasets = run_task("Concatenate", {"input_files": [proposals + "/dataset.txt.gz"]})
    split = run_task("SplitMultiallelics", {"input_vcf": merged + "/merged.vcf.gz"})
    germline_model = None
    if pileups:
        segments = run_task(
            "SegmentPileups",
            {
                "tumor_pileups": merged + "/tumor-pileups.tsv",
                "segment_pileups_extra_args": inputs["segment_pileups_extra_args"],
            },
        )
        germline_model = segments + "/germline-model.pt"
    orientation_model = None
    if inputs["run_orientation_filter"]:
        orientation = run_task(
            "LearnReadOrientationModel",
            {"f1r2_counts": [proposals + "/f1r2.tar.gz"], "germline_model": germline_model},
        )
        orientation_model = orientation + "/read-orientation-model.pt"
    filtered = run_task(
        "PermutectFiltering",
        {
            "proposed_vcf": split + "/output.vcf",
            "reference": [inputs["reference"], inputs["reference"] + ".fai"],
            "hairpin_filter": inputs["hairpin_filter"],
            "artifact_model": inputs["artifact_model"],
            "test_dataset": datasets + "/concatenated.txt.gz",
            "contigs_table": proposals + "/contigs.table",
            "germline_model": germline_model,
            "read_orientation_model": orientation_model,
            "slippage_model": inputs["slippage_model"],
            "replication_timing": inputs["replication_timing"],
            "regional_default_allele_frequencies": inputs["regional_default_allele_frequencies"],
            "proposal_stats": merged + "/merged.stats",
            "num_spectrum_iterations": inputs["num_spectrum_iterations"],
            "spectrum_learning_rate": inputs["spectrum_learning_rate"],
            "spectrum_batch_size": inputs["spectrum_batch_size"],
            "batch_size": 64,
            # PermutectFiltering's CPUs and its default DataLoader workers
            "num_cpus": cpus,
            "num_dataloader_workers": 2 if cpus >= 4 else 0,
            "permutect_filtering_extra_args": inputs["filter_variants_extra_args"],
            "truth_vcf": with_index(inputs["truth_vcf"]),
            "evaluation_intervals": inputs["evaluation_intervals"] or inputs["intervals"],
            "evaluation_masks": inputs["evaluation_masks"],
            # as Cromwell writes a Boolean in a command
            "split_mnvs": str(inputs["split_mnvs"]).lower(),
            "concordance_header": inputs["concordance_header"],
        },
    )
    outputs = {
        call_samples.OUTPUT_VCF: filtered + "/permutect-filtered.vcf.gz",
        call_samples.OUTPUT_VCF_INDEX: filtered + "/permutect-filtered.vcf.gz.tbi",
        call_samples.PROPOSAL_STATS: merged + "/merged.stats",
    }
    if pileups:
        outputs[call_samples.CONTAMINATION_TABLE] = str(task_dirs["SegmentPileups"] / "contamination.table")
        outputs[call_samples.TUMOR_SEGMENTS] = str(task_dirs["SegmentPileups"] / "tumor.segments.table")
    if inputs["truth_vcf"]:
        outputs[call_samples.CONCORDANCE_SUMMARY] = filtered + "/summary.txt"
    return outputs


def equivalence_inputs(directory, options: str) -> dict:
    """a sample's files and the inputs, the same for permutect.wdl's tasks and call_samples"""
    reads, reads_index, reference, artifact_model, interval_file = make_files(
        directory, "tumor.bam", "tumor.bai", "ref.fasta", "artifact.pt", "targets.interval_list"
    )
    make_files(directory, "ref.fasta.fai")
    inputs = defaultdict(lambda: None, reads=reads, reads_index=reads_index, reference=reference)
    inputs |= {"artifact_model": artifact_model, "intervals": [interval_file]}
    for flag in ("force_call_filtered_alleles", "run_orientation_filter", "hairpin_filter", "split_mnvs"):
        inputs[flag] = options == ALL_OPTIONS
    if options == ALL_OPTIONS:
        vcfs = ("germline_resource", "common_variants", "panel_of_normals", "force_call_vcf", "truth_vcf")
        for name in vcfs:
            inputs[name] = make_files(directory, name + ".vcf.gz", name + ".vcf.gz.tbi")[0]
        inputs["intervals"] += make_files(directory, "drivers.bed")
        for name, extension in (("evaluation_masks", ".bed"), ("dragstr_model", ".txt"), ("slippage_model", ".pt")):
            inputs[name] = make_files(directory, name + extension)[0]
        inputs["evaluation_intervals"] = make_files(directory, "confident.bed", "confident_drivers.bed")
        inputs["replication_timing"] = make_files(directory, "replication_timing.bedgraph.gz")[0]
        inputs["regional_default_allele_frequencies"] = make_files(directory, "regional.bed.gz")[0]
        # words that the shell splits, and quotes that keep words together
        inputs["propose_variants_extra_args"] = "--max-reads-per-alignment-start 50 --tag 'two words'"
        inputs["segment_pileups_extra_args"] = "--num_iterations 3"
        inputs["filter_variants_extra_args"] = "--seed 7"
        inputs |= {"num_spectrum_iterations": 5, "spectrum_learning_rate": 0.001, "spectrum_batch_size": 32}
        inputs["concordance_header"] = "tumor-only   cohort"
    return inputs


def call_samples_arguments(inputs: dict, sample_list: str, cpus: int) -> list[str]:
    """call_samples' arguments for permutect.wdl's inputs"""
    arguments = ["--sample_list", sample_list, "--reference", inputs["reference"], "--batch_size", "64"]
    arguments += ["--artifact_model", inputs["artifact_model"], "--cpus", str(cpus)]
    for interval_file in inputs["intervals"]:
        arguments += ["--intervals", interval_file]
    for interval_file in inputs["evaluation_intervals"] or []:
        arguments += ["--evaluation_intervals", interval_file]
    for name in ("force_call_filtered_alleles", "run_orientation_filter", "hairpin_filter", "split_mnvs"):
        arguments += ["--" + name] if inputs[name] else []
    for name in (
        "germline_resource",
        "common_variants",
        "panel_of_normals",
        "force_call_vcf",
        "evaluation_masks",
        "dragstr_model",
        "slippage_model",
        "replication_timing",
        "regional_default_allele_frequencies",
        "num_spectrum_iterations",
        "spectrum_learning_rate",
        "spectrum_batch_size",
        "concordance_header",
    ):
        arguments += ["--" + name, str(inputs[name])] if inputs[name] is not None else []
    for name in ("propose_variants_extra_args", "segment_pileups_extra_args", "filter_variants_extra_args"):
        arguments += [f"--{name}={inputs[name]}"] if inputs[name] is not None else []
    return arguments


@pytest.mark.parametrize("options", [ALL_OPTIONS, NO_OPTIONS])
def test_calls_a_sample_as_permutect_wdl_does(tmp_path, monkeypatch, fake_tools, options):
    # the same tools, with the same arguments, the same inputs and in the same order, and the same outputs
    inputs = equivalence_inputs(tmp_path / "inputs", options)
    # propose_variants' threads in permutect.wdl, every CPU of the machine, which the cohort's one sample at once gets
    cpus = int(subprocess.run(["getconf", "_NPROCESSORS_ONLN"], capture_output=True, text=True).stdout)
    (tmp_path / "wdl").mkdir()
    wdl_outputs = run_permutect_wdl_tasks(tmp_path / "wdl", inputs, cpus)
    wdl_calls = fake_tools()

    sample = {"sample_id": "S1", "reads": inputs["reads"], "reads_index": inputs["reads_index"]}
    sample["truth_vcf"] = inputs["truth_vcf"]
    sample_list = write_sample_list(tmp_path / "samples.tsv", [sample])
    monkeypatch.chdir(tmp_path)
    [status] = run_call_samples(*call_samples_arguments(inputs, sample_list, cpus))
    assert status.status == call_samples.DONE
    cohort_calls = fake_tools()[len(wdl_calls) :]

    def tools_and_arguments(calls):
        return [[call["tool"]] + call["args"] for call in calls]

    assert tools_and_arguments(cohort_calls) == tools_and_arguments(wdl_calls)
    tools = [call["tool"] for call in cohort_calls]
    if options == ALL_OPTIONS:
        assert set(tools) == set(FAKE_TOOLS)
    else:
        assert tools == [
            "propose_variants",
            "merge_proposals",
            "bcftools",
            "pre_permutect_filtering",
            "filter_variants",
        ]

    kept = {name.removeprefix("000001."): name for name in os.listdir(tmp_path / "outputs")}
    assert set(kept) == set(wdl_outputs) | {call_samples.SAMPLE_LOG}
    for name, wdl_output in wdl_outputs.items():
        with open(wdl_output, "rb") as wdl_file, open(tmp_path / "outputs" / kept[name], "rb") as cohort_file:
            assert cohort_file.read() == wdl_file.read(), name
    # the sample's working files are gone
    assert os.listdir(tmp_path / "work") == []


# ---- many samples ----


def make_samples(directory, sample_ids=("SECRET-A", "SECRET-B")) -> tuple[str, list[dict]]:
    """a sample list of local reads and their indices"""
    rows = []
    for sample_id in sample_ids:
        reads, index = make_files(directory, f"reads/{sample_id}.bam", f"reads/{sample_id}.bam.bai")
        rows.append({"sample_id": sample_id, "reads": reads, "reads_index": index})
    return write_sample_list(directory / "samples.tsv", rows), rows


def minimal_arguments(directory, sample_list: str) -> list[str]:
    reference, artifact_model = make_files(directory, "ref.fasta", "artifact.pt")
    return ["--sample_list", sample_list, "--reference", reference, "--artifact_model", artifact_model, "--cpus", "2"]


def status_rows(path) -> list[dict]:
    lines = path.read_text().splitlines()
    return [dict(zip(lines[0].split("\t"), line.split("\t"))) for line in lines[1:]]


def test_outputs_are_named_by_ordinal_and_the_log_names_no_sample(tmp_path, monkeypatch, fake_tools, capsys):
    sample_list, rows = make_samples(tmp_path)
    monkeypatch.chdir(tmp_path)
    statuses = run_call_samples(*minimal_arguments(tmp_path, sample_list))
    assert [(status.sample.ordinal, status.status, status.attempts) for status in statuses] == [
        (1, "done", 1),
        (2, "done", 1),
    ]

    expected = {
        f"{ordinal:06d}.{name}"
        for ordinal in (1, 2)
        for name in (call_samples.OUTPUT_VCF, call_samples.OUTPUT_VCF_INDEX)
    }
    expected |= {
        f"{ordinal:06d}.{name}" for ordinal in (1, 2) for name in (call_samples.PROPOSAL_STATS, call_samples.SAMPLE_LOG)
    }
    assert set(os.listdir(tmp_path / "outputs")) == expected
    table = status_rows(tmp_path / "status.tsv")
    assert [(row["ordinal"], row["sample_id"], row["status"]) for row in table] == [
        ("1", "SECRET-A", "done"),
        ("2", "SECRET-B", "done"),
    ]
    assert list(table[0]) == list(call_samples.STATUS_COLUMNS)
    # each sample's own log has its tools' commands, with its files
    assert rows[0]["reads"] in (tmp_path / "outputs" / "000001.sample.log").read_text()

    log = capsys.readouterr().err
    assert "sample 1: done" in log and "sample 2: done" in log
    assert "SECRET" not in log and str(tmp_path) not in log


def test_a_failing_sample_is_tried_again_and_then_recorded(tmp_path, monkeypatch, fake_tools, capsys):
    sample_list, _ = make_samples(tmp_path, ("SECRET-A", "SECRET-B", "SECRET-C"))
    monkeypatch.chdir(tmp_path)
    # sample 1 fails once, sample 2 always
    monkeypatch.setenv("FAKE_FAIL_ONCE", "filter_variants:000001")
    monkeypatch.setenv("FAKE_FAIL", "filter_variants:000002")
    statuses = run_call_samples(*minimal_arguments(tmp_path, sample_list))
    assert [(s.status, s.attempts, s.failed_step) for s in statuses] == [
        ("done", 2, ""),
        ("failed", 2, "filter_variants"),
        ("done", 1, ""),
    ]
    # the failed sample's log, with each attempt's error, and none of its outputs
    outputs = set(os.listdir(tmp_path / "outputs"))
    assert "000002.failed-sample.log" in outputs and not any(name.startswith("000002.permutect") for name in outputs)
    assert (tmp_path / "outputs" / "000002.failed-sample.log").read_text().count("filter_variants exited with 1") == 2
    # the second attempt starts afresh: propose_variants runs again
    sample_1_tools = [call["tool"] for call in fake_tools() if call["directory"] == "000001"]
    assert sample_1_tools.count("propose_variants") == 2
    log = capsys.readouterr().err
    assert "sample 2: attempt 2 failed in filter_variants" in log and "SECRET" not in log


def test_a_sample_without_callable_sites_fails_without_another_attempt(tmp_path, monkeypatch, fake_tools):
    # propose_variants used none of the reads: the sample fails before its filtering, and isn't tried again
    sample_list, _ = make_samples(tmp_path, ("SECRET-A",))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FAKE_CALLABLE", "0")
    statuses = run_call_samples(*minimal_arguments(tmp_path, sample_list))
    assert [(s.status, s.attempts, s.failed_step) for s in statuses] == [("failed", 1, "propose_variants")]
    tools = [call["tool"] for call in fake_tools()]
    assert tools.count("propose_variants") == 1 and "filter_variants" not in tools
    assert "no callable sites" in (tmp_path / "outputs" / "000001.failed-sample.log").read_text()


@pytest.mark.parametrize("all_fail", [True, False])
def test_the_task_fails_only_if_every_sample_fails(tmp_path, monkeypatch, fake_tools, all_fail):
    sample_list, _ = make_samples(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FAKE_FAIL", "propose_variants" if all_fail else "propose_variants:000001")
    arguments = minimal_arguments(tmp_path, sample_list) + ["--attempts", "1"]
    result = subprocess.run([sys.executable, "-m", "permutect.tools.call_samples"] + arguments, capture_output=True)
    assert result.returncode == (1 if all_fail else 0), result.stderr.decode()


def test_checkpoints_let_a_rerun_skip_finished_samples(tmp_path, monkeypatch, fake_tools):
    sample_list, _ = make_samples(tmp_path)
    monkeypatch.chdir(tmp_path)
    checkpoints = tmp_path / "checkpoints"
    arguments = minimal_arguments(tmp_path, sample_list) + ["--checkpoint_dir", str(checkpoints), "--attempts", "1"]
    monkeypatch.setenv("FAKE_FAIL", "filter_variants:000002")
    first = run_call_samples(*arguments)
    assert [status.status for status in first] == ["done", "failed"]
    # the finished sample's outputs and then its marker, and the failed sample's log without a marker
    finished = {call_samples.OUTPUT_VCF, call_samples.OUTPUT_VCF_INDEX, call_samples.PROPOSAL_STATS}
    assert set(os.listdir(checkpoints / "SECRET-A")) == finished | {call_samples.SAMPLE_LOG, call_samples.DONE_MARKER}
    assert set(os.listdir(checkpoints / "SECRET-B")) == {call_samples.FAILED_LOG}
    marker = json.loads((checkpoints / "SECRET-A" / call_samples.DONE_MARKER).read_text())
    assert (marker["sample_id"], marker["status"]) == ("SECRET-A", "done")
    # with checkpoints, only failed samples' logs stay in the output directory
    assert os.listdir(tmp_path / "outputs") == ["000002.failed-sample.log"]

    monkeypatch.delenv("FAKE_FAIL")
    num_calls = len(fake_tools())
    second = run_call_samples(*arguments)
    assert [status.status for status in second] == ["done_earlier", "done"]
    assert {call["directory"] for call in fake_tools()[num_calls:]} == {"000002"}
    assert call_samples.DONE_MARKER in os.listdir(checkpoints / "SECRET-B")
    assert [row["status"] for row in status_rows(tmp_path / "status.tsv")] == ["done_earlier", "done"]


@pytest.mark.parametrize("index_given", [True, False])
def test_download_mode_calls_a_local_copy_of_the_reads(tmp_path, monkeypatch, fake_tools, index_given):
    # the index beside the reads, under one of the names that propose_variants finds, if it isn't given
    reads, index = make_files(tmp_path, "reads/S1.cram", "reads/S1.crai")
    row = {"sample_id": "S1", "reads": reads, "reads_index": index if index_given else None}
    sample_list = write_sample_list(tmp_path / "samples.tsv", [row])
    monkeypatch.chdir(tmp_path)
    [status] = run_call_samples(*minimal_arguments(tmp_path, sample_list), "--reads_mode", "download")
    assert status.status == "done"

    [propose_variants] = [call for call in fake_tools() if call["tool"] == "propose_variants"]
    arguments = propose_variants["args"]
    # the copies, by their contents, which the fake records for files that exist
    assert arguments[arguments.index("-I") + 1] == "file:" + hashlib.md5(b"reads/S1.cram\n").hexdigest()
    assert arguments[arguments.index("--read-index") + 1] == "file:" + hashlib.md5(b"reads/S1.crai\n").hexdigest()
    # and then deleted
    assert os.listdir(tmp_path / "work") == []


def test_download_mode_fails_a_sample_without_an_index(tmp_path, monkeypatch, fake_tools):
    [reads] = make_files(tmp_path, "reads/S1.bam")
    sample_list = write_sample_list(tmp_path / "samples.tsv", [{"sample_id": "S1", "reads": reads}])
    monkeypatch.chdir(tmp_path)
    [status] = run_call_samples(*minimal_arguments(tmp_path, sample_list), "--reads_mode", "download")
    assert (status.status, status.attempts, status.failed_step) == ("failed", 2, "download")
    assert fake_tools() == []


def test_slices_mode_calls_a_local_slice_of_the_reads(tmp_path, monkeypatch, fake_tools, capsys):
    reads, _ = write_cram(tmp_path)
    (tmp_path / "intervals.bed").write_text("chr1\t10000\t10500\n")
    sample_list = write_sample_list(tmp_path / "samples.tsv", [{"sample_id": "SECRET", "reads": reads}])
    monkeypatch.chdir(tmp_path)
    arguments = minimal_arguments(tmp_path, sample_list) + ["--intervals", str(tmp_path / "intervals.bed")]
    [status] = run_call_samples(*arguments, "--reads_mode", "slices", "--slice_merge_gap_mb", "0")
    assert status.status == "done"

    # the slice that cram_slices makes, by its contents
    expected = tmp_path / "expected.cram"
    with open(reads + ".crai", "rb") as index:
        cram_slices.slice_cram(
            os.path.getsize(reads),
            index.read(),
            partial(call_samples.Files().fetch_range, reads),
            [str(tmp_path / "intervals.bed")],
            str(expected),
            padding=call_samples.SLICE_PADDING,
            merge_gap=0,
        )
    [propose_variants] = [call for call in fake_tools() if call["tool"] == "propose_variants"]
    arguments = propose_variants["args"]
    assert arguments[arguments.index("-I") + 1] == "file:" + hashlib.md5(expected.read_bytes()).hexdigest()
    assert arguments[arguments.index("--read-index") + 1].startswith("file:")
    assert os.path.getsize(expected) < os.path.getsize(reads) / 4
    log = capsys.readouterr().err
    assert re.search(r"sample 1: sliced \d+% of the reads' bytes in \d+ requests", log) and "SECRET" not in log


def test_slices_mode_downloads_a_bam_whole(tmp_path, monkeypatch, fake_tools, capsys):
    reads, index = make_files(tmp_path, "reads/S1.bam", "reads/S1.bam.bai")
    sample_list = write_sample_list(
        tmp_path / "samples.tsv", [{"sample_id": "S1", "reads": reads, "reads_index": index}]
    )
    monkeypatch.chdir(tmp_path)
    arguments = minimal_arguments(tmp_path, sample_list) + ["--intervals", "chr1"]
    [status] = run_call_samples(*arguments, "--reads_mode", "slices")
    assert status.status == "done"
    [propose_variants] = [call for call in fake_tools() if call["tool"] == "propose_variants"]
    arguments = propose_variants["args"]
    assert arguments[arguments.index("-I") + 1] == "file:" + hashlib.md5(b"reads/S1.bam\n").hexdigest()
    assert "sample 1: downloading the reads whole" in capsys.readouterr().err


@pytest.mark.parametrize(
    "reads, num_intervals, expected",
    [
        ([("a.cram", None), ("b.cram", "b.cram.crai")], 1, "slices"),
        ([("a.cram", None), ("b.bam", None)], 1, "download"),
        ([("a.cram", "a.csi")], 1, "download"),
        ([("a.cram", None)], 0, "download"),
    ],
)
def test_the_cohort_wdl_slices_crams_with_intervals_by_default(reads, num_intervals, expected):
    samples = [call_samples.Sample(n + 1, f"S{n}", path, index) for n, (path, index) in enumerate(reads)]
    assert call_samples.default_reads_mode(samples, num_intervals) == expected


def test_slices_mode_needs_intervals(tmp_path):
    with pytest.raises(SystemExit):
        call_samples.parse_arguments(minimal_arguments(tmp_path, "samples.tsv") + ["--reads_mode", "slices"])


def test_samples_at_once_share_the_cpus(tmp_path, monkeypatch, fake_tools):
    sample_list, _ = make_samples(tmp_path, ("A", "B", "C", "D"))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FAKE_SLEEP", "1")
    arguments = minimal_arguments(tmp_path, sample_list) + ["--cpus", "4", "--samples_at_once", "2"]
    statuses = run_call_samples(*arguments, "--reads_mode", "download")
    assert [status.status for status in statuses] == ["done"] * 4

    proposals = [call for call in fake_tools() if call["tool"] == "propose_variants"]
    for call in proposals:
        assert call["args"][call["args"].index("--threads") + 1] == "2"
        assert call["environment"]["OMP_NUM_THREADS"] == "2"
    # two at a time: each overlaps another, and no three overlap
    intervals = sorted((call["start"], call["end"]) for call in proposals)
    assert all(any(s < e2 and s2 < e for s2, e2 in intervals if (s2, e2) != (s, e)) for s, e in intervals)
    assert all(intervals[n + 2][0] >= min(intervals[n][1], intervals[n + 1][1]) for n in range(len(intervals) - 2))
    filtering = [call for call in fake_tools() if call["tool"] == "filter_variants"]
    assert all(call["args"][call["args"].index("--num_processes") + 1] == "2" for call in filtering)
    assert all(call["args"][call["args"].index("--num_workers") + 1] == "0" for call in filtering)


def test_memory_in_use_is_total_less_available(tmp_path):
    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemTotal:        8000000 kB\nMemFree:         1000000 kB\nMemAvailable:    5500000 kB\n")
    assert call_samples.memory_in_use_gb(str(meminfo)) == 2.5
    assert call_samples.memory_in_use_gb(str(tmp_path / "missing")) is None
    meminfo.write_text("MemTotal:        8000000 kB\n")
    assert call_samples.memory_in_use_gb(str(meminfo)) is None


def test_the_machine_description_names_the_cpu_model_and_the_disk(tmp_path):
    cpuinfo = tmp_path / "cpuinfo"
    cpuinfo.write_text("processor\t: 0\nmodel name\t: AMD EPYC 7B12\n\nprocessor\t: 1\nmodel name\t: AMD EPYC 7B12\n")
    assert call_samples.machine_description(str(tmp_path), str(cpuinfo)).startswith(
        f"AMD EPYC 7B12, {os.cpu_count()} CPUs, disk "
    )
    assert call_samples.machine_description(str(tmp_path), str(tmp_path / "missing")).startswith("unknown CPU, ")


def test_the_peak_memory_in_use_is_logged(tmp_path, monkeypatch, capsys, fake_tools):
    sample_list, _ = make_samples(tmp_path, ("A",))
    monkeypatch.chdir(tmp_path)
    readings = iter([1.5, 3.25, 2.0])
    monkeypatch.setattr(call_samples, "memory_in_use_gb", lambda: next(readings, 2.0))
    monkeypatch.setattr(call_samples, "MEMORY_POLL_SECONDS", 0.01)
    monkeypatch.setenv("FAKE_SLEEP", "0.2")
    statuses = run_call_samples(*minimal_arguments(tmp_path, sample_list))
    assert [status.status for status in statuses] == ["done"]
    err = capsys.readouterr().err
    assert "peak memory in use on the machine: 3.25 GB" in err
    assert re.search(r"machine: .+, \d+ CPUs, disk \d+ GB \(\d+ GB free\)", err)


class FakeMetadataServer(call_samples.MetadataServer):
    def __init__(self, tokens=("token-1", "token-2"), expires_in=3600):
        super().__init__()
        self.tokens, self.expires_in, self.served = list(tokens), expires_in, 0

    def token_json(self) -> str:
        self.served += 1
        token = self.tokens[min(self.served, len(self.tokens)) - 1]
        return json.dumps({"access_token": token, "expires_in": self.expires_in, "token_type": "Bearer"})


def test_stream_mode_gives_htslib_a_refreshed_token_and_the_project_to_bill(tmp_path, monkeypatch, fake_tools):
    rows = [{"sample_id": "S1", "reads": "gs://bucket/S1.cram"}]
    sample_list = write_sample_list(tmp_path / "samples.tsv", rows)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(call_samples, "MetadataServer", FakeMetadataServer)
    arguments = minimal_arguments(tmp_path, sample_list) + ["--gcs_project_for_requester_pays", "billed-project"]
    [status] = run_call_samples(*arguments)
    assert status.status == "done"

    [propose_variants] = [call for call in fake_tools() if call["tool"] == "propose_variants"]
    arguments = propose_variants["args"]
    assert arguments[arguments.index("-I") + 1] == "gs://bucket/S1.cram"
    assert "--read-index" not in arguments
    environment = propose_variants["environment"]
    assert environment["HTS_AUTH_LOCATION"] == str(tmp_path / "work" / "token.json")
    assert environment["GCS_REQUESTER_PAYS_PROJECT"] == "billed-project"
    assert environment["GCS_OAUTH_TOKEN"] in ("token-1", "token-2")


# ---- Google Cloud Storage ----


class FakeResponse(io.BytesIO):
    status = 200


class FakeOpener:
    """records requests, and answers 404 for the objects in missing and 200 otherwise"""

    def __init__(self, missing=(), errors=()):
        self.requests, self.missing, self.errors = [], set(missing), list(errors)

    def __call__(self, request, timeout=None):
        data = request.data.read() if hasattr(request.data, "read") else request.data
        self.requests.append((request.get_method(), request.full_url, dict(request.header_items()), data))
        if self.errors:
            raise self.errors.pop(0)
        if any(name in request.full_url for name in self.missing):
            raise urllib.error.HTTPError(request.full_url, 404, "Not Found", {}, None)
        return FakeResponse(b"{}")


def test_files_test_and_write_objects_with_the_json_api(tmp_path, monkeypatch):
    monkeypatch.setattr(call_samples.time, "sleep", lambda seconds: None)
    opener = FakeOpener(missing=["missing.done"], errors=[urllib.error.HTTPError("u", 503, "Unavailable", {}, None)])
    files = call_samples.Files(billing_project="billed", metadata=FakeMetadataServer(), opener=opener)
    # tried again after a 503
    assert files.exists("gs://bucket/dir/S 1/.done")
    assert not files.exists("gs://bucket/dir/missing.done")
    files.write_text("marker\n", "gs://bucket/dir/S1/.done")
    (tmp_path / "local.txt").write_text("contents")
    files.upload(str(tmp_path / "local.txt"), "gs://bucket/dir/S1/out.txt")

    urls = [url for _, url, _, _ in opener.requests]
    assert (
        urls[0]
        == urls[1]
        == "https://storage.googleapis.com/storage/v1/b/bucket/o/dir%2FS%201%2F.done?fields=name&userProject=billed"
    )
    assert urls[3].startswith(
        "https://storage.googleapis.com/upload/storage/v1/b/bucket/o?uploadType=media&name=dir%2FS1%2F.done"
    )
    assert [(method, data) for method, _, _, data in opener.requests[3:]] == [
        ("POST", b"marker\n"),
        ("POST", b"contents"),
    ]
    assert all(headers["Authorization"] == "Bearer token-1" for _, _, headers, _ in opener.requests)


class RangeOpener:
    """answers requests for an object's size and its byte ranges from data, the first range short"""

    def __init__(self, data: bytes):
        self.data, self.requests, self.short_once = data, [], True

    def __call__(self, request, timeout=None):
        headers = dict(request.header_items())
        self.requests.append((request.full_url, headers))
        if "fields=size" in request.full_url:
            return FakeResponse(json.dumps({"size": str(len(self.data))}).encode())
        start, end = map(int, headers["Range"].removeprefix("bytes=").split("-"))
        body = self.data[start : end + 1]
        if self.short_once:
            self.short_once = False
            body = body[:-1]
        return FakeResponse(body)


def test_files_fetch_byte_ranges_billed_to_the_project_and_try_again_after_a_short_one(monkeypatch):
    monkeypatch.setattr(call_samples.time, "sleep", lambda seconds: None)
    data = bytes(range(256)) * 4
    opener = RangeOpener(data)
    files = call_samples.Files(billing_project="billed", metadata=FakeMetadataServer(), opener=opener)
    assert files.size("gs://bucket/dir/reads.cram") == len(data)
    received = bytearray(100)

    def write(offset, chunk):
        received[offset : offset + len(chunk)] = chunk

    files.fetch_range("gs://bucket/dir/reads.cram", 300, 400, write)
    assert bytes(received) == data[300:400]
    ranged = [(url, headers) for url, headers in opener.requests if "Range" in headers]
    assert [headers["Range"] for _, headers in ranged] == ["bytes=300-399", "bytes=300-399"]
    assert all(url.endswith("dir%2Freads.cram?alt=media&userProject=billed") for url, _ in ranged)


def test_access_tokens_are_cached_until_they_near_expiry():
    metadata = FakeMetadataServer(expires_in=call_samples.TOKEN_MARGIN_SECONDS + 100)
    assert metadata.access_token() == metadata.access_token() == "token-1"
    nearly_expired = FakeMetadataServer(expires_in=call_samples.TOKEN_MARGIN_SECONDS - 1)
    assert [nearly_expired.access_token() for _ in range(2)] == ["token-1", "token-2"]


def test_downloads_keep_the_token_off_the_command_line(tmp_path, monkeypatch):
    commands = []

    def fake_run(command, capture_output=False):
        header_file = command[command.index("-H") + 1].removeprefix("@")
        commands.append((command, open(header_file).read(), stat.S_IMODE(os.stat(header_file).st_mode)))
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(call_samples.subprocess, "run", fake_run)
    files = call_samples.Files(billing_project="billed", metadata=FakeMetadataServer())
    files.fetch("gs://bucket/dir/S 1.cram", str(tmp_path / "reads.cram"))
    [(command, headers, mode)] = commands
    assert command[-1] == "https://storage.googleapis.com/bucket/dir/S%201.cram"
    assert not any("token-1" in word for word in command)
    assert headers == "Authorization: Bearer token-1\nx-goog-user-project: billed\n" and mode == 0o600
    assert os.listdir(tmp_path) == []


def test_a_failed_download_names_no_file(tmp_path, monkeypatch):
    # curl's exit code for an HTTP error, after a message that names the URL
    (tmp_path / "curl").write_text('#!/bin/bash\necho "error: $*" >&2\nexit 22\n')
    (tmp_path / "curl").chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    with pytest.raises(call_samples.StepFailed) as raised:
        call_samples.Files().fetch("https://example.com/SECRET.cram", str(tmp_path / "reads.cram"))
    assert raised.value.step == "download" and "22" in str(raised.value) and "SECRET" not in str(raised.value)


def test_index_candidates():
    assert call_samples.index_candidates("gs://b/x.cram") == ["gs://b/x.cram.crai", "gs://b/x.crai"]
    assert call_samples.index_candidates("x.bam") == ["x.bam.bai", "x.bai", "x.bam.csi", "x.csi"]
    with pytest.raises(ValueError):
        call_samples.index_candidates("x.sam")
