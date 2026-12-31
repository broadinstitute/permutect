"""
Tests that the ports of permutect.wdl's calling to other workflow languages, scripts/snakemake/Snakefile and
scripts/nextflow/main.nf, run what permutect.wdl runs: the same tools, with the same arguments, on the same inputs.  The
fake tools of test_call_samples, first on the PATH, record their calls, with each file argument as its contents' MD5,
and permutect.wdl's side is its tasks' commands, which these tests run as Cromwell would.  Each port's test needs its
engine; see `pixi run -e ports test-ports`.  test_workflow_ports_end_to_end runs the real tools.
"""

import json
import os
import re
import shutil
import subprocess
from collections import defaultdict

import pytest

from permutect.test.tools.test_call_samples import install_fake_tools
from permutect.test.tools.test_call_samples import make_files
from permutect.test.wdl.test_wdl_scripts import PERMUTECT_WDL
from permutect.test.wdl.test_wdl_scripts import SCRIPTS_DIR
from permutect.test.wdl.test_wdl_scripts import fill_placeholders
from permutect.test.wdl.test_wdl_scripts import run_bash
from permutect.test.wdl.test_wdl_scripts import task_command

SNAKEFILE = os.path.join(SCRIPTS_DIR, "snakemake", "Snakefile")
NEXTFLOW_MAIN = os.path.join(SCRIPTS_DIR, "nextflow", "main.nf")
SNAKEMAKE, NEXTFLOW = shutil.which("snakemake"), shutil.which("nextflow")
PORTS = [
    pytest.param("snakemake", marks=pytest.mark.skipif(SNAKEMAKE is None, reason="needs Snakemake")),
    pytest.param("nextflow", marks=pytest.mark.skipif(NEXTFLOW is None, reason="needs Nextflow")),
]

# The WDL's outputs that calling makes, by the paths in a port's output directory: a directory per task, named after
# the task, with the task's output file names.  Each scatter of ProposeVariants has its own directory.
FILTERING_OUTPUTS = (
    "PermutectFiltering/permutect-filtered.vcf.gz",
    "PermutectFiltering/permutect-filtered.vcf.gz.tbi",
    "PermutectFiltering/tensorboard.tar",
    "MergeProposals/merged.vcf.gz",
    "MergeProposals/merged.vcf.gz.tbi",
    "MergeProposals/merged.stats",
    "ProposeVariants/scatter-0/contigs.table",
    "ProposeVariants/scatter-0/read-groups.table",
)
SEGMENTATION_OUTPUTS = (
    "SegmentPileups/germline-model.pt",
    "SegmentPileups/tumor.segments.table",
    "SegmentPileups/tumor.segments.png",
    "SegmentPileups/contamination.table",
)
NORMAL_SEGMENTATION_OUTPUTS = ("SegmentPileups/normal.segments.table", "SegmentPileups/normal.segments.png")
READ_ORIENTATION_OUTPUTS = ("LearnReadOrientationModel/read-orientation-model.pt",)

# the inputs of the tests: every calling option of a matched-normal pair, nothing optional, and a tumor-only run, which
# ignores the normal it's given, with an exome's default scatters; and every calling option with a resource bundle,
# which gives every resource, or which the inputs override
ALL_OPTIONS, NO_OPTIONS, TUMOR_ONLY = "all options", "no options", "tumor-only"
BUNDLE_ONLY, BUNDLE_AND_INPUTS = "resource bundle", "resource bundle and inputs"
# the inputs that a resource bundle gives
BUNDLED = (
    "germline_resource",
    "common_variants_vcf",
    "dragstr_model",
    "slippage_model",
    "replication_timing",
    "regional_default_allele_frequencies",
    "is_exome",
)


def port_inputs(directory, options: str) -> dict:
    """permutect.wdl's inputs, which are the ports' too, with files of distinct contents"""
    tumor, tumor_index, normal, normal_index, reference, artifact_model, targets = make_files(
        directory, "tumor.bam", "tumor.bai", "normal.bam", "normal.bai", "ref.fasta", "artifact.pt", "targets.bed"
    )
    make_files(directory, "ref.fasta.fai")
    inputs = {"artifact_model": artifact_model, "ref_fasta": reference, "primary_bam": [tumor, tumor_index]}
    inputs |= {"control_bam": [normal, normal_index], "intervals": [targets], "batch_size": 64}
    inputs |= {"germline_resource": [], "common_variants_vcf": []}
    if options == ALL_OPTIONS:
        inputs["scatter_count"] = 2
        inputs["intervals"] += make_files(directory, "drivers.interval_list")
        inputs["germline_resource"] = make_files(directory, "germline.vcf.gz", "germline.vcf.gz.tbi")[:1]
        # the common variants with their index, which the workflows also accept
        inputs["common_variants_vcf"] = make_files(directory, "common.vcf.gz", "common.vcf.gz.tbi")
        inputs["force_call_vcf"] = make_files(directory, "alleles.vcf", "alleles.vcf.idx")[:1]
        inputs["force_call_filtered_alleles"] = True
        for name, file_name in (
            ("masks", "masks.bed"),
            ("dragstr_model", "dragstr.txt"),
            ("slippage_model", "slippage.pt"),
            ("replication_timing", "replication_timing.bedgraph.gz"),
            ("regional_default_allele_frequencies", "regional.bed.gz"),
        ):
            inputs[name] = make_files(directory, file_name)[0]
        inputs["run_orientation_bias_mixture_model_filter"] = True
        inputs["filter_pcr_errors"] = True
        # words that the shell splits, and quotes that keep words together
        inputs["propose_variants_extra_args"] = "--max-reads-per-alignment-start 50 --tag 'two words'"
        inputs["segment_pileups_extra_args"] = "--num_iterations 3"
        inputs["permutect_filtering_extra_args"] = "--seed 7"
        inputs |= {"num_spectrum_iterations": 5, "spectrum_learning_rate": 0.001, "spectrum_batch_size": 32}
    elif options == NO_OPTIONS:
        # one scatter, no normal and no index of the reads, which then aren't given to propose_variants
        inputs |= {"scatter_count": 1, "control_bam": [], "primary_bam": [tumor], "intervals": []}
    else:
        inputs |= {"tumor_only": True, "is_exome": True}
        inputs["common_variants_vcf"] = make_files(directory, "common.vcf.gz", "common.vcf.gz.tbi")[:1]
    return inputs


def bundle_inputs(directory, options: str) -> tuple[dict, dict]:
    """
    The inputs of a run with a resource bundle, and permutect.wdl's inputs of the same run without it, which are what
    its tasks get: every calling option, with an exome's default scatters.  With BUNDLE_ONLY the bundle gives every
    resource and is_exome.  With BUNDLE_AND_INPUTS the inputs override its germline resource, replication timing and
    is_exome, and take its common variants, given as [], DRAGstr model, given as "", and slippage model, left out.  The
    bundle's paths are relative to it, but for the DRAGstr model's, which is absolute.
    """
    wdl_inputs = port_inputs(directory, ALL_OPTIONS)
    del wdl_inputs["scatter_count"]
    wdl_inputs["is_exome"] = True
    bundle = {
        "description": "the test's resources",
        "germline_resource": os.path.basename(wdl_inputs["germline_resource"][0]),
        "common_variants_vcf": os.path.basename(wdl_inputs["common_variants_vcf"][0]),
        "dragstr_model": wdl_inputs["dragstr_model"],
        "slippage_model": os.path.basename(wdl_inputs["slippage_model"]),
        "replication_timing": os.path.basename(wdl_inputs["replication_timing"]),
        "regional_default_allele_frequencies": os.path.basename(wdl_inputs["regional_default_allele_frequencies"]),
        "is_exome": True,
    }
    inputs = {key: value for key, value in wdl_inputs.items() if key not in BUNDLED}
    inputs["resource_bundle"] = str(directory / "bundle.json")
    if options == BUNDLE_AND_INPUTS:
        bundle_germline_resource, _ = make_files(directory, "bundle-germline.vcf.gz", "bundle-germline.vcf.gz.tbi")
        (bundle_replication_timing,) = make_files(directory, "bundle-timing.bedgraph.gz")
        bundle |= {
            "germline_resource": os.path.basename(bundle_germline_resource),
            "replication_timing": os.path.basename(bundle_replication_timing),
            "is_exome": False,
        }
        inputs |= {key: wdl_inputs[key] for key in ("germline_resource", "replication_timing", "is_exome")}
        inputs |= {"common_variants_vcf": [], "dragstr_model": ""}
    (directory / "bundle.json").write_text(json.dumps(bundle))
    return wdl_inputs, inputs


def vcf_with_index(vcf: list[str]) -> list[str]:
    """a VCF input with its index, as permutect.wdl derives it"""
    if len(vcf) != 1:
        return vcf
    return vcf + [vcf[0] + (".tbi" if re.search(r"\.b?gz$", vcf[0]) else ".idx")]


def run_permutect_wdl_tasks(directory, inputs: dict) -> dict:
    """
    Run the commands of permutect.wdl's calling tasks on its inputs, each in its own directory, as Cromwell would, in
    the order of the workflow and with the inputs that it gives them.  Returns the WDL's outputs, by the paths of the
    ports' outputs.
    """
    inputs = defaultdict(lambda: None, inputs)

    def run_task(directory_name: str, task: str, task_inputs: dict) -> str:
        task_dir = directory / directory_name
        task_dir.mkdir(parents=True)
        command = fill_placeholders(task_command(PERMUTECT_WDL, task), defaultdict(lambda: None, task_inputs))
        # no GCP metadata server, as curl finds it
        result = run_bash(command, task_dir, {"curl": "#!/bin/bash\nexit 6\n"})
        assert result.returncode == 0, f"{task}: {result.stderr.decode()}"
        return str(task_dir)

    reference = [inputs["ref_fasta"], inputs["ref_fasta"] + ".fai"]
    tumor_only_mode = inputs["tumor_only"] or not inputs["control_bam"]
    num_scatters = inputs["scatter_count"] or (4 if inputs["is_exome"] else 20)
    proposals = [
        run_task(
            f"ProposeVariants/scatter-{index}",
            "ProposeVariants",
            {
                "intervals": inputs["intervals"],
                "masks": inputs["masks"],
                "scatter_count": num_scatters,
                "scatter_index": index,
                "reference": reference,
                "tumor_reads": inputs["primary_bam"],
                "normal_reads": [] if tumor_only_mode else inputs["control_bam"],
                "germline_resource": vcf_with_index(inputs["germline_resource"]),
                "blacklist_vcf": [],
                "common_variants_vcf": vcf_with_index(inputs["common_variants_vcf"]),
                "truth_vcf": [],
                "truth_supplement_vcf": [],
                "force_call_vcf": vcf_with_index(inputs["force_call_vcf"] or []),
                "force_call_filtered_alleles": bool(inputs["force_call_filtered_alleles"]),
                "make_training_dataset": False,
                "run_ob_filter": bool(inputs["run_orientation_bias_mixture_model_filter"]),
                "dragstr_model": inputs["dragstr_model"],
                "propose_variants_extra_args": inputs["propose_variants_extra_args"],
                "pileups_min_population_af": 0.01,
                "pileups_max_population_af": 0.99,
            },
        )
        for index in range(num_scatters)
    ]

    def scatter_files(name: str) -> list[str]:
        # the scatters' files that exist, as the task's glob outputs find them
        return [path for path in (os.path.join(scatter, name) for scatter in proposals) if os.path.exists(path)]

    merged = run_task(
        "MergeProposals",
        "MergeProposals",
        {
            "input_vcfs": scatter_files("output.vcf.gz"),
            "stats": scatter_files("output.vcf.gz.stats"),
            "tumor_pileups": scatter_files("tumor-pileups.table"),
            "normal_pileups": scatter_files("normal-pileups.table"),
        },
    )
    datasets = run_task("ConcatenateDatasets", "Concatenate", {"input_files": scatter_files("dataset.txt.gz")})
    split = run_task("SplitMultiallelics", "SplitMultiallelics", {"input_vcf": merged + "/merged.vcf.gz"})
    outputs = list(FILTERING_OUTPUTS)

    def merged_file(name: str):
        return os.path.join(merged, name) if os.path.exists(os.path.join(merged, name)) else None

    germline_model = None
    if merged_file("tumor-pileups.tsv"):
        normal_pileups = merged_file("normal-pileups.tsv")
        run_task(
            "SegmentPileups",
            "SegmentPileups",
            {
                "tumor_pileups": merged_file("tumor-pileups.tsv"),
                "normal_pileups": normal_pileups,
                "segment_pileups_extra_args": inputs["segment_pileups_extra_args"],
            },
        )
        germline_model = str(directory / "SegmentPileups" / "germline-model.pt")
        outputs += SEGMENTATION_OUTPUTS + (NORMAL_SEGMENTATION_OUTPUTS if normal_pileups else ())

    read_orientation_model = None
    if inputs["run_orientation_bias_mixture_model_filter"]:
        orientation = run_task(
            "LearnReadOrientationModel",
            "LearnReadOrientationModel",
            {"f1r2_counts": scatter_files("f1r2.tar.gz"), "germline_model": germline_model},
        )
        read_orientation_model = orientation + "/read-orientation-model.pt"
        outputs += READ_ORIENTATION_OUTPUTS

    run_task(
        "PermutectFiltering",
        "PermutectFiltering",
        {
            "proposed_vcf": split + "/output.vcf",
            "reference": reference,
            "hairpin_filter": bool(inputs["filter_pcr_errors"]),
            "artifact_model": inputs["artifact_model"],
            "test_dataset": datasets + "/concatenated.txt.gz",
            "contigs_table": proposals[0] + "/contigs.table",
            "germline_model": germline_model,
            "read_orientation_model": read_orientation_model,
            "slippage_model": inputs["slippage_model"],
            "replication_timing": inputs["replication_timing"],
            "regional_default_allele_frequencies": inputs["regional_default_allele_frequencies"],
            "proposal_stats": merged + "/merged.stats",
            "num_spectrum_iterations": inputs["num_spectrum_iterations"],
            "spectrum_learning_rate": inputs["spectrum_learning_rate"],
            "spectrum_batch_size": inputs["spectrum_batch_size"],
            "batch_size": inputs["batch_size"],
            # PermutectFiltering's default CPUs and DataLoader workers
            "num_cpus": 4,
            "num_dataloader_workers": 2,
            "permutect_filtering_extra_args": inputs["permutect_filtering_extra_args"],
            "truth_vcf": [],
            "intervals": inputs["intervals"],
            "masks": inputs["masks"],
            "split_mnvs": "false",
        },
    )
    return {output: str(directory / output) for output in outputs}


def run_port(port: str, directory, inputs: dict, cpus: int) -> str:
    """
    Run a port on permutect.wdl's inputs with propose_variants on the given CPUs, as permutect.wdl gives it every CPU
    of the machine, and at least 4 CPUs for filtering's default.  Returns the directory of the outputs.
    """
    directory.mkdir()
    output_dir = directory / "outputs"
    inputs_json = directory / "inputs.json"
    inputs_json.write_text(json.dumps(inputs | {"output_dir": str(output_dir)}))
    if port == "snakemake":
        command = [SNAKEMAKE, "--snakefile", SNAKEFILE, "--configfile", str(inputs_json), "--directory", str(directory)]
        command += ["--cores", str(max(cpus, 4)), "--set-threads", f"ProposeVariants={cpus}"]
    else:
        config = directory / "test.config"
        config.write_text(
            f"executor.cpus = {max(cpus, 4)}\n"
            f"process {{\n    withName: 'ProposeVariants' {{\n        cpus = {cpus}\n    }}\n}}\n"
        )
        command = [NEXTFLOW, "run", NEXTFLOW_MAIN, "-params-file", str(inputs_json), "-c", str(config)]
    environment = dict(os.environ, NXF_ANSI_LOG="false", NXF_DISABLE_CHECK_LATEST="true")
    result = subprocess.run(command, cwd=directory, env=environment, capture_output=True, text=True, timeout=600)
    assert result.returncode == 0, result.stdout + result.stderr
    return str(output_dir)


@pytest.fixture
def fake_tools(tmp_path, monkeypatch):
    return install_fake_tools(tmp_path, monkeypatch)


def tools_and_arguments(calls: list[dict]) -> list[list[str]]:
    # in any order, since the workflows run the scatters, and other independent tasks, at once
    return sorted([call["tool"]] + call["args"] for call in calls)


@pytest.mark.parametrize("options", [ALL_OPTIONS, NO_OPTIONS, TUMOR_ONLY, BUNDLE_ONLY, BUNDLE_AND_INPUTS])
@pytest.mark.parametrize("port", PORTS)
def test_the_ports_run_what_permutect_wdl_runs(tmp_path, fake_tools, port, options):
    if options in (BUNDLE_ONLY, BUNDLE_AND_INPUTS):
        inputs, inputs_of_port = bundle_inputs(tmp_path / "inputs", options)
    else:
        inputs = inputs_of_port = port_inputs(tmp_path / "inputs", options)
    # propose_variants' threads in permutect.wdl, every CPU of the machine
    cpus = int(subprocess.run(["getconf", "_NPROCESSORS_ONLN"], capture_output=True, text=True).stdout)
    wdl_outputs = run_permutect_wdl_tasks(tmp_path / "wdl", inputs)
    wdl_calls = fake_tools()

    port_output_dir = run_port(port, tmp_path / port, inputs_of_port, cpus)
    port_calls = fake_tools()[len(wdl_calls) :]
    assert tools_and_arguments(port_calls) == tools_and_arguments(wdl_calls)
    tools = {call["tool"] for call in port_calls}
    if options in (ALL_OPTIONS, BUNDLE_ONLY, BUNDLE_AND_INPUTS):
        assert tools == {
            "propose_variants",
            "merge_proposals",
            "bcftools",
            "segment_pileups",
            "learn_read_orientation_model",
            "pre_permutect_filtering",
            "filter_variants",
        }
    elif options == NO_OPTIONS:
        assert tools == {
            "propose_variants",
            "merge_proposals",
            "bcftools",
            "pre_permutect_filtering",
            "filter_variants",
        }

    # the WDL's outputs, at the same paths in each port's output directory, the same but for the times in the tar
    # archive of the TensorBoard report
    for output, wdl_output in wdl_outputs.items():
        assert os.path.exists(os.path.join(port_output_dir, output)), output
        if not output.endswith(".tar"):
            with open(wdl_output, "rb") as wdl_file, open(os.path.join(port_output_dir, output), "rb") as port_file:
                assert port_file.read() == wdl_file.read(), output


@pytest.mark.parametrize("port", PORTS)
def test_the_ports_reject_inputs_that_they_dont_take(tmp_path, port):
    # such as a truth VCF, whose evaluation only permutect.wdl does
    inputs = port_inputs(tmp_path / "inputs", NO_OPTIONS) | {"truth_vcf": []}
    with pytest.raises(AssertionError, match="truth_vcf"):
        run_port(port, tmp_path / port, inputs, cpus=1)


@pytest.mark.parametrize("port", PORTS)
def test_the_ports_need_a_germline_resource_or_a_resource_bundle(tmp_path, port):
    # as permutect.wdl does, given at least as []
    inputs = port_inputs(tmp_path / "inputs", NO_OPTIONS)
    del inputs["germline_resource"]
    # in Python's list format or Groovy's
    with pytest.raises(AssertionError, match=r"Missing inputs: \['?germline_resource'?\]"):
        run_port(port, tmp_path / port, inputs, cpus=1)
