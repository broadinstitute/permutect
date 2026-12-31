"""
End-to-end tests of the ports of permutect.wdl's calling to other workflow languages: permutect.wdl with Cromwell,
scripts/snakemake/Snakefile with Apptainer and scripts/nextflow/main.nf with Docker each call the slices of a SEQC2 WES
tumor-normal pair in integration-tests with the Permutect image's tools, and the ports' outputs are the WDL's.  They
need what the WDL tests need, Cromwell and the image (see `pixi run -e wdl test-wdl`), and each port its engine,
Snakemake with Apptainer and a .sif file of the image in PERMUTECT_TEST_SIF, or Nextflow with Docker, or the container
engine in NEXTFLOW_PROFILE; see `pixi run -e ports test-ports-end-to-end`.  Cromwell and Nextflow take some of the
resources from resource bundles, and Snakemake takes them all as inputs.
"""

import gzip
import json
import os
import shutil
import subprocess

import cyvcf2
import pytest
import torch

from permutect.test.test_file_names import *
from permutect.test.wdl.test_permutect_wdl import CROMWELL_JAR
from permutect.test.wdl.test_permutect_wdl import PERMUTECT_TEST_DOCKER
from permutect.test.wdl.test_permutect_wdl import run_cromwell
from permutect.test.wdl.test_workflow_ports import NEXTFLOW
from permutect.test.wdl.test_workflow_ports import NEXTFLOW_MAIN
from permutect.test.wdl.test_workflow_ports import SNAKEFILE
from permutect.test.wdl.test_workflow_ports import SNAKEMAKE
from permutect.tools.filter_variants import POST_PROB_INFO_KEY

PERMUTECT_TEST_SIF = os.environ.get("PERMUTECT_TEST_SIF")
NEXTFLOW_PROFILE = os.environ.get("NEXTFLOW_PROFILE", "docker")

pytestmark = pytest.mark.skipif(
    CROMWELL_JAR is None, reason="needs Cromwell and a Permutect docker image; see `pixi run -e wdl test-wdl`"
)

# permutect.wdl's outputs, by the paths of the ports' outputs
WDL_OUTPUTS = {
    "output_vcf": "PermutectFiltering/permutect-filtered.vcf.gz",
    "output_vcf_idx": "PermutectFiltering/permutect-filtered.vcf.gz.tbi",
    "tensorboard_report": "PermutectFiltering/tensorboard.tar",
    "proposed_vcf": "MergeProposals/merged.vcf.gz",
    "proposed_vcf_idx": "MergeProposals/merged.vcf.gz.tbi",
    "proposal_stats": "MergeProposals/merged.stats",
    "permutect_contigs_table": "ProposeVariants/scatter-0/contigs.table",
    "permutect_read_groups_table": "ProposeVariants/scatter-0/read-groups.table",
    "germline_model": "SegmentPileups/germline-model.pt",
    "tumor_segments": "SegmentPileups/tumor.segments.table",
    "tumor_segments_plot": "SegmentPileups/tumor.segments.png",
    "normal_segments": "SegmentPileups/normal.segments.table",
    "normal_segments_plot": "SegmentPileups/normal.segments.png",
    "contamination_table": "SegmentPileups/contamination.table",
    "read_orientation_model": "LearnReadOrientationModel/read-orientation-model.pt",
}


def calling_inputs() -> dict:
    """
    permutect.wdl's inputs, which are the ports' too, for the SEQC2 WES slices with every calling option but those
    that need resources of the whole genome: the normal, scatters of the intervals, masks, the germline resource and
    common variants, the read orientation model, the hairpin filter and the slippage model
    """
    return {
        "artifact_model": RELEASE_ARTIFACT_MODEL,
        "slippage_model": SEQC2_WES_SLIPPAGE_MODEL,
        "ref_fasta": HG38_CHR20_REFERENCE,
        "primary_bam": [SEQC2_WES_SLICE_TUMOR_BAM, SEQC2_WES_SLICE_TUMOR_BAM.removesuffix(".bam") + ".bai"],
        "control_bam": [SEQC2_WES_SLICE_NORMAL_BAM, SEQC2_WES_SLICE_NORMAL_BAM.removesuffix(".bam") + ".bai"],
        "intervals": [SEQC2_WES_SLICE_INTERVALS],
        "masks": SEQC2_WES_SLICE_MASKS,
        "germline_resource": [SEQC2_WES_SLICE_GERMLINE_RESOURCE],
        "common_variants_vcf": [SEQC2_WES_SLICE_COMMON_VARIANTS],
        "is_exome": True,
        "scatter_count": 2,
        "run_orientation_bias_mixture_model_filter": True,
        "filter_pcr_errors": True,
        "batch_size": 64,
        # data loader workers share tensors through a Unix socket in TMPDIR, which Cromwell's Local backend puts too
        # deep in the execution directory for the socket path length limit
        "num_workers": 0,
    }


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


def calling_inputs_with_a_bundle(directory) -> dict:
    """
    calling_inputs() with a resource bundle in the directory that gives the germline resource, by its absolute path,
    which the input [] takes, as from an unset Terra attribute; the common variants, copied beside it, by a relative
    path; is_exome; and a slippage model that doesn't exist, which the input overrides
    """
    for path in (SEQC2_WES_SLICE_COMMON_VARIANTS, SEQC2_WES_SLICE_COMMON_VARIANTS + ".tbi"):
        shutil.copy(path, directory)
    bundle = {
        "germline_resource": SEQC2_WES_SLICE_GERMLINE_RESOURCE,
        "common_variants_vcf": os.path.basename(SEQC2_WES_SLICE_COMMON_VARIANTS),
        "slippage_model": "missing.slippage-model.pt",
        "is_exome": True,
    }
    (directory / "bundle.json").write_text(json.dumps(bundle))
    inputs = {key: value for key, value in calling_inputs().items() if key not in ("common_variants_vcf", "is_exome")}
    return inputs | {"resource_bundle": str(directory / "bundle.json"), "germline_resource": []}


@pytest.fixture(scope="module")
def wdl_outputs(tmp_path_factory) -> dict:
    working_dir = tmp_path_factory.mktemp("wdl")
    inputs = calling_inputs_with_a_bundle(working_dir) | {"permutect_docker": PERMUTECT_TEST_DOCKER}
    metadata = run_cromwell(working_dir, {"Permutect." + name: value for name, value in inputs.items()})
    outputs = metadata["outputs"]
    return {path: outputs["Permutect." + output] for output, path in WDL_OUTPUTS.items()}


def run_port(command: list[str], working_dir, environment: dict = None) -> str:
    result = subprocess.run(command, cwd=working_dir, env=environment, capture_output=True, text=True, timeout=3600)
    assert result.returncode == 0, result.stdout + result.stderr
    return str(working_dir / "outputs")


@pytest.fixture(scope="module")
def snakemake_outputs(tmp_path_factory) -> str:
    if SNAKEMAKE is None or shutil.which("apptainer") is None or PERMUTECT_TEST_SIF is None:
        pytest.skip("needs Snakemake, Apptainer and a .sif file of the image in PERMUTECT_TEST_SIF")
    working_dir = tmp_path_factory.mktemp("snakemake")
    inputs = calling_inputs() | {"permutect_docker": PERMUTECT_TEST_SIF, "output_dir": str(working_dir / "outputs")}
    (working_dir / "inputs.json").write_text(json.dumps(inputs))
    command = [SNAKEMAKE, "--snakefile", SNAKEFILE, "--configfile", "inputs.json", "--cores", "4"]
    # Apptainer mounts the home and working directories and /tmp, and the inputs may be in neither
    command += ["--sdm", "apptainer", "--apptainer-args", f"--bind {os.path.dirname(HG38_CHR20_REFERENCE)}"]
    return run_port(command, working_dir)


@pytest.fixture(scope="module")
def nextflow_outputs(tmp_path_factory) -> str:
    if NEXTFLOW is None:
        pytest.skip("needs Nextflow")
    working_dir = tmp_path_factory.mktemp("nextflow")
    # the resources of the slices' bundle, whose paths are relative to it
    inputs = {key: value for key, value in calling_inputs().items() if key not in BUNDLED}
    inputs |= {"resource_bundle": SEQC2_WES_SLICE_BUNDLE, "permutect_docker": PERMUTECT_TEST_DOCKER}
    inputs["output_dir"] = str(working_dir / "outputs")
    (working_dir / "inputs.json").write_text(json.dumps(inputs))
    command = [NEXTFLOW, "run", NEXTFLOW_MAIN, "-params-file", "inputs.json", "-profile", NEXTFLOW_PROFILE]
    environment = dict(os.environ, NXF_ANSI_LOG="false", NXF_DISABLE_CHECK_LATEST="true")
    return run_port(command, working_dir, environment)


def vcf_lines(path: str) -> list[str]:
    with gzip.open(path, "rt") as vcf:
        return vcf.readlines()


def same_tensor(tensor: torch.Tensor, other: torch.Tensor) -> bool:
    """whether two tensors are the same, with NaN, eg a bound of a segment without heterozygous sites, equal to NaN"""
    if tensor.shape != other.shape or tensor.dtype != other.dtype:
        return False
    if tensor.is_floating_point():
        return torch.equal(tensor.isnan(), other.isnan()) and torch.equal(tensor.nan_to_num(), other.nan_to_num())
    return torch.equal(tensor, other)


def same_model(path: str, other_path: str) -> bool:
    """whether two models saved as tensors, strings and numbers are the same"""
    model, other = torch.load(path, weights_only=True), torch.load(other_path, weights_only=True)

    def same(value, other_value) -> bool:
        if isinstance(value, torch.Tensor):
            return isinstance(other_value, torch.Tensor) and same_tensor(value, other_value)
        if isinstance(value, dict):
            return value.keys() == other_value.keys() and all(same(value[key], other_value[key]) for key in value)
        if isinstance(value, (list, tuple)):
            return len(value) == len(other_value) and all(same(*pair) for pair in zip(value, other_value))
        return value == other_value

    return same(model, other)


def check_outputs_are_the_wdls(port_outputs: str, wdl_outputs: dict):
    for path, wdl_output in wdl_outputs.items():
        port_output = os.path.join(port_outputs, path)
        assert os.path.exists(port_output), path
        if path.endswith(".vcf.gz"):
            assert vcf_lines(port_output) == vcf_lines(wdl_output), path
        elif path.endswith(".pt"):
            assert same_model(port_output, wdl_output), path
        elif not path.endswith((".tbi", ".tar", ".png")):
            with open(port_output, "rb") as port_file, open(wdl_output, "rb") as wdl_file:
                assert port_file.read() == wdl_file.read(), path


def test_the_wdl_calls_the_slices(wdl_outputs):
    # propose_variants and filter_variants call something, passing and filtered, and so the comparisons below compare
    # something
    records = list(cyvcf2.VCF(wdl_outputs[WDL_OUTPUTS["output_vcf"]]))
    assert len(records) >= 5
    assert all(v.INFO.get(POST_PROB_INFO_KEY) is not None for v in records)
    assert {v.FILTER is None for v in records} == {True, False}
    assert all(os.path.exists(output) for output in wdl_outputs.values())


def test_snakemake_makes_the_wdls_outputs(snakemake_outputs, wdl_outputs):
    check_outputs_are_the_wdls(snakemake_outputs, wdl_outputs)


def test_nextflow_makes_the_wdls_outputs(nextflow_outputs, wdl_outputs):
    check_outputs_are_the_wdls(nextflow_outputs, wdl_outputs)
