import io
import json
import os
import subprocess
import tarfile

import cyvcf2
import pysam
import pytest

from permutect.misc_utils import get_tumor_sample_index
from permutect.read_orientation.read_orientation_model import ReadOrientationModel
from permutect.test.test_file_names import *
from permutect.test.wdl.test_wdl_scripts import task_output_files
from permutect.test.wdl.test_wdl_scripts import task_output_globs
from permutect.tools.filter_variants import POST_PROB_INFO_KEY
from permutect.tools.pre_permutect_filtering import HAIRPIN_FILTER
from permutect.tools.pre_permutect_filtering import MULTIALLELIC_INDEL_FILTER
from permutect.utils.gatk_table import SAMPLE_METADATA_PREFIX

PERMUTECT_TEST_DOCKER = os.environ.get("PERMUTECT_TEST_DOCKER", "permutect:wdl-test")
CROMWELL_JAR = os.environ.get("CROMWELL_JAR")
PERMUTECT_WDL = os.path.abspath(os.path.join(test_dir, "..", "..", "scripts", "permutect.wdl"))
# the workflow's calls that run propose_variants and archive its outputs, which a run given a cache skips
PROPOSE_VARIANTS_CALLS = {
    "Permutect.ProposeVariants",
    "Permutect.MergeProposals",
    "Permutect.ArchiveProposals",
}

pytestmark = pytest.mark.skipif(
    CROMWELL_JAR is None, reason="WDL tests need Cromwell and a Permutect docker image; see `pixi run -e wdl test-wdl`"
)


def tumor_sample(vcf_path: str) -> str:
    """the tumor sample of a propose_variants VCF"""
    vcf = cyvcf2.VCF(vcf_path)
    sample = vcf.samples[get_tumor_sample_index(vcf)]
    vcf.close()
    return sample


def relabel_f1r2_counts(f1r2_counts: str, sample: str, output: str) -> str:
    """
    A copy of a tar.gz of one sample's F1R2 counts, as propose_variants makes it, as the counts of another sample: the
    tables name their sample in their metadata and in their file names, eg <sample>.ACG.alt_table
    """
    with tarfile.open(f1r2_counts, "r:gz") as source, tarfile.open(output, "w:gz") as relabeled:
        for member in source:
            first_line, _, rest = source.extractfile(member).read().decode().partition("\n")
            assert first_line.startswith(SAMPLE_METADATA_PREFIX), f"{member.name} does not start by naming its sample"
            old_sample = first_line.removeprefix(SAMPLE_METADATA_PREFIX)
            text = f"{SAMPLE_METADATA_PREFIX}{sample}\n{rest}".encode()
            directory, name = os.path.split(member.name)
            assert name.startswith(old_sample + "."), f"{member.name} is not named after its sample {old_sample}"
            info = tarfile.TarInfo(os.path.join(directory, sample + name.removeprefix(old_sample)))
            info.size = len(text)
            relabeled.addfile(info, io.BytesIO(text))
    return output


def make_cached_proposals(
    working_dir, archive_name: str, with_pileups: bool, with_normal: bool, with_f1r2_counts: bool
) -> str:
    """
    An archive of propose_variants outputs for SEQC2 WES chr20, as made by the ArchiveProposals task, with or without
    the pileups at common variants, which include the normal's only for a matched-normal run, and with or without the
    F1R2 counts of the scatters, for which another sample's counts stand in.  Those are relabeled as the VCF's tumor
    sample, since filter_variants accepts only a read orientation model of that sample.
    """
    # the VCF bgzipped and indexed, as MergeProposals makes it
    proposed_vcf = os.path.join(working_dir, f"{archive_name}-proposed.vcf.gz")
    pysam.tabix_compress(MUTECT2_SEQC2_WES_VCF, proposed_vcf, force=True)
    pysam.tabix_index(proposed_vcf, preset="vcf", force=True)
    proposals = {
        "test_dataset": SEQC2_WES_PLAIN_TEXT_DATA,
        "proposed_vcf": proposed_vcf,
        "proposed_vcf_idx": proposed_vcf + ".tbi",
        "contigs_table": HG38_CONTIGS_TABLE,
        "proposal_stats": MUTECT2_SEQC2_WES_STATS,
    }
    if with_pileups:
        proposals["tumor_pileups"] = SEQC2_WES_TUMOR_PILEUPS
        if with_normal:
            proposals["normal_pileups"] = SEQC2_WES_NORMAL_PILEUPS

    archive = os.path.join(working_dir, archive_name)
    file_names_in_archive = task_output_files(PERMUTECT_WDL, "ExtractProposals")
    f1r2_directory = os.path.dirname(task_output_globs(PERMUTECT_WDL, "ExtractProposals")["f1r2_counts"])
    with tarfile.open(archive, "w") as tar:
        for name, proposal in proposals.items():
            tar.add(proposal, arcname=file_names_in_archive[name])
        for n, scatter in enumerate(DREAM_TUMOR_4_F1R2_SCATTERS if with_f1r2_counts else []):
            relabeled = relabel_f1r2_counts(
                scatter,
                tumor_sample(MUTECT2_SEQC2_WES_VCF),
                os.path.join(working_dir, f"{archive_name}-f1r2-{n}.tar.gz"),
            )
            tar.add(relabeled, arcname=os.path.join(f1r2_directory, f"scatter-{n}.tar.gz"))
    return archive


def run_permutect_wdl(
    working_dir,
    filter_pcr_errors: bool,
    with_pileups: bool,
    tumor_only: bool,
    with_normal: bool,
    learn_read_orientation: bool = False,
    truth_vcf: str = None,
) -> dict:
    """
    Run permutect.wdl with Cromwell on SEQC2 WES chr20 data, giving cached propose_variants outputs so that
    propose_variants is skipped.
    With learn_read_orientation, the run has run_orientation_bias_mixture_model_filter and the caches have F1R2 counts.
    With a bgzipped, indexed truth VCF, concordance evaluates the calls, with MNVs split.
    Returns the Cromwell workflow metadata.
    """
    tumor_only_mode = tumor_only or not with_normal

    # the workflow requires reads, but only propose_variants uses them
    placeholder_bam, placeholder_bai = os.path.join(working_dir, "reads.bam"), os.path.join(working_dir, "reads.bai")
    for placeholder in (placeholder_bam, placeholder_bai):
        open(placeholder, "w").close()

    inputs = {
        "Permutect.artifact_model": RELEASE_ARTIFACT_MODEL,
        # as in the release's calling configuration, the slippage model of the samples' sequencing technology
        "Permutect.slippage_model": SEQC2_WES_SLIPPAGE_MODEL,
        "Permutect.ref_fasta": HG38_CHR20_REFERENCE,
        "Permutect.primary_bam": [placeholder_bam, placeholder_bai],
        # without a normal, the empty strings that Terra may make of unset data table values, which the workflow ignores
        "Permutect.control_bam": [placeholder_bam, placeholder_bai] if with_normal else ["", ""],
        "Permutect.scatter_count": 1,
        "Permutect.batch_size": 64,
        # data loader workers share tensors through a Unix socket in TMPDIR, which Cromwell's Local backend puts too
        # deep in the execution directory for the socket path length limit
        "Permutect.num_workers": 0,
        "Permutect.filter_pcr_errors": filter_pcr_errors,
        "Permutect.run_orientation_bias_mixture_model_filter": learn_read_orientation,
        # a tumor-only run is also given matched-normal cached outputs, which it must ignore
        "Permutect.cached_proposals": make_cached_proposals(
            working_dir,
            "cached_proposals.tar",
            with_pileups,
            with_normal=True,
            with_f1r2_counts=learn_read_orientation,
        ),
        "Permutect.tumor_only": tumor_only,
        "Permutect.permutect_docker": PERMUTECT_TEST_DOCKER,
        # Terra turns unset optional inputs into empty strings, which the workflow must treat as unset
        "Permutect.evaluation_masks": "",
        "Permutect.intervals": [""],
        "Permutect.evaluation_intervals": [""],
        "Permutect.germline_resource": [""],
        "Permutect.common_variants_vcf": ["", ""],
        "Permutect.truth_vcf": [truth_vcf] if truth_vcf else [""],
        "Permutect.split_mnvs": truth_vcf is not None,
        "Permutect.concordance_header": "SEQC2 WES chr20",
        "Permutect.tumor_only_cached_proposals": (
            make_cached_proposals(
                working_dir, "tumor_only_cached_proposals.tar", with_pileups, False, learn_read_orientation
            )
            if tumor_only_mode
            else ""
        ),
    }
    return run_cromwell(working_dir, inputs)


def run_cromwell(working_dir, inputs: dict) -> dict:
    """
    Run permutect.wdl with Cromwell on the given inputs, and return the workflow metadata after checking that it
    succeeded
    """
    inputs_json, metadata_json = os.path.join(working_dir, "inputs.json"), os.path.join(working_dir, "metadata.json")
    with open(inputs_json, "w") as file:
        json.dump(inputs, file)

    # Cromwell writes its executions and logs into the working directory.  Looking up the docker image's hash in a
    # registry is pointless for a locally built image.
    cromwell_command = ["java", "-Ddocker.hash-lookup.enabled=false", "-jar", os.path.abspath(CROMWELL_JAR), "run"]
    subprocess.run(
        cromwell_command + [PERMUTECT_WDL, "--inputs", inputs_json, "--metadata-output", metadata_json],
        cwd=working_dir,
        timeout=3600,
    )
    assert os.path.exists(metadata_json), "Cromwell did not run the workflow; see its log above"
    with open(metadata_json) as file:
        metadata = json.load(file)
    assert metadata["status"] == "Succeeded", json.dumps(metadata.get("failures"), indent=2)
    return metadata


def check_cached_proposals(
    metadata: dict, with_pileups: bool, tumor_only_mode: bool, learn_read_orientation: bool = False
):
    # the cache for this run's mode is unpacked rather than running propose_variants, and both caches are passed through
    # to the outputs as is
    calls = metadata["calls"]
    assert "Permutect.ExtractProposals" in calls
    assert not PROPOSE_VARIANTS_CALLS & calls.keys()
    inputs, outputs = metadata["inputs"], metadata["outputs"]
    cache_used = inputs["tumor_only_cached_proposals" if tumor_only_mode else "cached_proposals"]
    assert calls["Permutect.ExtractProposals"][0]["inputs"]["cached_proposals"] == cache_used
    assert outputs["Permutect.proposals"] == inputs["cached_proposals"]
    tumor_only_cache = inputs["tumor_only_cached_proposals"] if tumor_only_mode else None
    assert outputs["Permutect.tumor_only_proposals"] == tumor_only_cache

    # with pileups, segment_pileups segments the samples, the normal only in a matched-normal run, and filter_variants
    # uses the germline model
    assert ("Permutect.SegmentPileups" in calls) == with_pileups
    filtering_inputs = calls["Permutect.PermutectFiltering"][0]["inputs"]
    assert (filtering_inputs["germline_model"] is not None) == with_pileups
    for output in ("germline_model", "tumor_segments", "tumor_segments_plot", "contamination_table"):
        assert (outputs["Permutect." + output] is not None) == with_pileups
    for output in ("normal_segments", "normal_segments_plot"):
        assert (outputs["Permutect." + output] is not None) == (with_pileups and not tumor_only_mode)

    # with run_orientation_bias_mixture_model_filter, learn_read_orientation_model learns the model of the cached F1R2
    # counts' sample, relabeled as the tumor sample, given the germline model if there are pileups
    assert ("Permutect.LearnReadOrientationModel" in calls) == learn_read_orientation
    if learn_read_orientation:
        orientation_inputs = calls["Permutect.LearnReadOrientationModel"][0]["inputs"]
        assert (orientation_inputs["germline_model"] is not None) == with_pileups
    read_orientation_model = outputs["Permutect.read_orientation_model"]
    assert (read_orientation_model is not None) == learn_read_orientation
    assert (filtering_inputs["read_orientation_model"] is not None) == learn_read_orientation
    if learn_read_orientation:
        assert ReadOrientationModel.load(read_orientation_model).sample == tumor_sample(MUTECT2_SEQC2_WES_VCF)


def output_vcf_records(metadata: dict) -> list[cyvcf2.Variant]:
    outputs = metadata["outputs"]
    for output in ("output_vcf", "output_vcf_idx", "tensorboard_report"):
        assert os.path.exists(outputs["Permutect." + output])
    return list(cyvcf2.VCF(outputs["Permutect.output_vcf"]))


def has_filter(v: cyvcf2.Variant, filter_name: str) -> bool:
    return v.FILTER is not None and filter_name in v.FILTER.split(";")


@pytest.fixture(scope="module")
def metadata_with_pcr_error_filtering(tmp_path_factory):
    # also learning the read orientation model
    working_dir = tmp_path_factory.mktemp("with_pcr_error_filtering")
    return run_permutect_wdl(
        working_dir,
        filter_pcr_errors=True,
        with_pileups=True,
        tumor_only=False,
        with_normal=True,
        learn_read_orientation=True,
    )


def make_truth_vcf(working_dir) -> str:
    """
    A truth VCF for concordance to evaluate the calls with: every third record of the SEQC2 WES chr20 VCF, bgzipped
    and indexed
    """
    with open(MUTECT2_SEQC2_WES_VCF) as vcf:
        lines = vcf.readlines()
    header = [line for line in lines if line.startswith("#")]
    records = [line for line in lines if not line.startswith("#")]
    plain = os.path.join(working_dir, "truth.vcf")
    with open(plain, "w") as truth:
        truth.writelines(header + records[::3])
    return pysam.tabix_index(plain, preset="vcf", force=True)


@pytest.fixture(scope="module")
def metadata_without_pcr_error_filtering(tmp_path_factory):
    # with tumor_only overriding the normal, so that only the tumor is segmented, and a truth VCF
    working_dir = tmp_path_factory.mktemp("without_pcr_error_filtering")
    return run_permutect_wdl(
        working_dir,
        filter_pcr_errors=False,
        with_pileups=True,
        tumor_only=True,
        with_normal=True,
        truth_vcf=make_truth_vcf(str(working_dir)),
    )


@pytest.fixture(scope="module")
def metadata_without_normal(tmp_path_factory):
    # tumor-only because the normal's reads are the empty strings that Terra may give for unset data table values,
    # although tumor_only is false.
    # Also without pileups, which propose_variants makes only with common variants.
    working_dir = tmp_path_factory.mktemp("without_normal")
    return run_permutect_wdl(
        working_dir, filter_pcr_errors=False, with_pileups=False, tumor_only=False, with_normal=False
    )


def test_permutect_wdl_with_pcr_error_filtering(metadata_with_pcr_error_filtering):
    check_cached_proposals(
        metadata_with_pcr_error_filtering, with_pileups=True, tumor_only_mode=False, learn_read_orientation=True
    )
    filtering_inputs = metadata_with_pcr_error_filtering["calls"]["Permutect.PermutectFiltering"][0]["inputs"]
    assert filtering_inputs["hairpin_filter"]
    assert filtering_inputs["slippage_model"] is not None
    # the empty truth VCF counts as no truth VCF
    assert filtering_inputs["truth_vcf"] == []
    assert metadata_with_pcr_error_filtering["outputs"]["Permutect.concordance_summary"] is None
    records = output_vcf_records(metadata_with_pcr_error_filtering)
    assert any(v.INFO.get(POST_PROB_INFO_KEY) is not None for v in records)

    target_records = [v for v in records if v.CHROM == "chr20" and v.POS == 4932703]
    assert len(target_records) == 1
    assert has_filter(target_records[0], HAIRPIN_FILTER)


def test_permutect_wdl_without_pcr_error_filtering(metadata_without_pcr_error_filtering):
    check_cached_proposals(metadata_without_pcr_error_filtering, with_pileups=True, tumor_only_mode=True)
    # pre_permutect_filtering runs regardless, for its multiallelic indel filter, but without its hairpin filter
    filtering_inputs = metadata_without_pcr_error_filtering["calls"]["Permutect.PermutectFiltering"][0]["inputs"]
    assert not filtering_inputs["hairpin_filter"]
    records = output_vcf_records(metadata_without_pcr_error_filtering)
    assert any(v.INFO.get(POST_PROB_INFO_KEY) is not None for v in records)
    assert not any(has_filter(v, HAIRPIN_FILTER) for v in records)
    assert any(has_filter(v, MULTIALLELIC_INDEL_FILTER) for v in records)

    # concordance evaluates the calls inside PermutectFiltering: the summary, under the header line, and the calls and
    # truth variants by status
    outputs = metadata_without_pcr_error_filtering["outputs"]
    summary = open(outputs["Permutect.concordance_summary"]).read().splitlines()
    assert summary[0] == "SEQC2 WES chr20"
    table = [line.split("\t") for line in summary[1:] if line.strip()]
    true_positives = sum(int(dict(zip(table[0], row))["TP"]) for row in table[1:])
    assert true_positives > 0
    assert true_positives == len(list(cyvcf2.VCF(outputs["Permutect.tp"])))
    for status in ("tp", "fp", "fn", "ffn", "ftn"):
        assert os.path.exists(outputs[f"Permutect.{status}_idx"])
        assert outputs[f"Permutect.{status}_idx"] == outputs[f"Permutect.{status}"] + ".tbi"


def test_permutect_wdl_without_normal(metadata_without_normal):
    check_cached_proposals(metadata_without_normal, with_pileups=False, tumor_only_mode=True)
    records = output_vcf_records(metadata_without_normal)
    assert any(v.INFO.get(POST_PROB_INFO_KEY) is not None for v in records)


@pytest.fixture(scope="module")
def metadata_making_a_training_dataset(tmp_path_factory):
    # from a cached plain text dataset, so that propose_variants is skipped
    working_dir = tmp_path_factory.mktemp("making_a_training_dataset")
    placeholder_bam = os.path.join(working_dir, "reads.bam")
    open(placeholder_bam, "w").close()
    inputs = {
        "Permutect.make_training_dataset": True,
        "Permutect.ref_fasta": HG38_CHR20_REFERENCE,
        "Permutect.primary_bam": [placeholder_bam],
        "Permutect.control_bam": [],
        "Permutect.scatter_count": 1,
        "Permutect.intervals": [],
        "Permutect.germline_resource": [],
        "Permutect.common_variants_vcf": [],
        "Permutect.cached_plain_text_dataset": SMALL_PLAIN_TEXT_DATA,
        "Permutect.permutect_docker": PERMUTECT_TEST_DOCKER,
        # Terra turns unset optional inputs into empty strings, which the workflow must treat as unset
        "Permutect.artifact_model": "",
        "Permutect.cached_proposals": "",
    }
    return run_cromwell(working_dir, inputs)


def test_permutect_wdl_making_a_training_dataset(metadata_making_a_training_dataset):
    # the cached plain text dataset is preprocessed instead of running propose_variants, and nothing is filtered
    calls, outputs = metadata_making_a_training_dataset["calls"], metadata_making_a_training_dataset["outputs"]
    assert "Permutect.Preprocess" in calls
    assert not PROPOSE_VARIANTS_CALLS & calls.keys()
    assert "Permutect.ExtractProposals" not in calls and "Permutect.PermutectFiltering" not in calls
    assert outputs["Permutect.plain_text_dataset"] == SMALL_PLAIN_TEXT_DATA
    assert tarfile.is_tarfile(outputs["Permutect.train_tar"])
    assert outputs["Permutect.output_vcf"] is None and outputs["Permutect.proposals"] is None
