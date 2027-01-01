"""
Fast checks of the WDL scripts that need neither Cromwell nor Docker.
"""

import glob
import os
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
from collections import defaultdict

import cyvcf2
import pysam
import pytest

from permutect import constants
from permutect.test.test_file_names import test_dir
from permutect.tools import edit_dataset
from permutect.tools import learn_read_orientation_model
from permutect.tools import learn_slippage_model
from permutect.tools import segment_pileups
from permutect.utils.allele_utils import allele_key

SCRIPTS_DIR = os.path.abspath(os.path.join(test_dir, "..", "..", "scripts"))
COMPARE_WDL = os.path.join(SCRIPTS_DIR, "compare_permutect_results.wdl")
CONCATENATE_WDL = os.path.join(SCRIPTS_DIR, "concatenate.wdl")
EDIT_DATASET_WDL = os.path.join(SCRIPTS_DIR, "permutect_edit_dataset.wdl")
MERGE_DATASETS_WDL = os.path.join(SCRIPTS_DIR, "permutect_merge_datasets.wdl")
PERMUTECT_WDL = os.path.join(SCRIPTS_DIR, "permutect.wdl")
LEARN_SLIPPAGE_MODEL_WDL = os.path.join(SCRIPTS_DIR, "learn_slippage_model.wdl")
TRAIN_ARTIFACT_MODEL_WDL = os.path.join(SCRIPTS_DIR, "train_artifact_model.wdl")
DOCKERFILE = os.path.join(SCRIPTS_DIR, "..", "Dockerfile")

# the minimum NVIDIA driver for each CUDA major version: https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/
MINIMUM_NVIDIA_DRIVERS = {12: (525, 60, 13), 13: (580, 65, 6)}


def test_index_inputs_are_given_index_files():
    # e.g. permutect_ffn_idx = PermutectConcordance.ffn passed the VCF itself as its own index
    bindings = []
    for wdl in glob.glob(os.path.join(SCRIPTS_DIR, "*.wdl")):
        with open(wdl) as file:
            for line_number, line in enumerate(file, start=1):
                # call inputs are bound as 'name = expression'; declarations start with a type instead
                match = re.match(r"\s*(\w+_idx)\s*=\s*(.+?),?\s*$", line)
                if match:
                    bindings.append((os.path.basename(wdl), line_number, match.group(1), match.group(2)))

    assert bindings, "no index-file inputs found; has the WDL syntax changed?"

    # an index is a file whose name says so, or element 1 of an array of a VCF and its index, such as
    # truth_vcf_with_index[1]
    def is_index(expression: str) -> bool:
        return "idx" in expression or re.search(r"_with_index\[1\]$", expression) is not None

    wrong = [binding for binding in bindings if not is_index(binding[3])]
    assert not wrong, f"index inputs bound to something other than an index: {wrong}"


def test_gpu_tasks_request_a_driver_for_the_cuda_of_the_docker_image():
    # PyTorch can't use a GPU whose driver is older than its CUDA version needs, and silently runs on the CPU
    with open(DOCKERFILE) as file:
        # the default of the Dockerfile's TORCH build argument, the PyTorch wheel index of its CUDA build
        cuda_major = int(re.search(r"ARG TORCH=cu(\d+)\d\b", file.read()).group(1))
    driver_versions = []
    for wdl in glob.glob(os.path.join(SCRIPTS_DIR, "*.wdl")):
        with open(wdl) as file:
            versions = re.findall(r'nvidiaDriverVersion:\s*"([\d.]+)"', file.read())
        driver_versions += [(os.path.basename(wdl), version) for version in versions]

    assert driver_versions, "no nvidiaDriverVersion found; has the WDL syntax changed?"
    minimum = MINIMUM_NVIDIA_DRIVERS[cuda_major]
    too_old = [f"{wdl}: {version}" for wdl, version in driver_versions if tuple(map(int, version.split("."))) < minimum]
    assert not too_old, f"drivers too old for CUDA {cuda_major}: {too_old}"


def test_command_placeholders_start_with_a_tilde():
    # a placeholder written {" --source " + new_source} instead of ~{...} reaches bash as literal text
    missing_tilde = []
    for wdl in glob.glob(os.path.join(SCRIPTS_DIR, "*.wdl")):
        with open(wdl) as file:
            text = file.read()
        for command in re.finditer(r"command\s*<<<(.*?)>>>", text, re.S):
            for placeholder in re.finditer(r'(?<![~$])\{\s*(?:"|true=|false=|sep=|default=)', command.group(1)):
                line_number = text.count("\n", 0, command.start(1) + placeholder.start()) + 1
                missing_tilde.append(f"{os.path.basename(wdl)}:{line_number}")

    assert not missing_tilde, f"command placeholders missing their ~: {missing_tilde}"


def test_runtime_attributes_guard_optional_inputs():
    # e.g. memory: mem + " GB" with Int? mem failed runtime evaluation in Cromwell whenever mem was not given
    unguarded = []
    for wdl in glob.glob(os.path.join(SCRIPTS_DIR, "*.wdl")):
        with open(wdl) as file:
            text = file.read()
        for task in re.split(r"^(?=task |workflow )", text, flags=re.M):
            runtime = re.search(r"runtime\s*\{(.*?)\}", task, re.S)
            if not task.startswith("task ") or runtime is None:
                continue
            optional_names = re.findall(r"^\s*[\w\[\], ]+\?\s+(\w+)", task[: task.index("command")], re.M)
            # the expressions after each 'key:', without string literals and with select_first([...]) and defined(...)
            expressions = "\n".join(re.findall(r"^\s*\w+\s*:(.*)$", runtime.group(1), re.M))
            expressions = re.sub(r'"[^"]*"|select_first\(\[[^\]]*\]\)|defined\(\w+\)', "", expressions)
            for name in optional_names:
                if re.search(r"\b" + name + r"\b", expressions):
                    unguarded.append(f"{os.path.basename(wdl)} task {task.split()[1]}: {name}")

    assert not unguarded, f"optional inputs used in runtime attributes without select_first or defined: {unguarded}"


def workflow_inputs_and_body(wdl_path: str) -> tuple[str, str]:
    """
    The input section of a WDL's workflow and the rest of the workflow, without comments
    """
    with open(wdl_path) as file:
        text = re.sub(r"#[^\n]*", "", file.read())
    workflow = re.search(r"^workflow \w+ \{.*?(?=^task |\Z)", text, re.M | re.S).group(0)
    inputs = re.search(r"\binput\s*\{(.*?)\n\s*\}", workflow, re.S).group(1)
    return inputs, workflow.replace(inputs, "")


def test_workflow_inputs_are_used():
    # e.g. Permutect.split_intervals_extra_args was declared but never passed to propose_variants, so setting it did
    # nothing
    unused = []
    for wdl in glob.glob(os.path.join(SCRIPTS_DIR, "*.wdl")):
        inputs, rest_of_workflow = workflow_inputs_and_body(wdl)
        for name in re.findall(r"^\s*[\w\[\], ]+\??\s+(\w+)\s*(?:=|$)", inputs, re.M):
            if not re.search(r"\b" + name + r"\b", rest_of_workflow):
                unused.append(f"{os.path.basename(wdl)}: {name}")

    assert not unused, f"workflow inputs that are never used: {unused}"


# an input's empty-string hack, eg File? gnomad_hack = if select_first([gnomad, ""]) == "" then NONE else gnomad
HACK_DECLARATION = r"^\s*\w+\?\s+(\w+_hack)\s*=\s*if\s*\(?\s*select_first\(\[\s*(\w+)\s*,.*$"


def test_inputs_with_empty_string_hacks_are_used_only_through_them():
    # Terra turns unset inputs into "", which counts as defined, so an input whose hack turns "" back into an empty
    # Optional must be used only through the hack.  e.g. MakeTrainingDataset checked defined(cached_plain_text_dataset)
    # and never used cached_plain_text_dataset_hack, so on Terra an unset cached dataset skipped propose_variants
    num_hacks, misused = 0, []
    for wdl in glob.glob(os.path.join(SCRIPTS_DIR, "*.wdl")):
        _, body = workflow_inputs_and_body(wdl)
        rest_of_workflow = re.sub(HACK_DECLARATION, "", body, flags=re.M)
        for hack, name in re.findall(HACK_DECLARATION, body, re.M):
            num_hacks += 1
            # a use of the input itself, not the name of a call input that the hack is bound to, nor a struct's member of
            # the same name, such as resource_bundle's bundle.slippage_model
            if re.search(r"(?<!\.)\b" + name + r"\b(?!\s*=[^=])", rest_of_workflow):
                misused.append(f"{os.path.basename(wdl)}: {name} is used instead of {hack}")
            if not re.search(r"\b" + hack + r"\b", rest_of_workflow):
                misused.append(f"{os.path.basename(wdl)}: {hack} is never used")

    assert num_hacks > 0, "no empty-string hacks found; has the WDL syntax changed?"
    assert not misused, f"inputs used without their empty-string hacks: {misused}"


def test_optional_file_inputs_have_empty_string_hacks():
    # Terra turns an unset File? input into "", which a task then fails to localize, eg blacklist_vcf in
    # MakeTrainingDataset
    missing = []
    for wdl in glob.glob(os.path.join(SCRIPTS_DIR, "*.wdl")):
        inputs, body = workflow_inputs_and_body(wdl)
        hacked = {name for _, name in re.findall(HACK_DECLARATION, body, re.M)}
        optional_files = re.findall(r"^\s*File\?\s+(\w+)", inputs, re.M)
        missing += [f"{os.path.basename(wdl)}: {name}" for name in optional_files if name not in hacked]

    assert not missing, f"optional File inputs without an empty-string hack: {missing}"


def task_command(wdl_path: str, task_name: str) -> str:
    with open(wdl_path) as file:
        wdl = file.read()
    task_start = wdl.index("task " + task_name + " {")
    command_start = wdl.index("command <<<", task_start) + len("command <<<")
    return wdl[command_start : wdl.index(">>>", command_start)]


def task_output_files(wdl_path: str, task_name: str) -> dict:
    """
    The file names of a task's file outputs, eg File? tumor_pileups = "tumor-pileups.table", by output name
    """
    with open(wdl_path) as file:
        wdl = file.read()
    task_start = wdl.index("task " + task_name + " {")
    output_start = wdl.index("output {", task_start)
    outputs = wdl[output_start : wdl.index("}", output_start)]
    return dict(re.findall(r'File\??\s+(\w+)\s*=\s*"([^"]+)"', outputs))


def task_output_globs(wdl_path: str, task_name: str) -> dict:
    """
    The glob patterns of a task's array outputs, eg Array[File] f1r2_counts = glob("f1r2-counts/*.tar.gz"), by output
    name
    """
    with open(wdl_path) as file:
        wdl = file.read()
    task_start = wdl.index("task " + task_name + " {")
    output_start = wdl.index("output {", task_start)
    outputs = wdl[output_start : wdl.index("}", output_start)]
    return dict(re.findall(r'Array\[File\]\s+(\w+)\s*=\s*glob\("([^"]+)"\)', outputs))


def fill_placeholders(command: str, inputs: dict) -> str:
    """
    Replace the WDL placeholders ~{name}, ~{name[index]}, ~{default="..." name}, ~{"prefix" + name}, ~{sep=" " name},
    ~{length(name)}, ~{if name then "..." else "..."} and ~{if length(name) > 0 then "..." else "..."}, as Cromwell
    would.  An undefined (None) input gives its default, or nothing, an array input given a separator its elements
    joined by the separator, an indexed array input its element, an array input's length its number of elements, and a
    Boolean input, or whether an array input is non-empty, in a conditional the string for its value.
    """

    def fill_conditional(match):
        array_name, name, if_true, if_false = match.groups()
        condition = bool(inputs[array_name]) if array_name is not None else inputs[name]
        return if_true if condition else if_false

    condition_pattern = r"(?:length\((\w+)\)\s*>\s*0|(\w+))"
    command = re.sub(
        r"~\{if\s+" + condition_pattern + r'\s+then\s+"([^"]*)"\s+else\s+"([^"]*)"\}', fill_conditional, command
    )
    command = re.sub(r"~\{length\((\w+)\)\}", lambda match: str(len(inputs[match.group(1)] or [])), command)

    def fill(match):
        _, separator, default, prefix, name, index = match.groups()
        value = inputs[name]
        if value is not None and index is not None:
            value = value[int(index)]
        if value is None:
            return default or ""
        if separator is not None:
            return separator.join(str(element) for element in value)
        return (prefix or "") + str(value)

    pattern = r'~\{(?:sep=(["\'])(.*?)\1\s+)?(?:default="([^"]*)"\s+)?(?:"([^"]*)"\s*\+\s*)?(\w+)(?:\[(\d+)\])?\}'
    return re.sub(pattern, fill, command)


def edit_dataset_arguments(new_source):
    command = fill_placeholders(
        task_command(EDIT_DATASET_WDL, "EditDataset"),
        {"train_tar": ["data.tar"], "new_source": new_source, "edit_type": "keep_everything", "extra_args": None},
    )
    words = shlex.split(command.replace("\\\n", " "))
    return edit_dataset.parse_arguments(words[words.index("edit_dataset") + 1 :])


def test_edit_dataset_command():
    arguments = edit_dataset_arguments(new_source=3)
    assert getattr(arguments, constants.TRAIN_TAR_NAME) == ["data.tar"]
    assert getattr(arguments, constants.SOURCE_NAME) == 3

    arguments = edit_dataset_arguments(new_source=None)
    assert getattr(arguments, constants.TRAIN_TAR_NAME) == ["data.tar"]
    assert getattr(arguments, constants.SOURCE_NAME) is None


def test_the_edit_and_merge_workflows_share_their_task():
    # the two copies of the task had drifted apart
    assert task_text(EDIT_DATASET_WDL, "EditDataset") == task_text(MERGE_DATASETS_WDL, "EditDataset")


def test_training_runs_one_process_per_gpu():
    # extra GPUs used to sit idle
    with open(TRAIN_ARTIFACT_MODEL_WDL) as file:
        assert re.search(r"gpuCount:\s*num_gpus\b", file.read())
    inputs = defaultdict(lambda: None, train_tar="data.tar", num_gpus=4)
    command = fill_placeholders(task_command(TRAIN_ARTIFACT_MODEL_WDL, "Train"), inputs)
    words = shlex.split(command.replace("\\\n", " "))
    launch = words[words.index("torchrun") : words.index("--" + constants.TRAIN_TAR_NAME) + 2]
    module = ["-m", "permutect.tools.train_artifact_model"]
    assert launch == ["torchrun", "--standalone", "--nproc_per_node=4"] + module + ["--train_tar", "data.tar"]


def task_text(wdl_path: str, task_name: str) -> str:
    with open(wdl_path) as file:
        wdl = file.read()
    task_start = wdl.index("task " + task_name + " {")
    next_task_start = wdl.find("\ntask ", task_start)
    return wdl[task_start : len(wdl) if next_task_start < 0 else next_task_start]


@pytest.mark.parametrize(
    "wdl_path, task_name, tool",
    [
        (PERMUTECT_WDL, "Preprocess", "preprocess_dataset"),
        (PERMUTECT_WDL, "PermutectFiltering", "filter_variants"),
    ],
)
def test_plain_text_data_are_normalized_by_a_process_per_cpu(wdl_path, task_name, tool):
    assert re.search(r"cpu:\s*num_cpus\b", task_text(wdl_path, task_name))
    command = fill_placeholders(task_command(wdl_path, task_name), defaultdict(lambda: None, num_cpus=4))
    words = shlex.split(command.replace("\\\n", " "))
    tool_words = words[words.index(tool) :]
    assert tool_words[tool_words.index("--" + constants.NUM_PROCESSES_NAME) + 1] == "4"


def test_permutect_filtering_gives_filter_variants_its_models():
    # the germline, read orientation and slippage models, the replication timing track and the regional default allele
    # frequencies, optional inputs named like the filter_variants arguments they become
    models = {constants.GERMLINE_MODEL_NAME: "germline.pt", constants.READ_ORIENTATION_MODEL_NAME: "orientation.pt"}
    models[constants.SLIPPAGE_MODEL_NAME] = "slippage.pt"
    models[constants.REPLICATION_TIMING_NAME] = "replication_timing.bedgraph.gz"
    models[constants.REGIONAL_DEFAULT_ALLELE_FREQUENCIES_NAME] = "regional.bed.gz"
    # and propose_variants' stats, to which filter_variants fits the overdispersion of sequencing errors
    models[constants.PROPOSAL_STATS_NAME] = "proposal.stats"
    command = fill_placeholders(task_command(PERMUTECT_WDL, "PermutectFiltering"), defaultdict(lambda: None, models))
    words = shlex.split(command.replace("\\\n", " "))
    tool_words = words[words.index("filter_variants") :]
    for name, path in models.items():
        assert tool_words[tool_words.index("--" + name) + 1] == path


def propose_variants_arguments(working_dir, metadata_server_token: str = None, **inputs) -> list[str]:
    """
    The arguments that the ProposeVariants task gives propose_variants, given inputs that override these defaults, with
    fakes of propose_variants, which also writes its environment to environment.txt, and of curl, which gets
    metadata_server_token from the GCP metadata server or, if it's None, finds no metadata server
    """
    defaults = {
        "tumor_reads": ["tumor.bam"],
        "normal_reads": [],
        "germline_resource": [],
        "blacklist_vcf": [],
        "common_variants_vcf": [],
        "truth_vcf": [],
        "truth_supplement_vcf": [],
        "force_call_vcf": [],
        "force_call_filtered_alleles": False,
        "reference": ["ref.fasta", "ref.fasta.fai"],
        "make_training_dataset": False,
        "run_ob_filter": False,
        "pileups_min_population_af": 0.01,
        "pileups_max_population_af": 0.99,
        "intervals": [],
        "scatter_count": 1,
        "scatter_index": 0,
    }
    command = fill_placeholders(
        task_command(PERMUTECT_WDL, "ProposeVariants"), defaultdict(lambda: None, defaults | inputs)
    )
    # curl's exit code when it can't resolve the host
    fake_curl = "#!/bin/bash\nexit 6\n"
    if metadata_server_token is not None:
        write_token = f"printf '%s' {shlex.quote(metadata_server_token)} > \"$2\""
        fake_curl = f'#!/bin/bash\nwhile [ $# -gt 0 ]; do [ "$1" = -o ] && {write_token}; shift; done\n'
    fake_tools = {
        "propose_variants": '#!/bin/bash\nprintf "%s\\n" "$@" > arguments.txt\nenv > environment.txt\n',
        "curl": fake_curl,
    }
    result = run_bash(command, working_dir, fake_tools)
    assert result.returncode == 0, result.stderr.decode()
    return (working_dir / "arguments.txt").read_text().split()


def argument_values(arguments: list[str], flag: str) -> list[str]:
    return [arguments[n + 1] for n, argument in enumerate(arguments) if argument == flag]


def test_propose_variants_calls_a_matched_normal_pair(tmp_path):
    arguments = propose_variants_arguments(
        tmp_path,
        tumor_reads=["tumor.bam", "tumor.bai"],
        normal_reads=["normal.bam", "normal.bai"],
        germline_resource=["gnomad.vcf.gz", "gnomad.vcf.gz.tbi"],
        common_variants_vcf=["common.vcf.gz", "common.vcf.gz.tbi"],
        truth_vcf=["truth.vcf", "truth.vcf.idx"],
        run_ob_filter=True,
        intervals=["targets.interval_list", "extra.bed"],
        scatter_count=20,
        scatter_index=3,
        propose_variants_extra_args="--initial-tumor-lod 4.0",
    )
    outputs = task_output_files(PERMUTECT_WDL, "ProposeVariants")
    expected = {
        "-R": ["ref.fasta"],
        "-I": ["tumor.bam", "normal.bam"],
        "--read-index": ["tumor.bai", "normal.bai"],
        "--normal-input": ["normal.bam"],
        "--germline-resource": ["gnomad.vcf.gz"],
        "--common-variants-for-pileup-summaries": ["common.vcf.gz"],
        "--pileup-summaries-max-population-af": ["0.99"],
        "--tumor-pileup-summaries": ["tumor-pileups.table"],
        "--normal-pileup-summaries": ["normal-pileups.table"],
        "--f1r2-tar-gz": [outputs["f1r2_counts"]],
        "--permutect-test-dataset": [outputs["dataset"]],
        "--permutect-test-truth": ["truth.vcf"],
        "-L": ["targets.interval_list", "extra.bed"],
        # evaluation masks are left out of the evaluation only, not out of calling
        "-XL": [],
        "--scatter-count": ["20"],
        "--scatter-index": ["3"],
        "-O": [outputs["unfiltered_vcf"]],
        "--initial-tumor-lod": ["4.0"],
        "--panel-of-normals": [],
        "--permutect-training-dataset": [],
        "--alleles": [],
    }
    for flag, values in expected.items():
        assert argument_values(arguments, flag) == values, flag
    assert "--force-call-filtered-alleles" not in arguments
    assert outputs["unfiltered_vcf_idx"] == outputs["unfiltered_vcf"] + ".tbi"
    assert task_output_globs(PERMUTECT_WDL, "ProposeVariants") == {
        "tumor_pileups": "tumor-pileups.table",
        "normal_pileups": "normal-pileups.table",
    }


def test_propose_variants_makes_a_training_dataset(tmp_path):
    arguments = propose_variants_arguments(
        tmp_path,
        tumor_reads=["sample.bam"],
        germline_resource=["gnomad.vcf.gz"],
        blacklist_vcf=["blacklist.vcf.gz"],
        truth_vcf=["truth.vcf"],
        make_training_dataset=True,
    )
    expected = {
        "-I": ["sample.bam"],
        "--panel-of-normals": ["blacklist.vcf.gz"],
        "--permutect-training-dataset": [task_output_files(PERMUTECT_WDL, "ProposeVariants")["dataset"]],
        "--permutect-training-truth": ["truth.vcf"],
        "--permutect-training-truth-supplement": [],
        "--permutect-training-truth-confident-regions": [],
        "--read-index": [],
        "--normal-input": [],
        "--common-variants-for-pileup-summaries": [],
        "--f1r2-tar-gz": [],
        "--permutect-test-dataset": [],
        "--permutect-test-truth": [],
        # the whole genome, in one scatter
        "-L": [],
        "-XL": [],
        "--scatter-count": ["1"],
        "--scatter-index": ["0"],
    }
    for flag, values in expected.items():
        assert argument_values(arguments, flag) == values, flag


def test_propose_variants_supplements_the_training_truth(tmp_path):
    arguments = propose_variants_arguments(
        tmp_path,
        truth_vcf=["truth.vcf.gz", "truth.vcf.gz.tbi"],
        truth_supplement_vcf=["supplement.vcf.gz", "supplement.vcf.gz.tbi"],
        make_training_dataset=True,
    )
    assert argument_values(arguments, "--permutect-training-truth") == ["truth.vcf.gz"]
    assert argument_values(arguments, "--permutect-training-truth-supplement") == ["supplement.vcf.gz"]


def test_propose_variants_takes_the_training_truths_confident_regions(tmp_path):
    arguments = propose_variants_arguments(
        tmp_path,
        truth_vcf=["truth.vcf.gz", "truth.vcf.gz.tbi"],
        truth_confident_regions="confident.bed",
        make_training_dataset=True,
    )
    assert argument_values(arguments, "--permutect-training-truth-confident-regions") == ["confident.bed"]


@pytest.mark.parametrize("filtered_too", [True, False])
def test_propose_variants_force_calls_the_given_alleles(tmp_path, filtered_too):
    arguments = propose_variants_arguments(
        tmp_path, force_call_vcf=["alleles.vcf.gz", "alleles.vcf.gz.tbi"], force_call_filtered_alleles=filtered_too
    )
    assert argument_values(arguments, "--alleles") == ["alleles.vcf.gz"]
    assert ("--force-call-filtered-alleles" in arguments) == filtered_too


def test_propose_variants_gives_read_indices_only_if_every_sample_has_one(tmp_path):
    arguments = propose_variants_arguments(
        tmp_path, tumor_reads=["tumor.bam", "tumor.bai"], normal_reads=["normal.bam"]
    )
    assert argument_values(arguments, "-I") == ["tumor.bam", "normal.bam"]
    assert argument_values(arguments, "--read-index") == []


def test_propose_variants_reads_buckets_with_the_metadata_servers_token(tmp_path):
    token = '{"access_token":"ya29.token","expires_in":3599,"token_type":"Bearer"}'
    propose_variants_arguments(tmp_path, metadata_server_token=token, gcs_project_for_requester_pays="billing-project")
    lines = (tmp_path / "environment.txt").read_text().splitlines()
    environment = dict(line.split("=", 1) for line in lines if "=" in line)
    assert (tmp_path / "token.json").read_text() == token
    assert os.path.samefile(environment["HTS_AUTH_LOCATION"], tmp_path / "token.json")
    assert environment["GCS_OAUTH_TOKEN"] == "ya29.token"
    assert environment["GCS_REQUESTER_PAYS_PROJECT"] == "billing-project"


def compare_command(working_dir) -> str:
    """
    The shell command of the Compare task, with its inputs replaced by small VCFs written to working_dir: each a list
    of (position, ref, alt) on contig 20
    """
    # permutect_fp has no records, which must not stop the task under set -e
    records = {
        "permutect_ffn": [(1, "A", "T"), (2, "A", "T"), (5, "A", "T")],
        "other_ffn": [(1, "A", "T"), (2, "A", "G"), (3, "A", "T")],
        "permutect_fp": [],
        "other_fp": [(n, "A", "T") for n in range(1, 5)],
    }
    inputs = {}
    header = ["##fileformat=VCFv4.2", "##contig=<ID=20,length=1000>", "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO"]
    for name, variants in records.items():
        inputs[name] = str(working_dir / (name + ".vcf"))
        lines = header + [f"20\t{position}\t.\t{ref}\t{alt}\t.\t.\t." for position, ref, alt in variants]
        (working_dir / (name + ".vcf")).write_text("\n".join(lines) + "\n")
    for name in ("permutect_summary", "other_summary"):
        inputs[name] = str(working_dir / (name + ".txt"))
        (working_dir / (name + ".txt")).write_text(name + "\n")

    return fill_placeholders(task_command(COMPARE_WDL, "Compare"), inputs)


def run_bash(command: str, working_dir, fake_tools: dict = None) -> subprocess.CompletedProcess:
    # run a shell command in working_dir, with the given fake tools, each a name and a script, first on the PATH
    bin_dir = working_dir / "bin"
    for name, script in (fake_tools or {}).items():
        bin_dir.mkdir(exist_ok=True)
        (bin_dir / name).write_text(script)
        (bin_dir / name).chmod(0o755)
    env = dict(os.environ, PATH=str(bin_dir) + os.pathsep + os.environ["PATH"])
    return subprocess.run(["bash", "-c", command], cwd=working_dir, env=env, capture_output=True)


@pytest.mark.skipif(shutil.which("bcftools") is None, reason="needs bcftools")
def test_compare_summary_has_labeled_counts(tmp_path):
    result = run_bash(compare_command(tmp_path), tmp_path)
    assert result.returncode == 0, result.stderr.decode()

    summary = (tmp_path / "summary.txt").read_text()
    # A record is created or fixed by Permutect if the other VCF has no record with its position and alleles: 20:2 A>T
    # and 20:5 A>T of Permutect's FFNs, and 20:2 A>G and 20:3 A>T of the other's
    expected = {
        "Permutect FFN count": 3,
        "Other tool FFN count": 3,
        "Permutect FP count": 0,
        "Other tool FP count": 4,
        "Permutect created FFN count": 2,
        "Permutect fixed FFN count": 2,
        "Permutect created FP count": 0,
        "Permutect fixed FP count": 4,
    }
    for label, count in expected.items():
        match = re.search(re.escape(label) + r":\s*(\d+)", summary)
        assert match is not None, f"'{label}' missing from summary:\n{summary}"
        assert int(match.group(1)) == count
    output_files = task_output_files(COMPARE_WDL, "Compare")
    for name, path in output_files.items():
        if name.endswith("_idx"):
            assert path == output_files[name.removesuffix("_idx")] + ".tbi"
        assert (tmp_path / path).exists(), path


def test_compare_fails_when_bcftools_fails(tmp_path):
    result = run_bash(compare_command(tmp_path), tmp_path, {"bcftools": "#!/bin/bash\nexit 1\n"})
    assert result.returncode != 0
    assert not (tmp_path / "summary.txt").exists()


def test_concatenate_sorts_by_heading_and_creates_no_stray_files(tmp_path):
    # a comment written with $ instead of # made touch create files named $, first, column, etc.
    inputs = []
    for heading in ("zebra", "Apple"):
        path = tmp_path / (heading + ".txt")
        path.write_text(heading + " heading\nbody of " + heading + "\n")
        inputs.append(str(path))
    command = task_command(CONCATENATE_WDL, "concatenate").replace("~{sep=' ' inputs}", " ".join(inputs))

    result = run_bash(command, tmp_path)
    assert result.returncode == 0, result.stderr.decode()
    assert {path.name for path in tmp_path.iterdir()} == {"zebra.txt", "Apple.txt", "TMP", "result.txt"}
    assert (tmp_path / "result.txt").read_text() == "Apple heading\nbody of Apple\n\nzebra heading\nbody of zebra\n\n"


def fake_tool(exit_code: int = 0) -> str:
    # a stand-in that records its name in calls.txt, writes a partial VCF to stdout, and exits with exit_code
    return f'#!/bin/bash\necho "$(basename "$0")" >> calls.txt\necho "##fileformat=VCFv4.2"\nexit {exit_code}\n'


def run_with_fake_tools(working_dir, command: str, fake_tools: dict) -> tuple[bool, list[str]]:
    """
    Run a task's command with the given fake tools on the PATH.
    Returns whether the command succeeded and the names of the fake tools it called, in order.
    """
    result = run_bash(command, working_dir, fake_tools)
    calls_file = working_dir / "calls.txt"
    calls = calls_file.read_text().split() if calls_file.exists() else []
    return result.returncode == 0, calls


@pytest.mark.parametrize("bcftools_exit_code, expected_calls", [(0, ["bcftools"]), (255, ["bcftools"])])
def test_split_multiallelics_stops_when_bcftools_fails(tmp_path, bcftools_exit_code, expected_calls):
    # eg bcftools norm exits with 255 at a malformed record after writing part of its output
    command = fill_placeholders(task_command(PERMUTECT_WDL, "SplitMultiallelics"), {"input_vcf": "input.vcf"})
    fake_tools = {"bcftools": fake_tool(bcftools_exit_code)}
    succeeded, calls = run_with_fake_tools(tmp_path, command, fake_tools)
    assert succeeded == (bcftools_exit_code == 0)
    assert calls == expected_calls


@pytest.mark.skipif(shutil.which("bcftools") is None, reason="needs bcftools")
def test_split_multiallelics_keeps_the_positions_and_alleles_of_the_datasets(tmp_path):
    # filter_variants finds each split record's datum by its position and its alleles trimmed on the right, and
    # propose_variants' datum of each alt allele has the position and alleles of its record.  So splitting mustn't
    # left-align, as bcftools norm with the reference did to the deletions that #387 didn't left-align, which then
    # passed without a posterior (BG-23).  Here the first record deletes a T from the run of Ts at 100-110.
    reference = list(("ACG" * 100)[:300])
    reference[99:110] = "T" * 11
    (tmp_path / "ref.fasta").write_text(">chr1\n" + "".join(reference) + "\n")
    (tmp_path / "ref.fasta.fai").write_text("chr1\t300\t6\t300\t301\n")
    records = [(105, "TT", "T"), (200, "CGA", "C,TGA")]
    lines = ["##fileformat=VCFv4.2", "##contig=<ID=chr1,length=300>", "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO"]
    lines += [f"chr1\t{position}\t.\t{ref}\t{alts}\t.\t.\t." for position, ref, alts in records]
    (tmp_path / "input.vcf").write_text("\n".join(lines) + "\n")
    inputs = {"input_vcf": "input.vcf", "reference": ["ref.fasta", "ref.fasta.fai"]}
    command = fill_placeholders(task_command(PERMUTECT_WDL, "SplitMultiallelics"), inputs)
    result = run_bash(command, tmp_path)
    assert result.returncode == 0, result.stderr.decode()

    split = [(v.POS, allele_key(v.REF, v.ALT[0])) for v in cyvcf2.VCF(str(tmp_path / "output.vcf"))]
    datum_keys = [(position, allele_key(ref, alt)) for position, ref, alts in records for alt in alts.split(",")]
    assert split == datum_keys


def merge_proposals_tool() -> str:
    # merge_proposals, run by this Python, so that it is this checkout's whether or not its console script is installed
    return f'#!/bin/sh\nexec "{sys.executable}" -m permutect.tools.merge_proposals "$@"\n'


def write_bgzipped_vcf(path, records: list[tuple[str, int]]) -> str:
    """a bgzipped VCF of SNVs at the given contigs and positions"""
    lines = ["##fileformat=VCFv4.2", "##contig=<ID=chr1,length=1000>", "##contig=<ID=chr2,length=1000>"]
    lines += ["#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO"]
    lines += [f"{contig}\t{position}\t.\tA\tC\t.\t.\t." for contig, position in records]
    plain = str(path).removesuffix(".gz")
    with open(plain, "w") as file:
        file.write("\n".join(lines) + "\n")
    pysam.tabix_compress(plain, str(path), force=True)
    return str(path)


def test_merging_proposals(tmp_path):
    # the scatters' VCFs are concatenated in order, bgzipped and indexed, their stats summed, including counts of
    # callable sites, which over a genome's scatters exceed a 32-bit integer, and statistics that only some scatters
    # have, and their tables of pileups concatenated in order, under the first table's header
    vcf_records = [[("chr1", 100), ("chr1", 200)], [], [("chr2", 50)]]
    input_vcfs = [
        write_bgzipped_vcf(tmp_path / f"scatter-{n}.vcf.gz", records) for n, records in enumerate(vcf_records)
    ]
    stats, tumor_pileups = [], []
    scatter_stats = [
        [("callable", "2000000000"), ("seq_error_bases", "100"), ("seq_error_points:C>A:-30:0", "5")],
        [("callable", "1000000001"), ("seq_error_bases", "150"), ("seq_error_points:T>G:-40:1", "2")],
        [("callable", "0"), ("seq_error_error_sum", "0.25"), ("seq_error_points:C>A:-30:0", "3")],
    ]
    for n, rows in enumerate(scatter_stats):
        (tmp_path / f"scatter-{n}.stats").write_text("statistic\tvalue\n" + "".join(f"{s}\t{v}\n" for s, v in rows))
        stats.append(f"scatter-{n}.stats")
    header = "#<METADATA>SAMPLE=tumor\ncontig\tposition\tref_count\talt_count\tother_alt_count\tallele_frequency\n"
    rows = [["chr1\t100\t10\t0\t0\t0.1\n", "chr1\t200\t12\t1\t0\t0.2\n"], [], ["chr2\t50\t9\t0\t0\t0.3\n"]]
    for n, scatter_rows in enumerate(rows):
        (tmp_path / f"tumor-pileups-{n}.table").write_text(header + "".join(scatter_rows))
        tumor_pileups.append(f"tumor-pileups-{n}.table")
    inputs = {"input_vcfs": input_vcfs, "stats": stats, "tumor_pileups": tumor_pileups, "normal_pileups": []}
    command = fill_placeholders(task_command(PERMUTECT_WDL, "MergeProposals"), defaultdict(lambda: None, inputs))
    result = run_bash(command, tmp_path, {"merge_proposals": merge_proposals_tool()})
    assert result.returncode == 0, result.stderr.decode()
    outputs = task_output_files(PERMUTECT_WDL, "MergeProposals")
    merged_vcf = cyvcf2.VCF(str(tmp_path / outputs["merged_vcf"]))
    assert [(v.CHROM, v.POS) for v in merged_vcf] == [record for records in vcf_records for record in records]
    assert outputs["merged_vcf_idx"] == outputs["merged_vcf"] + ".tbi"
    assert (tmp_path / outputs["merged_vcf_idx"]).exists()
    # in the order in which they first appear
    merged_stats = [("callable", "3000000001"), ("seq_error_bases", "250"), ("seq_error_points:C>A:-30:0", "8")]
    merged_stats += [("seq_error_points:T>G:-40:1", "2"), ("seq_error_error_sum", "0.25")]
    expected_stats = "statistic\tvalue\n" + "".join(f"{s}\t{v}\n" for s, v in merged_stats)
    assert (tmp_path / outputs["merged_stats"]).read_text() == expected_stats
    merged_rows = "".join(row for scatter_rows in rows for row in scatter_rows)
    assert (tmp_path / outputs["merged_tumor_pileups"]).read_text() == header + merged_rows
    assert not (tmp_path / outputs["merged_normal_pileups"]).exists()


@pytest.mark.parametrize(
    "failing_tool, expected_calls",
    [
        (None, ["pre_permutect_filtering", "filter_variants", "tar"]),
        ("pre_permutect_filtering", ["pre_permutect_filtering"]),
        ("filter_variants", ["pre_permutect_filtering", "filter_variants"]),
    ],
)
def test_permutect_filtering_stops_when_a_tool_fails(tmp_path, failing_tool, expected_calls):
    inputs = {
        "proposal_stats": "mutect.stats",
        "proposed_vcf": "mutect2.vcf",
        "reference": ["ref.fasta", "ref.fasta.fai"],
        "hairpin_filter": False,
        "test_dataset": "test.dataset",
        "artifact_model": "model.pt",
        "contigs_table": "contigs.table",
        "batch_size": 64,
        "num_dataloader_workers": 2,
        "num_cpus": 2,
        "num_spectrum_iterations": None,
        "spectrum_learning_rate": None,
        "spectrum_batch_size": None,
        "germline_model": None,
        "read_orientation_model": None,
        "slippage_model": None,
        "replication_timing": None,
        "regional_default_allele_frequencies": None,
        "permutect_filtering_extra_args": None,
        "truth_vcf": [],
        "evaluation_intervals": [],
        "evaluation_masks": None,
        "split_mnvs": False,
        "concordance_header": None,
    }
    command = fill_placeholders(task_command(PERMUTECT_WDL, "PermutectFiltering"), inputs)
    tools = ("pre_permutect_filtering", "filter_variants", "tar", "bcftools", "concordance")
    fake_tools = {tool: fake_tool(1 if tool == failing_tool else 0) for tool in tools}
    succeeded, calls = run_with_fake_tools(tmp_path, command, fake_tools)
    assert succeeded == (failing_tool is None)
    assert calls == expected_calls


@pytest.mark.parametrize("split_mnvs", [True, False])
@pytest.mark.parametrize("intervals", [[], ["targets.interval_list", "extra.bed"]])
def test_permutect_filtering_evaluates_the_calls_with_a_truth_vcf(tmp_path, split_mnvs, intervals):
    # With a truth VCF, concordance evaluates the filtered VCF, with each MNV split into SNVs if split_mnvs, on the union
    # of the evaluation intervals less the evaluation masks, counting only the records within them, and the summary gets
    # the header line
    inputs = defaultdict(
        lambda: None,
        {
            "proposal_stats": "proposal.stats",
            "proposed_vcf": "proposed.vcf",
            "reference": ["ref.fasta", "ref.fasta.fai"],
            "hairpin_filter": False,
            "batch_size": 64,
            "num_dataloader_workers": 0,
            "num_cpus": 2,
            "truth_vcf": ["truth.vcf.gz", "truth.vcf.gz.tbi"],
            "evaluation_intervals": intervals,
            "evaluation_masks": "masks.bed",
            "split_mnvs": str(split_mnvs).lower(),
            "concordance_header": "WES_IL_TN_1",
        },
    )
    command = fill_placeholders(task_command(PERMUTECT_WDL, "PermutectFiltering"), inputs)
    recorder = '#!/bin/bash\necho "$(basename "$0") $*" >> calls.txt\n'
    # a fake concordance that also writes its summary
    fake_concordance = recorder + 'while [ $# -gt 0 ]; do [ "$1" = -summary ] && echo "type TP" > "$2"; shift; done\n'
    tools = {tool: recorder for tool in ("pre_permutect_filtering", "filter_variants", "tar", "bcftools")}
    result = run_bash(command, tmp_path, tools | {"concordance": fake_concordance})
    assert result.returncode == 0, result.stderr.decode()
    calls = (tmp_path / "calls.txt").read_text().splitlines()

    # filter_variants takes the genomic span from the stats, and left-aligns and trims the calls after filtering, which
    # needs propose_variants' representation, then bgzips and indexes them
    filtering = next(call.split() for call in calls if call.startswith("filter_variants "))
    assert filtering[filtering.index("--proposal_stats") + 1] == "proposal.stats"
    assert "--genomic_span" not in filtering
    assert filtering[filtering.index("--reference") + 1] == "ref.fasta"
    assert filtering[filtering.index("--output") + 1] == "permutect-filtered.vcf.gz"
    split_command = "bcftools norm --no-version -m -any --atomize permutect-filtered.vcf.gz -Oz -o mnvs-split.vcf.gz"
    assert (split_command in calls) == split_mnvs
    words = next(call.split() for call in calls if call.startswith("concordance "))
    assert words[words.index("-truth") + 1] == "truth.vcf.gz"
    evaluated = "mnvs-split.vcf.gz" if split_mnvs else "permutect-filtered.vcf.gz"
    assert words[words.index("-eval") + 1] == evaluated
    assert [words[n + 1] for n, word in enumerate(words) if word == "-L"] == intervals
    assert words[words.index("-XL") + 1] == "masks.bed"
    assert "--contained-only" in words
    output_files = task_output_files(PERMUTECT_WDL, "PermutectFiltering")
    assert words[words.index("--status-vcfs") + 1] == os.path.dirname(output_files["tp"])
    assert (tmp_path / output_files["concordance_summary"]).read_text() == "WES_IL_TN_1\ntype TP\n"


@pytest.mark.parametrize("with_pileups", [True, False])
@pytest.mark.parametrize("num_scatters_with_f1r2_counts", [2, 0])
def test_archive_and_extract_proposals(tmp_path, with_pileups, num_scatters_with_f1r2_counts):
    # propose_variants outputs with distinct contents, named as propose_variants names them
    proposals_dir, archive_dir, extract_dir = tmp_path / "proposals", tmp_path / "archive", tmp_path / "extract"
    for directory in (proposals_dir, archive_dir, extract_dir):
        directory.mkdir()
    proposal_file_names = {
        "test_dataset": "test-dataset.txt",
        "proposed_vcf": "merged.vcf.gz",
        "proposed_vcf_idx": "merged.vcf.gz.tbi",
        "contigs_table": "contigs.table",
        "proposal_stats": "merged.stats",
        "tumor_pileups": "tumor-pileups.tsv",
        "normal_pileups": "normal-pileups.tsv",
    }
    proposals = {}
    for name, file_name in proposal_file_names.items():
        if with_pileups or not name.endswith("pileups"):
            (proposals_dir / file_name).write_text(f"contents of {name}\n")
            proposals[name] = str(proposals_dir / file_name)
        else:
            proposals[name] = None
    # the F1R2 counts of the scatters, which have the same name in each scatter's directory
    f1r2_counts = []
    for n in range(num_scatters_with_f1r2_counts):
        (proposals_dir / f"scatter-{n}").mkdir()
        (proposals_dir / f"scatter-{n}" / "f1r2.tar.gz").write_text(f"F1R2 counts of scatter {n}\n")
        f1r2_counts.append(str(proposals_dir / f"scatter-{n}" / "f1r2.tar.gz"))

    archive_inputs = proposals | {"f1r2_counts": f1r2_counts}
    archive_command = fill_placeholders(task_command(PERMUTECT_WDL, "ArchiveProposals"), archive_inputs)
    result = run_bash(archive_command, archive_dir)
    assert result.returncode == 0, result.stderr.decode()
    archive = archive_dir / task_output_files(PERMUTECT_WDL, "ArchiveProposals")["proposals"]

    # an uncompressed archive of the files themselves, not of links to them
    with tarfile.open(archive, mode="r:") as tar:
        assert all(member.isfile() or member.isdir() for member in tar.getmembers())

    extract_command = fill_placeholders(task_command(PERMUTECT_WDL, "ExtractProposals"), {"cached_proposals": archive})
    result = run_bash(extract_command, extract_dir)
    assert result.returncode == 0, result.stderr.decode()

    # each archived propose_variants output is extracted as the ExtractProposals output of the same name
    extracted_file_names = task_output_files(PERMUTECT_WDL, "ExtractProposals")
    assert extracted_file_names.keys() == proposals.keys()
    for name, file_name in extracted_file_names.items():
        extracted = extract_dir / file_name
        if proposals[name] is None:
            assert not extracted.exists()
        else:
            assert extracted.read_text() == f"contents of {name}\n"

    # GATK finds the VCF index by its name
    assert extracted_file_names["proposed_vcf_idx"] == extracted_file_names["proposed_vcf"] + ".tbi"

    # the F1R2 counts of every scatter, in order, are extracted as the ExtractProposals array output of the same name
    f1r2_glob = task_output_globs(PERMUTECT_WDL, "ExtractProposals")["f1r2_counts"]
    extracted_f1r2_counts = sorted(glob.glob(str(extract_dir / f1r2_glob)))
    expected_contents = [f"F1R2 counts of scatter {n}\n" for n in range(num_scatters_with_f1r2_counts)]
    assert [open(path).read() for path in extracted_f1r2_counts] == expected_contents


@pytest.mark.parametrize("germline_model", ["germline-model.pt", None])
def test_learn_read_orientation_model_command(tmp_path, germline_model):
    # the arguments that the task gives learn_read_orientation_model, which writes the task's output, with segment_pileups'
    # germline model if there is one
    inputs = {"f1r2_counts": ["scatter-0/f1r2.tar.gz", "scatter-1/f1r2.tar.gz"], "germline_model": germline_model}
    command = fill_placeholders(task_command(PERMUTECT_WDL, "LearnReadOrientationModel"), inputs)
    fake_tool = '#!/bin/bash\nprintf "%s\\n" "$@" > arguments.txt\n'
    result = run_bash(command, tmp_path, {"learn_read_orientation_model": fake_tool})
    assert result.returncode == 0, result.stderr.decode()

    arguments = learn_read_orientation_model.parse_arguments((tmp_path / "arguments.txt").read_text().split())
    assert getattr(arguments, constants.INPUT_NAME) == inputs["f1r2_counts"]
    assert getattr(arguments, constants.GERMLINE_MODEL_NAME) == germline_model
    assert task_output_files(PERMUTECT_WDL, "LearnReadOrientationModel") == {
        "read_orientation_model": getattr(arguments, constants.OUTPUT_NAME)
    }


@pytest.mark.parametrize("with_normal", [True, False])
def test_segment_pileups_command(tmp_path, with_normal):
    # the arguments that the task gives segment_pileups, which writes each of the task's outputs
    inputs = {"tumor_pileups": "tumor.tsv", "normal_pileups": "normal.tsv" if with_normal else None}
    inputs["segment_pileups_extra_args"] = "--num_contamination_iterations 3"
    command = fill_placeholders(task_command(PERMUTECT_WDL, "SegmentPileups"), inputs)
    fake_segment_pileups = '#!/bin/bash\nprintf "%s\\n" "$@" > arguments.txt\n'
    result = run_bash(command, tmp_path, {"segment_pileups": fake_segment_pileups})
    assert result.returncode == 0, result.stderr.decode()

    arguments = segment_pileups.parse_arguments((tmp_path / "arguments.txt").read_text().split())
    assert getattr(arguments, constants.INPUT_NAME) == "tumor.tsv"
    assert getattr(arguments, constants.NORMAL_INPUT_NAME) == inputs["normal_pileups"]
    assert getattr(arguments, constants.NUM_CONTAMINATION_ITERATIONS_NAME) == 3
    output_arguments = {
        "germline_model": constants.GERMLINE_MODEL_NAME,
        "tumor_segments": constants.OUTPUT_NAME,
        "tumor_segments_plot": constants.PLOT_NAME,
        "normal_segments": constants.NORMAL_OUTPUT_NAME,
        "normal_segments_plot": constants.NORMAL_PLOT_NAME,
        "contamination_table": constants.CONTAMINATION_TABLE_NAME,
    }
    output_files = task_output_files(PERMUTECT_WDL, "SegmentPileups")
    assert output_files.keys() == output_arguments.keys()
    for output, argument in output_arguments.items():
        expected = None if output.startswith("normal") and not with_normal else output_files[output]
        assert getattr(arguments, argument) == expected


@pytest.mark.parametrize("with_optional_inputs", [True, False])
def test_collect_str_slippage_counts_command(tmp_path, with_optional_inputs):
    # the arguments that the task gives collect_str_slippage_counts, which writes the task's output, and the optional
    # ones only if given, off Google Cloud, where curl finds no metadata server
    inputs = {
        "reads": ["gs://bucket/normal.bam"],
        "reference": ["ref.fasta", "ref.fasta.fai"],
    }
    optional_inputs = {
        "intervals": "chr20.interval_list",
        "germline_resource": "gnomad.vcf.gz",
        "extra_args": "--min-repeat-length 8",
    }
    inputs |= {name: value if with_optional_inputs else None for name, value in optional_inputs.items()}
    command = fill_placeholders(task_command(LEARN_SLIPPAGE_MODEL_WDL, "CollectSTRSlippageCounts"), inputs)
    fake_tool = '#!/bin/bash\nprintf "%s\\n" "$@" > arguments.txt\n'
    result = run_bash(command, tmp_path, {"collect_str_slippage_counts": fake_tool, "curl": "#!/bin/bash\nexit 6\n"})
    assert result.returncode == 0, result.stderr.decode()

    arguments = (tmp_path / "arguments.txt").read_text().split()

    def value(flag):
        return arguments[arguments.index(flag) + 1] if flag in arguments else None

    assert (value("-I"), value("-R")) == ("gs://bucket/normal.bam", "ref.fasta")
    assert "--read-index" not in arguments
    assert value("-O") == task_output_files(LEARN_SLIPPAGE_MODEL_WDL, "CollectSTRSlippageCounts")["slippage_counts"]
    assert value("-L") == inputs["intervals"]
    assert value("--germline-resource") == inputs["germline_resource"]
    assert value("--min-repeat-length") == ("8" if with_optional_inputs else None)


@pytest.mark.parametrize("with_optional_inputs", [True, False])
def test_learn_slippage_model_command(tmp_path, with_optional_inputs):
    # the arguments that the task gives learn_slippage_model, which writes the task's model, and its printed output,
    # which the task keeps as its log
    inputs = {"slippage_counts": "counts.table", "extra_args": "--min_depth 20"}
    optional_inputs = {"germline_model": "germline-model.pt", "easy_str_regions": "hg38.easy_str_regions.bed.gz"}
    inputs |= {name: value if with_optional_inputs else None for name, value in optional_inputs.items()}
    command = fill_placeholders(task_command(LEARN_SLIPPAGE_MODEL_WDL, "FitSlippageModel"), inputs)
    fake_tool = '#!/bin/bash\nprintf "%s\\n" "$@" > arguments.txt\necho "slip rates"\n'
    result = run_bash(command, tmp_path, {"learn_slippage_model": fake_tool})
    assert result.returncode == 0, result.stderr.decode()

    arguments = learn_slippage_model.parse_arguments((tmp_path / "arguments.txt").read_text().split())
    assert getattr(arguments, constants.INPUT_NAME) == "counts.table"
    assert getattr(arguments, constants.GERMLINE_MODEL_NAME) == inputs["germline_model"]
    assert getattr(arguments, constants.EASY_STR_REGIONS_NAME) == inputs["easy_str_regions"]
    assert getattr(arguments, constants.MIN_DEPTH_NAME) == 20
    output_files = task_output_files(LEARN_SLIPPAGE_MODEL_WDL, "FitSlippageModel")
    assert output_files["slippage_model"] == getattr(arguments, constants.OUTPUT_NAME)
    assert (tmp_path / output_files["fit_log"]).read_text() == "slip rates\n"


def test_learn_slippage_model_task_fails_when_the_tool_fails(tmp_path):
    # despite the tee that keeps the log
    inputs = {"slippage_counts": "counts.table", "germline_model": None, "easy_str_regions": None, "extra_args": None}
    command = fill_placeholders(task_command(LEARN_SLIPPAGE_MODEL_WDL, "FitSlippageModel"), inputs)
    succeeded, calls = run_with_fake_tools(tmp_path, command, {"learn_slippage_model": fake_tool(1)})
    assert not succeeded and calls == ["learn_slippage_model"]
