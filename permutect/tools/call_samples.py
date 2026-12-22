"""
call_samples: Permutect's tumor-only calling of many samples on one machine.

For each sample of a sample list, it runs what scripts/permutect.wdl runs for a tumor-only run with one scatter, with
the same commands and arguments, so that the calls are the same: propose_variants; bcftools to merge its one scatter and
to split multiallelic records; segment_pileups; learn_read_orientation_model if asked; pre_permutect_filtering and
filter_variants; bcftools to normalize and index the calls; and concordance if the sample has a truth VCF.
scripts/permutect_cohort.wdl runs it on each of its machines, on a chunk of the sample list, with the reference and the
resources localized once for all of the chunk's samples, which saves the start-up of a machine per task per sample.

- The reads are streamed by htslib (--reads_mode stream), downloaded whole first (download), or downloaded only where the
  intervals need them (slices: a CRAM's containers within SLICE_PADDING bases of the intervals, as
  permutect.utils.cram_slices describes, and a BAM whole), the next sample's download overlapping this sample's calling.
- Several samples may run at once (--samples_at_once), each with its share of the CPUs.
- With --checkpoint_dir, each finished sample's outputs and then a .done marker go there at once, and a sample that has
  a marker is skipped, so that a rerun after a preemption resumes where the last run stopped.
- A failing sample is tried again, then recorded as failed in the status table, and the other samples go on.
- The log names samples only by their ordinal in the sample list, never by their ID or their files, so that it can be
  shared when the IDs are private.  Each sample's own log, beside its outputs, has its tools' messages and commands.
"""

import argparse
import csv
import dataclasses
import http.client
import json
import os
import queue
import re
import shlex
import shutil
import subprocess
import sys
import threading
import time
import traceback
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from dataclasses import field
from functools import partial

from permutect.utils import cram_slices

# the sample list: a tab-separated table with a header line naming its columns, in any order
SAMPLE_ID_COLUMN = "sample_id"
READS_COLUMN = "reads"
READS_INDEX_COLUMN = "reads_index"
TRUTH_VCF_COLUMN = "truth_vcf"
REQUIRED_COLUMNS = (SAMPLE_ID_COLUMN, READS_COLUMN)
# A sample's ID names its directory of outputs under --checkpoint_dir
SAMPLE_ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")

STREAM, DOWNLOAD, SLICES = "stream", "download", "slices"
# slices mode keeps a CRAM's containers within this many bases of the intervals, more than propose_variants'
# --assembly-region-padding (100 by default): it reads the reads overlapping the intervals padded by that much
SLICE_PADDING = 1000
SLICE_REQUESTS_AT_ONCE = 8
# the size of the pieces in which a byte range is read and written
CHUNK_BYTES = 8 << 20

# The files that each finished sample keeps, in its directory under --checkpoint_dir or, prefixed by its ordinal, eg
# 000012.permutect-filtered.vcf.gz, in --output_dir.  Cromwell's glob outputs gather files into one directory, where files
# of the same name would collide.
OUTPUT_VCF = "permutect-filtered.vcf.gz"
# filter_variants' VCF, which bcftools normalizes into OUTPUT_VCF
FILTERED_VCF = "permutect-filtered.vcf"
OUTPUT_VCF_INDEX = OUTPUT_VCF + ".tbi"
CONTAMINATION_TABLE = "contamination.table"
TUMOR_SEGMENTS = "tumor.segments.table"
PROPOSAL_STATS = "proposal.stats"
CONCORDANCE_SUMMARY = "concordance-summary.txt"
SAMPLE_LOG = "sample.log"
# a failed sample's log, in its directory under --checkpoint_dir, without a marker, and in --output_dir
FAILED_LOG = "failed-sample.log"
# a sample's marker under --checkpoint_dir, written after its outputs: JSON of its status row
DONE_MARKER = ".done"

DONE, DONE_EARLIER, FAILED = "done", "done_earlier", "failed"
STATUS_COLUMNS = (
    "ordinal",
    SAMPLE_ID_COLUMN,
    "status",
    "attempts",
    "failed_step",
    "download_seconds",
    "propose_variants_seconds",
    "total_seconds",
)

# propose_variants' population allele frequencies for the pileups at common variants, as in permutect.wdl
PILEUPS_MIN_POPULATION_AF = 0.01
PILEUPS_MAX_POPULATION_AF = 0.99

METADATA_TOKEN_URL = "http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token"
GCS = "https://storage.googleapis.com"
# a cached access token is used until it has this long left
TOKEN_MARGIN_SECONDS = 300
# how often the stream mode's token file for htslib is refreshed
TOKEN_REFRESH_SECONDS = 60
MEMORY_POLL_SECONDS = 5


@dataclass
class Sample:
    # the sample's position in the whole sample list, from 1
    ordinal: int
    sample_id: str
    reads: str
    reads_index: str | None = None
    truth_vcf: str | None = None

    @property
    def label(self) -> str:
        # what the log calls the sample
        return f"sample {self.ordinal}"


@dataclass
class Status:
    sample: Sample
    status: str
    attempts: int = 0
    failed_step: str = ""
    seconds: dict = field(default_factory=dict)

    def row(self) -> dict:
        return {
            "ordinal": self.sample.ordinal,
            SAMPLE_ID_COLUMN: self.sample.sample_id,
            "status": self.status,
            "attempts": self.attempts,
            "failed_step": self.failed_step,
            "download_seconds": round(self.seconds.get("download", 0.0), 1),
            "propose_variants_seconds": round(self.seconds.get("propose_variants", 0.0), 1),
            "total_seconds": round(sum(self.seconds.values()), 1),
        }


class StepFailed(Exception):
    """A step of a sample's calling failed: a tool's exit code, or an error that names no file"""

    def __init__(self, step: str, detail: str, retry: bool = True):
        super().__init__(f"{step}: {detail}")
        self.step = step
        # whether another attempt might succeed: not when it would call the same reads the same way
        self.retry = retry


def log(message: str):
    print(time.strftime("%Y-%m-%d %H:%M:%S") + " " + message, file=sys.stderr, flush=True)


def memory_in_use_gb(meminfo: str = "/proc/meminfo") -> float | None:
    """the machine's memory in use, MemTotal less MemAvailable, in GB, or None where there is no /proc/meminfo"""
    try:
        with open(meminfo) as file:
            kilobytes = {line.split(":")[0]: int(line.split()[1]) for line in file if line.strip()}
        return (kilobytes["MemTotal"] - kilobytes["MemAvailable"]) / 1e6
    except (OSError, ValueError, IndexError, KeyError):
        return None


def machine_description(directory: str, cpuinfo: str = "/proc/cpuinfo") -> str:
    """the CPU model and count and the size of the disk holding the directory, logged at the start so that runs on
    different machines can be compared (a minimum CPU platform such as AMD Rome may also give a newer, faster one)"""
    try:
        with open(cpuinfo) as file:
            model = next((line.split(":", 1)[1].strip() for line in file if line.startswith("model name")), None)
    except OSError:
        model = None
    disk = shutil.disk_usage(directory)
    return (
        f"{model or 'unknown CPU'}, {os.cpu_count()} CPUs, "
        f"disk {disk.total / 1e9:.0f} GB ({disk.free / 1e9:.0f} GB free)"
    )


def read_sample_list(path: str, first_sample: int = 0, num_samples: int | None = None) -> list[Sample]:
    """
    The samples of a sample list from first_sample (counted from 0) on, num_samples of them or all.  Blank lines don't
    count.  Every row is checked, so that every chunk of a list fails alike on a bad list.
    """
    with open(path, newline="") as file:
        lines = [line for line in file.read().splitlines() if line.strip()]
    if not lines:
        raise ValueError("the sample list is empty: it needs a header line")
    rows = list(csv.DictReader(lines, delimiter="\t"))
    columns = set(rows[0].keys()) if rows else set(lines[0].split("\t"))
    missing = [column for column in REQUIRED_COLUMNS if column not in columns]
    if missing:
        raise ValueError(f"the sample list lacks the columns {missing}")
    samples, seen = [], set()
    for ordinal, row in enumerate(rows, start=1):
        if None in row or any(value is None for value in row.values()):
            raise ValueError(f"row {ordinal} of the sample list doesn't have one value per column")
        sample_id = row[SAMPLE_ID_COLUMN].strip()
        # the error names the row, not the ID, which may be private
        if not SAMPLE_ID_PATTERN.fullmatch(sample_id):
            raise ValueError(f"row {ordinal}'s {SAMPLE_ID_COLUMN} must be letters, digits, '.', '_' and '-'")
        if sample_id in seen:
            raise ValueError(f"row {ordinal}'s {SAMPLE_ID_COLUMN} is that of an earlier row")
        seen.add(sample_id)
        if not row[READS_COLUMN].strip():
            raise ValueError(f"row {ordinal} has no {READS_COLUMN}")
        samples.append(
            Sample(
                ordinal=ordinal,
                sample_id=sample_id,
                reads=row[READS_COLUMN].strip(),
                reads_index=(row.get(READS_INDEX_COLUMN) or "").strip() or None,
                truth_vcf=(row.get(TRUTH_VCF_COLUMN) or "").strip() or None,
            )
        )
    end = len(samples) if num_samples is None else first_sample + num_samples
    return samples[first_sample:end]


# the arguments that are files or directories, which the tools, running in each sample's directory, get as absolute paths
PATH_ARGUMENTS = (
    "reference",
    "intervals",
    "masks",
    "germline_resource",
    "common_variants",
    "force_call_vcf",
    "panel_of_normals",
    "dragstr_model",
    "artifact_model",
    "slippage_model",
    "replication_timing",
    "checkpoint_dir",
    "output_dir",
    "work_dir",
    "status_table",
)


def is_gcs(location: str) -> bool:
    return location.startswith("gs://")


def is_url(location: str) -> bool:
    return re.match(r"(gs|https?)://", location) is not None


def absolute(location: str | None) -> str | None:
    """a local path as an absolute path, and anything else, such as a URL, as it is"""
    return location if location is None or is_url(location) else os.path.abspath(location)


def bucket_and_object(location: str) -> tuple[str, str]:
    bucket, _, name = location.removeprefix("gs://").partition("/")
    if not bucket or not name:
        raise ValueError("a gs:// location needs a bucket and an object name")
    return bucket, name


class MetadataServer:
    """Access tokens of the machine's service account, from the Google Cloud metadata server"""

    def __init__(self, opener=urllib.request.urlopen):
        self.opener = opener
        self.lock = threading.Lock()
        self.token, self.expiry = None, 0.0

    def token_json(self) -> str:
        """the metadata server's JSON of a token, which htslib reads from HTS_AUTH_LOCATION"""
        request = urllib.request.Request(METADATA_TOKEN_URL, headers={"Metadata-Flavor": "Google"})
        with self.opener(request, timeout=10) as response:
            return response.read().decode()

    def access_token(self) -> str:
        with self.lock:
            if self.token is None or time.monotonic() > self.expiry - TOKEN_MARGIN_SECONDS:
                fetched = json.loads(self.token_json())
                self.token = fetched["access_token"]
                self.expiry = time.monotonic() + float(fetched.get("expires_in", 0))
            return self.token


class Files:
    """
    Tests, fetches and writes files by location: a gs:// URL, with the metadata server's token and, for requester-pays
    buckets, a project to bill; an http(s):// URL, only to fetch; or a local path.
    """

    def __init__(self, billing_project: str | None = None, metadata: MetadataServer | None = None, opener=None):
        self.billing_project = billing_project
        self.metadata = metadata or MetadataServer()
        self.opener = opener or urllib.request.urlopen

    def _json_api(self, location: str, query: dict) -> str:
        bucket, name = bucket_and_object(location)
        if self.billing_project:
            query = query | {"userProject": self.billing_project}
        url = f"{GCS}/storage/v1/b/{bucket}/o/{urllib.parse.quote(name, safe='')}"
        return url + "?" + urllib.parse.urlencode(query)

    def _request(self, url: str, method: str = "GET", data=None, headers: dict = None):
        """an authorized request, tried again after errors that may pass"""
        for attempt in range(5):
            all_headers = {"Authorization": "Bearer " + self.metadata.access_token()} | (headers or {})
            request = urllib.request.Request(url, data=data, method=method, headers=all_headers)
            try:
                with self.opener(request, timeout=300) as response:
                    return response.status, response.read()
            except urllib.error.HTTPError as error:
                if error.code == 404:
                    return 404, b""
                if error.code < 500 and error.code != 429 or attempt == 4:
                    raise
            except urllib.error.URLError:
                if attempt == 4:
                    raise
            time.sleep(2**attempt)
            if hasattr(data, "seek"):
                data.seek(0)
        raise AssertionError("unreachable")

    def size(self, location: str) -> int:
        if is_gcs(location):
            status, body = self._request(self._json_api(location, {"fields": "size"}))
            if status == 404:
                raise StepFailed("download", "the reads aren't there")
            return int(json.loads(body)["size"])
        return os.path.getsize(location)

    def read(self, location: str) -> bytes:
        """the bytes of a small file, such as an index"""
        if is_gcs(location):
            status, body = self._request(self._json_api(location, {"alt": "media"}))
            if status == 404:
                raise StepFailed("download", "the reads' index isn't there")
            return body
        with open(location, "rb") as file:
            return file.read()

    def fetch_range(self, location: str, start: int, end: int, write):
        """fetch the bytes [start, end) of a file, passing each piece to write(its offset from start, its bytes)"""
        if not is_gcs(location):
            with open(location, "rb") as file:
                file.seek(start)
                for offset in range(0, end - start, CHUNK_BYTES):
                    write(offset, file.read(min(CHUNK_BYTES, end - start - offset)))
            return
        url = self._json_api(location, {"alt": "media"})
        for attempt in range(5):
            headers = {"Authorization": "Bearer " + self.metadata.access_token(), "Range": f"bytes={start}-{end - 1}"}
            received = 0
            try:
                with self.opener(urllib.request.Request(url, headers=headers), timeout=300) as response:
                    while data := response.read(CHUNK_BYTES):
                        write(received, data)
                        received += len(data)
                if received == end - start:
                    return
            except urllib.error.HTTPError as error:
                if error.code < 500 and error.code != 429 or attempt == 4:
                    raise
            except (urllib.error.URLError, http.client.HTTPException, OSError):
                if attempt == 4:
                    raise
            time.sleep(2**attempt)
        raise StepFailed("download", "a byte range of the reads came short")

    def exists(self, location: str) -> bool:
        if is_gcs(location):
            status, _ = self._request(self._json_api(location, {"fields": "name"}))
            return status == 200
        if is_url(location):
            raise ValueError("only gs:// URLs and local paths can be tested")
        return os.path.exists(location)

    def write_text(self, text: str, location: str):
        if is_gcs(location):
            self._upload(text.encode(), len(text.encode()), location)
        else:
            os.makedirs(os.path.dirname(os.path.abspath(location)), exist_ok=True)
            with open(location, "w") as file:
                file.write(text)

    def upload(self, local_path: str, location: str):
        if is_gcs(location):
            with open(local_path, "rb") as file:
                self._upload(file, os.path.getsize(local_path), location)
        else:
            os.makedirs(os.path.dirname(os.path.abspath(location)), exist_ok=True)
            shutil.copyfile(local_path, location)

    def _upload(self, data, length: int, location: str):
        bucket, name = bucket_and_object(location)
        query = {"uploadType": "media", "name": name}
        if self.billing_project:
            query["userProject"] = self.billing_project
        url = f"{GCS}/upload/storage/v1/b/{bucket}/o?" + urllib.parse.urlencode(query)
        headers = {"Content-Type": "application/octet-stream", "Content-Length": str(length)}
        self._request(url, method="POST", data=data, headers=headers)

    def fetch(self, location: str, destination: str):
        """Download a file to a local path.  curl, whose transfers are fast, downloads URLs; local files are copied."""
        if not is_url(location):
            shutil.copyfile(location, destination)
            return
        command = ["curl", "-sSfL", "--retry", "5", "--retry-all-errors", "-o", destination]
        header_file = None
        if is_gcs(location):
            bucket, name = bucket_and_object(location)
            # the token goes in a file, not on the command line
            header_file = destination + ".headers"
            with open(os.open(header_file, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as headers:
                headers.write("Authorization: Bearer " + self.metadata.access_token() + "\n")
                if self.billing_project:
                    headers.write("x-goog-user-project: " + self.billing_project + "\n")
            command += ["-H", "@" + header_file, f"{GCS}/{bucket}/{urllib.parse.quote(name, safe='/')}"]
        else:
            command.append(location)
        try:
            result = subprocess.run(command, capture_output=True)
        finally:
            if header_file is not None and os.path.exists(header_file):
                os.remove(header_file)
        if result.returncode != 0:
            # curl's exit code, without its message, which names the URL
            raise StepFailed("download", f"curl exited with {result.returncode}")


def index_candidates(reads: str) -> list[str]:
    """the names under which propose_variants finds a reads file's index beside it"""
    for extension, index_extensions in ((".cram", (".crai",)), (".bam", (".bai", ".csi"))):
        if reads.endswith(extension):
            stem = reads[: -len(extension)]
            return [name for index in index_extensions for name in (reads + index, stem + index)]
    raise ValueError("reads must be a .bam or .cram file")


def sliceable(reads: str, index: str | None) -> bool:
    """whether slices mode slices these reads, a CRAM with a .crai (or no index given, so found beside it), rather than
    downloading them whole"""
    return reads.endswith(".cram") and (index is None or index.endswith(".crai"))


def default_reads_mode(samples: list[Sample], num_intervals: int) -> str:
    """scripts/permutect_cohort.wdl's reads_mode if none is given: slices if there are intervals and slices mode slices
    every sample's reads, otherwise download, whose disk holds whole reads"""
    if num_intervals > 0 and all(sliceable(sample.reads, sample.reads_index) for sample in samples):
        return SLICES
    return DOWNLOAD


def vcf_index(vcf: str) -> str:
    # as permutect.wdl derives a VCF's index: plus .tbi if it's bgzipped, otherwise plus .idx
    return vcf + (".tbi" if re.search(r"\.b?gz$", vcf) else ".idx")


def awk_number(text: str) -> float:
    # awk's value of a string as a number: its longest numeric prefix, or 0
    match = re.match(r"\s*[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?", text)
    return float(match.group(0)) if match else 0.0


def merge_stats(stats: list[str], output: str):
    """
    propose_variants' stats of the scatters summed, as permutect.wdl's MergeProposals sums them with
    awk -F'\\t' 'FNR > 1 { if (!($1 in sum)) names[++n] = $1; sum[$1] += $2 } END { ... printf "%s\\t%.17g\\n" ... }'
    """
    sums = {}
    for path in stats:
        with open(path) as file:
            records = file.read().split("\n")
        # awk's records: the lines, without an empty one after the final newline
        if records and records[-1] == "":
            records.pop()
        for record in records[1:]:
            fields = record.split("\t")
            name = fields[0]
            value = fields[1] if len(fields) > 1 else ""
            sums[name] = sums.get(name, 0.0) + awk_number(value)
    with open(output, "w") as file:
        file.write("statistic\tvalue\n")
        for name, total in sums.items():
            file.write(f"{name}\t{total:.17g}\n")


def genomic_span(stats: str) -> str:
    # as PermutectFiltering takes it: the value of the stats' callable line
    with open(stats) as file:
        values = [line.split()[1] for line in file if "callable" in line and len(line.split()) > 1]
    if len(values) != 1:
        raise StepFailed("filter_variants", "propose_variants' stats need one callable line")
    return values[0]


class Caller:
    """Calls one sample after another, or several at once, as the arguments say"""

    def __init__(self, args, files: Files):
        self.args = argparse.Namespace(**vars(args))
        for name in PATH_ARGUMENTS:
            value = getattr(args, name)
            setattr(self.args, name, [absolute(v) for v in value] if isinstance(value, list) else absolute(value))
        self.files = files
        # the checkpoints, in a bucket that isn't requester-pays, which bills no project
        self.checkpoints = Files(billing_project=None, metadata=files.metadata, opener=files.opener)
        self.threads = max(1, args.cpus // args.samples_at_once)
        self.token_file = None
        # set when the samples are done, which stops the token refresher and the memory monitor
        self.finished = threading.Event()
        self.peak_memory_gb: float | None = None
        self.status_lock = threading.Lock()
        self.statuses: dict[int, Status] = {}

    # ---- the commands, as permutect.wdl's tasks run them ----

    def propose_variants_command(self, reads: str, reads_index: str | None, truth: str | None) -> list[str]:
        args = self.args
        command = ["propose_variants", "-R", args.reference, "-I", reads]
        if reads_index is not None:
            command += ["--read-index", reads_index]
        if args.germline_resource:
            command += ["--germline-resource", args.germline_resource]
        if args.panel_of_normals:
            command += ["--panel-of-normals", args.panel_of_normals]
        if args.common_variants:
            command += ["--common-variants-for-pileup-summaries", args.common_variants]
            command += ["--pileup-summaries-min-population-af", str(PILEUPS_MIN_POPULATION_AF)]
            command += ["--pileup-summaries-max-population-af", str(PILEUPS_MAX_POPULATION_AF)]
            command += ["--tumor-pileup-summaries", "tumor-pileups.table"]
        if truth is not None:
            command += ["--permutect-test-truth", truth]
        if args.force_call_vcf:
            command += ["--alleles", args.force_call_vcf]
        for intervals in args.intervals:
            command += ["-L", intervals]
        if args.masks:
            command += ["-XL", args.masks]
        command += ["--scatter-count", "1", "--scatter-index", "0"]
        if args.dragstr_model:
            command += ["--dragstr-params-path", args.dragstr_model]
        if args.run_orientation_filter:
            command += ["--f1r2-tar-gz", "f1r2.tar.gz"]
        if args.force_call_filtered_alleles:
            command.append("--force-call-filtered-alleles")
        command += ["--permutect-test-dataset", "dataset.txt.gz", "-O", "output.vcf.gz"]
        command += ["--threads", str(self.threads)]
        return command + shlex.split(args.propose_variants_extra_args or "")

    def segment_pileups_command(self) -> list[str]:
        command = ["segment_pileups", "--input", "tumor-pileups.table", "--output", TUMOR_SEGMENTS]
        command += ["--plot", "tumor.segments.png", "--contamination_table", CONTAMINATION_TABLE]
        command += ["--germline_model", "germline-model.pt"]
        return command + shlex.split(self.args.segment_pileups_extra_args or "")

    def filter_variants_command(self, has_germline_model: bool, has_orientation_model: bool, span: str) -> list[str]:
        args = self.args
        processes = args.filtering_processes or self.threads
        workers = args.num_workers if args.num_workers is not None else (2 if processes >= 4 else 0)
        command = ["filter_variants", "--input", "pre-filtered.vcf", "--test_dataset", "dataset.txt.gz"]
        command += ["--artifact_model", args.artifact_model, "--contigs_table", "contigs.table"]
        command += ["--output", FILTERED_VCF, "--tensorboard_dir", "tensorboard"]
        command += ["--batch_size", str(args.batch_size), "--num_workers", str(workers)]
        command += ["--num_processes", str(processes)]
        for name in ("num_spectrum_iterations", "spectrum_learning_rate", "spectrum_batch_size"):
            if getattr(args, name) is not None:
                command += ["--" + name, str(getattr(args, name))]
        if has_germline_model:
            command += ["--germline_model", "germline-model.pt"]
        if has_orientation_model:
            command += ["--read_orientation_model", "read-orientation-model.pt"]
        if args.slippage_model:
            command += ["--slippage_model", args.slippage_model]
        command += ["--proposal_stats", PROPOSAL_STATS]
        if args.replication_timing:
            command += ["--replication_timing", args.replication_timing]
        command += ["--genomic_span", span]
        return command + shlex.split(args.filter_variants_extra_args or "")

    def concordance_command(self, truth: str, eval_vcf: str) -> list[str]:
        command = ["concordance", "-truth", truth, "-eval", eval_vcf]
        for intervals in self.args.intervals:
            command += ["-L", intervals]
        if self.args.masks:
            command += ["-XL", self.args.masks]
        command += ["-summary", "summary_no_header.txt", "-filter-analysis", "filter-analysis.txt"]
        return command + ["--status-vcfs", "concordance"]

    # ---- one sample ----

    def environment(self) -> dict:
        env = dict(os.environ)
        if self.token_file is not None:
            env["HTS_AUTH_LOCATION"] = self.token_file
        if self.args.gcs_project_for_requester_pays and self.token_file is not None:
            # htslib bills the project only with a token in GCS_OAUTH_TOKEN, which it never rereads: a fresh one for
            # each sample, which lasts at least TOKEN_MARGIN_SECONDS
            env["GCS_REQUESTER_PAYS_PROJECT"] = self.args.gcs_project_for_requester_pays
            env["GCS_OAUTH_TOKEN"] = self.files.metadata.access_token()
        if self.args.samples_at_once > 1:
            # each sample's tools use only its share of the CPUs
            for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
                env[variable] = str(self.threads)
        return env

    def run(self, step: str, command: list[str], directory: str, timings: dict, stdout: str | None = None):
        start = time.monotonic()
        with open(os.path.join(directory, SAMPLE_LOG), "a") as sample_log:
            sample_log.write(f"$ {shlex.join(command)}\n")
            sample_log.flush()
            output = open(os.path.join(directory, stdout), "wb") if stdout else sample_log
            env = self.environment()
            try:
                result = subprocess.run(command, cwd=directory, stdout=output, stderr=sample_log, env=env)
            finally:
                if stdout:
                    output.close()
        timings[step] = timings.get(step, 0.0) + time.monotonic() - start
        if result.returncode != 0:
            raise StepFailed(step, f"{command[0]} exited with {result.returncode}")

    def fetch_reads(self, sample: Sample, directory: str) -> tuple[str, str]:
        """download a sample's reads and their index into its directory: whole, or in slices mode the slices"""
        candidates = index_candidates(sample.reads)
        reads = os.path.join(directory, "reads" + (".cram" if sample.reads.endswith(".cram") else ".bam"))
        given_index = sample.reads_index
        if given_index is None:
            found = [candidate for candidate in candidates if self.files.exists(candidate)]
            if not found:
                raise StepFailed("download", "no index beside the reads")
            given_index = found[0]
        # beside the local reads, under the name of its kind: .crai, .bai or .csi
        index = reads + os.path.splitext(given_index)[1]
        if self.args.reads_mode == SLICES and sliceable(sample.reads, given_index):
            try:
                stats = cram_slices.slice_cram(
                    self.files.size(sample.reads),
                    self.files.read(given_index),
                    partial(self.files.fetch_range, sample.reads),
                    self.args.intervals,
                    reads,
                    padding=SLICE_PADDING,
                    merge_gap=round(self.args.slice_merge_gap_mb * 1e6),
                    requests_at_once=SLICE_REQUESTS_AT_ONCE,
                )
            except (ValueError, OSError, http.client.HTTPException) as error:
                # the error, in the sample's log; its message may name the reads, so not in the step's detail
                raise StepFailed("download", f"slicing the reads failed: {type(error).__name__}") from error
            log(f"{sample.label}: sliced {stats.fraction:.0%} of the reads' bytes in {stats.requests} requests")
            return reads, index
        if self.args.reads_mode == SLICES:
            log(f"{sample.label}: downloading the reads whole: slices mode slices only a CRAM with a .crai")
        self.files.fetch(sample.reads, reads)
        self.files.fetch(given_index, index)
        return reads, index

    def fetch_truth(self, truth: str, directory: str) -> str:
        local = os.path.join(directory, "truth" + (".vcf.gz" if re.search(r"\.b?gz$", truth) else ".vcf"))
        self.files.fetch(truth, local)
        self.files.fetch(vcf_index(truth), vcf_index(local))
        return local

    def call(self, sample: Sample, directory: str, reads: str, reads_index: str | None, timings: dict):
        """the steps of permutect.wdl's tumor-only path with one scatter, in the sample's directory"""
        args = self.args
        truth = self.fetch_truth(sample.truth_vcf, directory) if sample.truth_vcf else None
        self.run("propose_variants", self.propose_variants_command(reads, reads_index, truth), directory, timings)

        def run(step: str, command: str | list[str], stdout: str | None = None):
            self.run(step, command.split() if isinstance(command, str) else command, directory, timings, stdout)

        # MergeProposals, for one scatter: its VCF bgzipped as bcftools writes it, and its stats summed
        run("merge", "bcftools concat --no-version -Oz -o merged.vcf.gz output.vcf.gz")
        run("merge", "bcftools index -t merged.vcf.gz")
        merge_stats([os.path.join(directory, "output.vcf.gz.stats")], os.path.join(directory, PROPOSAL_STATS))
        # no callable site means propose_variants used none of the reads, as when --cram-read-group-tag-only meets a
        # CRAM that keeps its read groups among its tags: a failure, not a VCF without records
        if float(genomic_span(os.path.join(directory, PROPOSAL_STATS))) == 0:
            raise StepFailed("propose_variants", "no callable sites: none of the reads could be used", retry=False)
        # MergeProposals' tumor pileups and ConcatenateDatasets' dataset are the one scatter's, as they are

        # SplitMultiallelics
        run("split_multiallelics", "bcftools norm --no-version -m -any merged.vcf.gz", stdout="split.vcf")

        has_pileups = os.path.exists(os.path.join(directory, "tumor-pileups.table"))
        if has_pileups:
            run("segment_pileups", self.segment_pileups_command())
        if args.run_orientation_filter:
            command = ["learn_read_orientation_model", "--input", "f1r2.tar.gz"]
            if has_pileups:
                command += ["--germline_model", "germline-model.pt"]
            run("learn_read_orientation_model", command + ["--output", "read-orientation-model.pt"])

        # PermutectFiltering
        span = genomic_span(os.path.join(directory, PROPOSAL_STATS))
        command = ["pre_permutect_filtering", "--input", "split.vcf", "--reference", args.reference]
        command += ["--output", "pre-filtered.vcf"] + ([] if args.hairpin_filter else ["--no_hairpin_filter"])
        run("pre_permutect_filtering", command)
        run("filter_variants", self.filter_variants_command(has_pileups, args.run_orientation_filter, span))
        # left-align and trim the alleles, and compress
        command = ["bcftools", "norm", "--no-version", "-f", args.reference, FILTERED_VCF, "-Oz", "-o", OUTPUT_VCF]
        run("normalize", command)
        run("normalize", f"bcftools index -t {OUTPUT_VCF}")

        if truth is not None:
            eval_vcf = OUTPUT_VCF
            if args.split_mnvs:
                # each MNV split into its SNVs, as PermutectFiltering does with split_mnvs
                command = f"bcftools norm --no-version -m -any --atomize {OUTPUT_VCF} -Oz -o mnvs-split.vcf.gz"
                run("concordance", command)
                eval_vcf = "mnvs-split.vcf.gz"
            os.makedirs(os.path.join(directory, "concordance"), exist_ok=True)
            run("concordance", self.concordance_command(truth, eval_vcf))
            with open(os.path.join(directory, "summary_no_header.txt")) as summary:
                text = summary.read()
            with open(os.path.join(directory, CONCORDANCE_SUMMARY), "w") as output:
                # as PermutectFiltering's unquoted echo writes it, its words joined by single spaces
                output.write(" ".join((args.concordance_header or "").split()) + "\n" + text)

    def output_files(self, directory: str) -> list[str]:
        names = [OUTPUT_VCF, OUTPUT_VCF_INDEX, CONTAMINATION_TABLE, TUMOR_SEGMENTS, PROPOSAL_STATS, CONCORDANCE_SUMMARY]
        return [name for name in names if os.path.exists(os.path.join(directory, name))]

    def keep_outputs(self, sample: Sample, directory: str, status: Status):
        """the outputs to the sample's checkpoint directory, then its marker, or else to its output directory"""
        names = self.output_files(directory) + [SAMPLE_LOG]
        if self.args.checkpoint_dir:
            start = time.monotonic()
            prefix = self.checkpoint_prefix(sample)
            for name in names:
                self.checkpoints.upload(os.path.join(directory, name), prefix + name)
            status.seconds["checkpoint"] = time.monotonic() - start
            self.checkpoints.write_text(json.dumps(status.row()) + "\n", prefix + DONE_MARKER)
        else:
            for name in names:
                shutil.move(os.path.join(directory, name), self.output_path(sample, name))

    def checkpoint_prefix(self, sample: Sample) -> str:
        return self.args.checkpoint_dir.rstrip("/") + "/" + sample.sample_id + "/"

    def output_path(self, sample: Sample, name: str) -> str:
        return os.path.join(self.args.output_dir, f"{sample.ordinal:06d}.{name}")

    def keep_failure_log(self, sample: Sample, directory: str):
        log_path = os.path.join(directory, SAMPLE_LOG)
        if not os.path.exists(log_path):
            return
        if self.args.checkpoint_dir:
            # beside where its outputs would go, without a marker, so that a rerun tries the sample again
            try:
                self.checkpoints.upload(log_path, self.checkpoint_prefix(sample) + FAILED_LOG)
            except Exception:  # noqa: BLE001 -- the failure itself is what matters
                log(f"{sample.label}: couldn't keep its log")
        shutil.copyfile(log_path, self.output_path(sample, FAILED_LOG))

    def record_failure(self, sample: Sample, directory: str, status: Status, exception: Exception):
        status.failed_step = exception.step if isinstance(exception, StepFailed) else "unexpected error"
        with open(os.path.join(directory, SAMPLE_LOG), "a") as sample_log:
            sample_log.write(f"attempt {status.attempts} failed:\n")
            sample_log.write("".join(traceback.format_exception(type(exception), exception, exception.__traceback__)))
        log(f"{sample.label}: attempt {status.attempts} failed in {status.failed_step}")

    def process(self, sample: Sample, fetched: tuple | None, fetch_error: Exception | None):
        """
        Call a sample, trying again after a failure, and record its status.  In download and slices modes, fetched is
        its reads, their index and the seconds the download took, or None after fetch_error, a failed download that
        counts as the first attempt.
        """
        status = Status(sample, FAILED)
        directory = os.path.join(self.args.work_dir, f"{sample.ordinal:06d}")
        os.makedirs(directory, exist_ok=True)
        if fetched is not None:
            status.seconds["download"] = fetched[2]
        if fetch_error is not None:
            status.attempts = 1
            self.record_failure(sample, directory, status, fetch_error)
        while status.attempts < self.args.attempts:
            status.attempts += 1
            try:
                if self.args.reads_mode != STREAM:
                    if fetched is None:
                        start = time.monotonic()
                        reads, index = self.fetch_reads(sample, directory)
                        status.seconds["download"] = status.seconds.get("download", 0.0) + time.monotonic() - start
                        fetched = (reads, index, 0.0)
                    reads, index = fetched[0], fetched[1]
                else:
                    reads, index = sample.reads, sample.reads_index
                self.call(sample, directory, reads, index, status.seconds)
                status.status, status.failed_step = DONE, ""
                self.keep_outputs(sample, directory, status)
                break
            except Exception as exception:  # noqa: BLE001 -- recorded, and the other samples go on
                status.status = FAILED
                self.record_failure(sample, directory, status, exception)
                if isinstance(exception, StepFailed) and not exception.retry:
                    break
                if isinstance(exception, StepFailed) and exception.step == "download":
                    fetched = None
                # a fresh start for the next attempt, but for the downloaded reads and the sample's log
                kept = {SAMPLE_LOG} | ({os.path.basename(path) for path in fetched[:2]} if fetched else set())
                for name in os.listdir(directory):
                    if name not in kept:
                        path = os.path.join(directory, name)
                        shutil.rmtree(path) if os.path.isdir(path) else os.remove(path)
        if status.status == FAILED:
            self.keep_failure_log(sample, directory)
        shutil.rmtree(directory, ignore_errors=True)
        with self.status_lock:
            self.statuses[sample.ordinal] = status
            self.write_status_table()
        log(f"{sample.label}: {status.status} after {status.attempts} attempt(s), {sum(status.seconds.values()):.0f} s")

    def write_status_table(self):
        with open(self.args.status_table, "w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=STATUS_COLUMNS, delimiter="\t", lineterminator="\n")
            writer.writeheader()
            for ordinal in sorted(self.statuses):
                writer.writerow(self.statuses[ordinal].row())

    # ---- all the samples ----

    def start_token_refresher(self):
        """for streaming from buckets: a token file for htslib, refreshed every minute while samples are called"""
        self.token_file = os.path.abspath(os.path.join(self.args.work_dir, "token.json"))

        def write_token():
            temporary = self.token_file + ".tmp"
            with open(temporary, "w") as file:
                file.write(self.files.metadata.token_json())
            os.replace(temporary, self.token_file)

        write_token()

        def refresh():
            while not self.finished.wait(TOKEN_REFRESH_SECONDS):
                try:
                    write_token()
                except Exception:  # noqa: BLE001 -- the old token lasts several more minutes
                    log("couldn't refresh the access token")

        threading.Thread(target=refresh, daemon=True).start()

    def start_memory_monitor(self):
        """the machine's peak memory in use while the samples are called, logged at the end, for sizing the machine"""

        def monitor():
            while (in_use := memory_in_use_gb()) is not None:
                self.peak_memory_gb = max(self.peak_memory_gb or 0.0, in_use)
                if self.finished.wait(MEMORY_POLL_SECONDS):
                    return

        threading.Thread(target=monitor, daemon=True).start()

    def call_all(self, samples: list[Sample]) -> list[Status]:
        args = self.args
        # local files relative to the working directory, as the tools, which run in each sample's directory, can't
        samples = [
            dataclasses.replace(
                sample,
                reads=absolute(sample.reads),
                reads_index=absolute(sample.reads_index),
                truth_vcf=absolute(sample.truth_vcf),
            )
            for sample in samples
        ]
        os.makedirs(args.work_dir, exist_ok=True)
        os.makedirs(args.output_dir, exist_ok=True)
        log(f"machine: {machine_description(args.work_dir)}")
        to_call = []
        for sample in samples:
            if args.checkpoint_dir and self.checkpoints.exists(self.checkpoint_prefix(sample) + DONE_MARKER):
                self.statuses[sample.ordinal] = Status(sample, DONE_EARLIER)
                log(f"{sample.label}: done earlier")
            else:
                to_call.append(sample)
        self.write_status_table()
        if args.reads_mode == STREAM and any(is_gcs(sample.reads) for sample in to_call):
            self.start_token_refresher()

        # A downloader fetches the samples' reads in order, one ahead of the samples being called: at most
        # samples_at_once + 1 samples' reads are on the disk at once.  A download takes a few minutes, a sample's
        # calling much longer, so the next sample's reads are almost always ready when a lane needs them.
        lanes = args.samples_at_once
        ready = queue.Queue()
        slots = threading.Semaphore(lanes + 1)

        def download_all():
            try:
                for sample in to_call:
                    if args.reads_mode == STREAM:
                        ready.put((sample, None, None))
                        continue
                    slots.acquire()
                    directory = os.path.join(args.work_dir, f"{sample.ordinal:06d}")
                    start = time.monotonic()
                    try:
                        os.makedirs(directory, exist_ok=True)
                        reads, index = self.fetch_reads(sample, directory)
                        log(f"{sample.label}: downloaded in {time.monotonic() - start:.0f} s")
                        ready.put((sample, (reads, index, time.monotonic() - start), None))
                    except Exception as exception:  # noqa: BLE001 -- the sample's lane tries again
                        log(f"{sample.label}: download failed")
                        ready.put((sample, None, exception))
            finally:
                for _ in range(lanes):
                    ready.put(None)

        def lane():
            while (item := ready.get()) is not None:
                try:
                    self.process(*item)
                except Exception:  # noqa: BLE001 -- recorded, and the lane goes on to the next sample
                    log(f"{item[0].label}: failed outside its steps")
                    with self.status_lock:
                        self.statuses[item[0].ordinal] = Status(item[0], FAILED, failed_step="unexpected error")
                        self.write_status_table()
                finally:
                    if args.reads_mode != STREAM:
                        slots.release()

        self.start_memory_monitor()
        downloader = threading.Thread(target=download_all)
        downloader.start()
        workers = [threading.Thread(target=lane) for _ in range(lanes)]
        for worker in workers:
            worker.start()
        for thread in [downloader] + workers:
            thread.join()
        self.finished.set()
        if self.peak_memory_gb is not None:
            log(f"peak memory in use on the machine: {self.peak_memory_gb:.2f} GB")
        return [self.statuses[ordinal] for ordinal in sorted(self.statuses)]


def parse_arguments(argv=None):
    parser = argparse.ArgumentParser(
        description="Call the somatic variants of many samples, tumor-only, on one machine, as scripts/permutect.wdl "
        "calls one sample with one scatter.  Outputs go to --checkpoint_dir if given, otherwise to a directory per "
        "sample, named by its ordinal, in --output_dir, and each sample's status to --status_table."
    )
    samples = parser.add_argument_group("samples")
    samples.add_argument(
        "--sample_list",
        required=True,
        help=f"a tab-separated table with a header line and columns {SAMPLE_ID_COLUMN} (letters, digits, '.', '_' and "
        f"'-'), {READS_COLUMN} (a BAM or CRAM: gs:// URL or local path) and optionally {READS_INDEX_COLUMN} (otherwise "
        f"found beside the reads) and {TRUTH_VCF_COLUMN} (with its index beside it, for concordance)",
    )
    samples.add_argument("--first_sample", type=int, default=0, help="the first sample to call, counted from 0")
    samples.add_argument("--num_samples", type=int, help="how many samples to call from the first, by default all")
    samples.add_argument("--reads_mode", choices=(STREAM, DOWNLOAD, SLICES), default=STREAM)
    samples.add_argument(
        "--slice_merge_gap_mb",
        type=float,
        default=1.0,
        help="slices mode: runs of needed containers at most this many MB apart come in one request, which costs bytes "
        "but saves requests, each of which has a price",
    )
    samples.add_argument(
        "--gcs_project_for_requester_pays", help="the Google Cloud project to bill for reading requester-pays buckets"
    )

    inputs = parser.add_argument_group("inputs, as permutect.wdl's")
    inputs.add_argument("--reference", required=True, help="the reference FASTA, its .fai index beside it")
    inputs.add_argument("--intervals", action="append", default=[], help="intervals to call; may be repeated")
    inputs.add_argument("--masks", help="intervals not to call")
    inputs.add_argument("--germline_resource", help="propose_variants' germline resource, its index beside it")
    inputs.add_argument("--common_variants", help="common SNPs for segment_pileups, their index beside them")
    inputs.add_argument("--force_call_vcf", help="alleles to force-call, their index beside them")
    inputs.add_argument("--force_call_filtered_alleles", action="store_true")
    inputs.add_argument("--panel_of_normals", help="propose_variants' panel of normals (permutect.wdl's blacklist_vcf)")
    inputs.add_argument("--dragstr_model")
    inputs.add_argument("--artifact_model", required=True)
    inputs.add_argument("--slippage_model")
    inputs.add_argument("--replication_timing")
    inputs.add_argument(
        "--run_orientation_filter",
        action="store_true",
        help="permutect.wdl's run_orientation_bias_mixture_model_filter",
    )
    inputs.add_argument("--hairpin_filter", action="store_true", help="permutect.wdl's filter_pcr_errors")
    inputs.add_argument("--propose_variants_extra_args")
    inputs.add_argument("--segment_pileups_extra_args")
    inputs.add_argument("--filter_variants_extra_args")
    inputs.add_argument("--batch_size", type=int, default=2048)
    inputs.add_argument(
        "--num_workers", type=int, help="filter_variants' DataLoader workers, by default 2 with at least 4 processes"
    )
    inputs.add_argument(
        "--filtering_processes", type=int, help="filter_variants' processes, by default the sample's share of the CPUs"
    )
    inputs.add_argument("--num_spectrum_iterations", type=int)
    inputs.add_argument("--spectrum_learning_rate", type=float)
    inputs.add_argument("--spectrum_batch_size", type=int)
    inputs.add_argument("--split_mnvs", action="store_true", help="split MNVs into SNVs for concordance")
    inputs.add_argument("--concordance_header", help="the first line of each concordance summary")

    machine = parser.add_argument_group("the machine")
    available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    machine.add_argument("--cpus", type=int, default=available, help="the CPUs to use, by default all available")
    machine.add_argument(
        "--samples_at_once", type=int, default=1, help="samples called at once, each with cpus / samples_at_once CPUs"
    )
    machine.add_argument("--attempts", type=int, default=2, help="tries of a failing sample before it's skipped")

    outputs = parser.add_argument_group("outputs")
    outputs.add_argument(
        "--checkpoint_dir",
        help="a gs:// or local directory, not requester-pays, under which each finished sample's outputs go to a "
        f"directory named by its {SAMPLE_ID_COLUMN}, followed by a {DONE_MARKER} marker",
    )
    outputs.add_argument("--output_dir", default="outputs")
    outputs.add_argument("--work_dir", default="work")
    outputs.add_argument("--status_table", default="status.tsv")
    args = parser.parse_args(argv)
    if args.samples_at_once < 1 or args.attempts < 1:
        parser.error("--samples_at_once and --attempts must be positive")
    if args.reads_mode == SLICES and not args.intervals:
        parser.error("--reads_mode slices needs --intervals")
    return args


def main_without_parsing(args) -> list[Status]:
    samples = read_sample_list(args.sample_list, args.first_sample, args.num_samples)
    log(f"calling samples {samples[0].ordinal} to {samples[-1].ordinal}" if samples else "no samples to call")
    files = Files(billing_project=args.gcs_project_for_requester_pays)
    statuses = Caller(args, files).call_all(samples)
    counts = {name: sum(status.status == name for status in statuses) for name in (DONE, DONE_EARLIER, FAILED)}
    log(", ".join(f"{count} {name}" for name, count in counts.items()))
    return statuses


def main():
    statuses = main_without_parsing(parse_arguments())
    # a chunk none of whose samples could be called fails, as a mistake common to them all would make it
    if statuses and all(status.status == FAILED for status in statuses):
        sys.exit(1)


if __name__ == "__main__":
    main()
