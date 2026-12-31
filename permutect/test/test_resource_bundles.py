"""
Tests of the calling workflows' resource bundles: the published bundles in scripts/resource-bundles, which README.md
lists, and scripts/download_resource_bundle.py, which downloads a bundle for runs on local files.  The workflows' own
use of bundles is tested in permutect/test/wdl/test_workflow_ports.py and test_workflow_ports_end_to_end.py.
"""

import glob
import importlib.util
import json
import os
import re

import pytest

from permutect.test.test_file_names import SEQC2_WES_SLICE_BUNDLE
from permutect.test.test_project_metadata import REPO_DIR
from permutect.test.test_project_metadata import readme

BUNDLES = sorted(glob.glob(os.path.join(REPO_DIR, "scripts", "resource-bundles", "*.json")))
# every bundle gives these, and is_exome
REQUIRED = (
    "germline_resource",
    "common_variants_vcf",
    "slippage_model",
    "replication_timing",
    "regional_default_allele_frequencies",
)


def load_download_script():
    spec = importlib.util.spec_from_file_location(
        "download_resource_bundle", os.path.join(REPO_DIR, "scripts", "download_resource_bundle.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


download = load_download_script()


def read_json(path) -> dict:
    with open(path) as file:
        return json.load(file)


def test_there_are_published_bundles():
    assert len(BUNDLES) >= 10


@pytest.mark.parametrize("bundle", BUNDLES, ids=os.path.basename)
def test_a_published_bundle_has_its_resources_in_the_public_bucket_with_their_md5s(bundle):
    contents = read_json(bundle)
    assert set(contents) <= set(download.RESOURCES + download.OTHER_KEYS)
    assert contents["description"]
    assert isinstance(contents["is_exome"], bool)
    assert all(contents.get(key) for key in REQUIRED)
    resources = [key for key in download.RESOURCES if key in contents]
    assert all(contents[key].startswith("gs://permutect/") for key in resources)
    assert all(contents[key].endswith(".vcf.gz") for key in download.VCF_RESOURCES)
    # an MD5 of each file, the VCFs' indices too, which download_resource_bundle.py checks
    files = download.bundle_files(contents, bundle)
    assert set(contents["md5"]) == set(files)
    assert all(re.fullmatch("[0-9a-f]{32}", md5) for md5 in contents["md5"].values())


def test_readme_lists_the_published_bundles():
    listed = set(re.findall(r"`(hg38-[a-z0-9-]+)`", readme()))
    assert listed == {os.path.basename(bundle).removesuffix(".json") for bundle in BUNDLES}


def test_gs_urls_become_https_urls_for_anonymous_downloads():
    assert (
        download.https_url("gs://permutect/bundles/v1.0.0/a b.json")
        == "https://storage.googleapis.com/permutect/bundles/v1.0.0/a%20b.json"
    )
    assert download.https_url("https://example.org/a.json") == "https://example.org/a.json"
    assert download.https_url("/data/a.json") == "/data/a.json"


def test_a_resource_is_relative_to_its_bundle_unless_absolute():
    bundle = "gs://permutect/bundles/v1.0.0/hg38-hiseqx-pcrfree-wgs.json"
    assert download.resolve("model.pt", bundle) == "gs://permutect/bundles/v1.0.0/model.pt"
    assert download.resolve("gs://permutect/a/model.pt", bundle) == "gs://permutect/a/model.pt"
    assert download.resolve("/data/model.pt", bundle) == "/data/model.pt"
    assert download.resolve("../model.pt", "/data/bundles/b.json") == "/data/bundles/../model.pt"


def test_download_a_bundle(tmp_path):
    local_bundle = download.download_bundle(SEQC2_WES_SLICE_BUNDLE, str(tmp_path / "bundle"))
    assert local_bundle == str(tmp_path / "bundle" / "bundle.json")
    contents, original = read_json(local_bundle), read_json(SEQC2_WES_SLICE_BUNDLE)
    # each file beside the downloaded bundle, which names it, with the bundle's MD5, and the bundle's other keys as they
    # were
    for name, md5 in original["md5"].items():
        assert download.file_md5(tmp_path / "bundle" / name) == md5
    assert contents["slippage_model"] == "seqc2-wes-chr20.slippage-model.pt"
    assert contents["germline_resource"] == original["germline_resource"]
    assert {key: contents[key] for key in download.OTHER_KEYS} == {key: original[key] for key in download.OTHER_KEYS}
    assert sorted(os.listdir(tmp_path / "bundle")) == sorted(list(original["md5"]) + ["bundle.json"])

    # files already downloaded aren't downloaded again, and the downloaded bundle is complete
    times = {name: os.stat(tmp_path / "bundle" / name).st_mtime_ns for name in original["md5"]}
    download.download_bundle(SEQC2_WES_SLICE_BUNDLE, str(tmp_path / "bundle"))
    assert {name: os.stat(tmp_path / "bundle" / name).st_mtime_ns for name in original["md5"]} == times
    assert download.check_bundle(local_bundle) == []


def bundle_with_absolute_paths(directory, md5s: dict = None) -> str:
    """the slices' bundle with absolute paths, and other MD5s if given"""
    contents = read_json(SEQC2_WES_SLICE_BUNDLE)
    for key in download.RESOURCES:
        if key in contents:
            contents[key] = os.path.normpath(download.resolve(contents[key], SEQC2_WES_SLICE_BUNDLE))
    contents["md5"] |= md5s or {}
    directory.mkdir()
    (directory / "bundle.json").write_text(json.dumps(contents))
    return str(directory / "bundle.json")


def test_download_rejects_a_file_without_the_bundles_md5(tmp_path):
    bundle = bundle_with_absolute_paths(tmp_path / "source", {"seqc2-wes-chr20.slippage-model.pt": "0" * 32})
    with pytest.raises(ValueError, match="seqc2-wes-chr20.slippage-model.pt: MD5"):
        download.download_bundle(bundle, str(tmp_path / "bundle"))
    # neither the file nor a partial download of it
    assert not [name for name in os.listdir(tmp_path / "bundle") if name.startswith("seqc2-wes-chr20.slippage-model")]


def test_check_finds_missing_files_and_wrong_md5s(tmp_path):
    assert download.check_bundle(SEQC2_WES_SLICE_BUNDLE) == []
    bundle = bundle_with_absolute_paths(tmp_path / "source", {"seqc2-wes-chr20.slippage-model.pt": "0" * 32})
    (problem,) = download.check_bundle(bundle)
    assert "has MD5" in problem
    contents = read_json(bundle) | {"replication_timing": str(tmp_path / "missing.bedgraph.gz")}
    (tmp_path / "source" / "bundle.json").write_text(json.dumps(contents))
    assert any("missing.bedgraph.gz doesn't exist" in problem for problem in download.check_bundle(bundle))
    assert download.main(["--check", bundle]) == 1
    assert download.main(["--check", SEQC2_WES_SLICE_BUNDLE]) == 0


def test_download_warns_of_keys_that_the_workflows_dont_read(tmp_path, capsys):
    # such as a misspelled resource
    (tmp_path / "bundle.json").write_text(json.dumps({"germline_resource": "g.vcf.gz", "slippage": "s.pt"}))
    assert download.read_bundle(str(tmp_path / "bundle.json"))["slippage"] == "s.pt"
    assert "keys that the workflows don't read: ['slippage']" in capsys.readouterr().err
