"""
Download a resource bundle of Permutect's calling workflows, such as
gs://permutect/bundles/v1.0.0/hg38-novaseq6000-pcrfree-wgs.json, for runs on local files: the Snakemake and Nextflow
ports or a local Cromwell.  A bundle is a JSON file of the resources for one reference, sequencing platform and assay
(the workflows' input resource_bundle, and README.md's list of the published bundles).

    python3 scripts/download_resource_bundle.py <bundle> <directory>

downloads each resource of the bundle, with the index of each VCF, into the directory and writes there a copy of the
bundle, of the same name, whose paths are the downloaded files', relative to it.  Give that copy as resource_bundle.
The bundle may be a gs:// or https:// URL or a local file, and its resources too; gs:// URLs are downloaded anonymously
from https://storage.googleapis.com, as gs://permutect is public.  Each file is checked against the bundle's MD5s, and
one already in the directory with the right MD5 isn't downloaded again.

    python3 scripts/download_resource_bundle.py --check <bundle> [<bundle> ...]

checks, without downloading, that each file of each bundle exists with the bundle's MD5, from the bucket's metadata for
a gs:// URL.

This uses only Python's standard library, so it runs without installing Permutect.
"""

import argparse
import base64
import hashlib
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request

# a bundle's resources: the workflows' inputs that it gives
VCF_RESOURCES = ("germline_resource", "common_variants_vcf")
RESOURCES = VCF_RESOURCES + (
    "dragstr_model",
    "slippage_model",
    "replication_timing",
    "regional_default_allele_frequencies",
)
OTHER_KEYS = ("description", "is_exome", "md5")
CHUNK = 8 * 1024 * 1024


def https_url(url: str) -> str:
    """a gs:// URL as the https:// URL of the object, for anonymous downloads; other locations as they are"""
    if url.startswith("gs://"):
        bucket, _, name = url.removeprefix("gs://").partition("/")
        return f"https://storage.googleapis.com/{bucket}/{urllib.parse.quote(name)}"
    return url


def is_url(location: str) -> bool:
    return location.startswith(("gs://", "https://", "http://"))


def resolve(location: str, bundle: str) -> str:
    """a resource's location, which may be relative to the bundle's, as the workflows resolve it"""
    if is_url(location) or os.path.isabs(location):
        return location
    if is_url(bundle):
        return bundle.rsplit("/", 1)[0] + "/" + location
    return os.path.join(os.path.dirname(os.path.abspath(bundle)), location)


def file_name(location: str) -> str:
    return os.path.basename(urllib.parse.urlparse(location).path if is_url(location) else location)


def open_location(location: str):
    """a binary stream of a URL or a local file"""
    if is_url(location):
        return urllib.request.urlopen(https_url(location), timeout=300)
    return open(location, "rb")


def read_bundle(bundle: str) -> dict:
    with open_location(bundle) as stream:
        contents = json.loads(stream.read())
    # other keys are for people, as in the workflows, but may be misspelled resources
    unknown = sorted(set(contents) - set(RESOURCES) - set(OTHER_KEYS))
    if unknown:
        print(f"{bundle}: keys that the workflows don't read: {unknown}", file=sys.stderr)
    return contents


def bundle_files(contents: dict, bundle: str) -> dict:
    """the bundle's files, the resources and the VCFs' indices, by file name, with their locations"""
    files = {}
    for key in RESOURCES:
        if contents.get(key):
            location = resolve(contents[key], bundle)
            locations = [location, location + ".tbi"] if key in VCF_RESOURCES else [location]
            for path in locations:
                if file_name(path) in files:
                    raise ValueError(f"{bundle}: two files named {file_name(path)}")
                files[file_name(path)] = path
    return files


def file_md5(path: str) -> str:
    md5 = hashlib.md5()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(CHUNK), b""):
            md5.update(chunk)
    return md5.hexdigest()


def download(location: str, destination: str, expected_md5: str | None):
    """download to a partial file, which becomes the destination only once it's complete, with the right MD5"""
    partial = destination + ".part"
    md5 = hashlib.md5()
    with open_location(location) as stream, open(partial, "wb") as output:
        for chunk in iter(lambda: stream.read(CHUNK), b""):
            md5.update(chunk)
            output.write(chunk)
    if expected_md5 is not None and md5.hexdigest() != expected_md5:
        os.remove(partial)
        raise ValueError(f"{location}: MD5 {md5.hexdigest()}, not the bundle's {expected_md5}")
    os.replace(partial, destination)


def download_bundle(bundle: str, directory: str) -> str:
    """Download a bundle's files into a directory and write there the bundle with their paths.  Returns its path."""
    contents = read_bundle(bundle)
    files = bundle_files(contents, bundle)
    md5s = contents.get("md5", {})
    os.makedirs(directory, exist_ok=True)
    for name, location in files.items():
        destination = os.path.join(directory, name)
        if os.path.exists(destination) and name in md5s and file_md5(destination) == md5s[name]:
            print(f"{name}: already downloaded", flush=True)
            continue
        print(f"{name}: downloading {location}", flush=True)
        download(location, destination, md5s.get(name))
    # the bundle with each resource's file name, which is its path relative to the bundle
    local = {key: file_name(resolve(value, bundle)) if key in RESOURCES else value for key, value in contents.items()}
    local_bundle = os.path.join(directory, file_name(bundle))
    with open(local_bundle, "w") as output:
        output.write(json.dumps(local, indent=4) + "\n")
    return local_bundle


def remote_md5(location: str) -> str | None:
    """the MD5 of a gs:// object, from the bucket's metadata, or of a local file; None if it doesn't exist"""
    if location.startswith("gs://"):
        bucket, _, name = location.removeprefix("gs://").partition("/")
        url = (
            f"https://storage.googleapis.com/storage/v1/b/{bucket}/o/{urllib.parse.quote(name, safe='')}?fields=md5Hash"
        )
        try:
            with urllib.request.urlopen(url, timeout=300) as response:
                return base64.b64decode(json.loads(response.read())["md5Hash"]).hex()
        except urllib.error.HTTPError as error:
            if error.code == 404:
                return None
            raise
    if is_url(location):
        raise ValueError(f"{location}: only gs:// URLs and local files can be checked without downloading")
    return file_md5(location) if os.path.exists(location) else None


def check_bundle(bundle: str) -> list[str]:
    """the problems of a bundle: files that don't exist or don't have its MD5s"""
    contents = read_bundle(bundle)
    md5s = contents.get("md5", {})
    problems = []
    for name, location in bundle_files(contents, bundle).items():
        md5 = remote_md5(location)
        if md5 is None:
            problems.append(f"{bundle}: {location} doesn't exist")
        elif name not in md5s:
            problems.append(f"{bundle}: no MD5 of {name}")
        elif md5 != md5s[name]:
            problems.append(f"{bundle}: {location} has MD5 {md5}, not the bundle's {md5s[name]}")
    return problems


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="check the bundles' files without downloading them")
    parser.add_argument("arguments", nargs="+", help="<bundle> <directory>, or with --check, bundles")
    args = parser.parse_args(argv)
    if args.check:
        problems = [problem for bundle in args.arguments for problem in check_bundle(bundle)]
        print("\n".join(problems) if problems else f"{len(args.arguments)} bundles checked")
        return 1 if problems else 0
    if len(args.arguments) != 2:
        parser.error("give a bundle and a directory")
    print(download_bundle(*args.arguments))
    return 0


if __name__ == "__main__":
    sys.exit(main())
