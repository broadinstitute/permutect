"""
Checks that the console scripts in pyproject.toml and the README agree with the code and the files in the repo, that
the .dockerignore agrees with the Dockerfile, and that Permutect's code imports none of the dev dependencies.
"""

import ast
import importlib
import os
import re

import pytest

from permutect.test.test_file_names import test_dir

tomllib = pytest.importorskip("tomllib")  # from Python 3.11

REPO_DIR = os.path.abspath(os.path.join(test_dir, "..", ".."))


def pyproject() -> dict:
    with open(os.path.join(REPO_DIR, "pyproject.toml"), "rb") as file:
        return tomllib.load(file)


def console_scripts() -> dict:
    return pyproject()["project"]["scripts"]


def readme() -> str:
    with open(os.path.join(REPO_DIR, "README.md")) as file:
        return file.read()


def test_console_scripts_point_to_functions():
    for name, entry_point in console_scripts().items():
        module_name, function_name = entry_point.split(":")
        module = importlib.import_module(module_name)  # ModuleNotFoundError for a deleted tool
        assert callable(getattr(module, function_name, None)), f"{name}: {entry_point} is not a function"


def test_code_imports_no_dev_dependency():
    # the dev dependencies, such as scipy for the tests' reference distributions, are in neither the docker image nor the
    # Bioconda package
    dev = {
        re.split(r"[^\w-]", requirement)[0] for requirement in pyproject()["project"]["optional-dependencies"]["dev"]
    }
    package_dir = os.path.join(REPO_DIR, "permutect")
    imports = []
    for directory, _, files in os.walk(package_dir):
        if os.path.relpath(directory, package_dir).split(os.sep)[0] == "test":
            continue
        for file in (file for file in files if file.endswith(".py")):
            path = os.path.join(directory, file)
            with open(path) as source:
                for node in ast.walk(ast.parse(source.read(), path)):
                    if isinstance(node, ast.Import):
                        imports += [(path, alias.name) for alias in node.names]
                    elif isinstance(node, ast.ImportFrom) and node.level == 0:
                        imports.append((path, node.module))
    assert imports
    dev_imports = [(os.path.relpath(path, REPO_DIR), name) for path, name in imports if name.split(".")[0] in dev]
    assert not dev_imports, f"imports of dev dependencies: {dev_imports}"


def test_readme_lists_the_console_scripts():
    match = re.search(r"This installs the command line tools \(([^)]*)\)", readme())
    assert match is not None, "the README no longer lists the command line tools"
    assert set(re.findall(r"`(\w+)`", match.group(1))) == set(console_scripts())


def test_readme_sections_about_files_name_files_that_exist():
    # a heading that is a single file name or path, eg "## pyproject.toml" or "## scripts/permutect.wdl"
    file_headings = [heading for heading in re.findall(r"^#+ (\S+)$", readme(), re.M) if "." in heading]
    assert file_headings, "no README sections about files found"
    missing = [heading for heading in file_headings if not os.path.exists(os.path.join(REPO_DIR, heading))]
    assert not missing, f"README sections about files that don't exist: {missing}"


def test_docker_build_context_is_only_what_the_dockerfile_copies():
    # a COPY of something the .dockerignore leaves out would fail the build, and anything else not left out is sent to
    # the build for nothing.  A COPY --from copies from another build stage, not from the build context.
    with open(os.path.join(REPO_DIR, "Dockerfile")) as file:
        copy_lines = [line.split()[1:-1] for line in file if line.startswith("COPY ") and "--from=" not in line]
    copied = {source.rstrip("/") for sources in copy_lines for source in sources if not source.startswith("--")}
    with open(os.path.join(REPO_DIR, ".dockerignore")) as file:
        patterns = [line.strip() for line in file if line.strip() and not line.startswith("#")]
    assert patterns[0] == "*"
    assert {pattern[1:].rstrip("/") for pattern in patterns if pattern.startswith("!")} == copied
