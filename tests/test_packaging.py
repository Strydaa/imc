import argparse
import re
import tomllib
from pathlib import Path
from urllib.parse import unquote

import pytest

import imc
from imc import cli

ROOT = Path(__file__).resolve().parent.parent
NOT_PRESERVED = (
    "original row order",
    "Parquet file metadata",
    "pandas index",
    "other columns of the neuron CSV",
)


@pytest.fixture(scope="module")
def project():
    return tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]


@pytest.fixture(scope="module")
def readme():
    return (ROOT / "README.md").read_text(encoding="utf-8")


def test_package_version_matches_pyproject(project):
    assert imc.__version__ == project["version"]


def test_license_file_is_mit():
    text = (ROOT / "LICENSE").read_text(encoding="utf-8")
    assert text.startswith("MIT License")
    assert "Permission is hereby granted, free of charge" in text
    assert "Copyright (c) 2026" in text


def test_pyproject_declares_readme_license_and_author(project):
    assert project["readme"] == "README.md"
    assert project["license"] == "MIT"
    assert project["license-files"] == ["LICENSE"]
    assert project["authors"] == [{"email": "yusufibrahimdemir05@gmail.com"}]
    assert project["description"] == "Lossless, queryable connectome codec"
    assert project["requires-python"] == ">=3.12"


def subcommands():
    parser = cli.build_parser()
    action = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    return sorted(action.choices)


def test_readme_documents_every_cli_command(readme):
    commands = subcommands()
    assert commands == ["bench", "compress", "decompress", "info", "query", "verify"]
    for command in commands:
        assert f"imc {command}" in readme


@pytest.mark.parametrize("phrase", NOT_PRESERVED)
def test_readme_says_what_is_not_preserved(readme, phrase):
    assert phrase in readme


def test_readme_links_point_to_existing_files(readme):
    targets = re.findall(r"\]\(([^)\s]+)\)", readme)
    local = [unquote(t.split("#")[0]) for t in targets if not t.startswith(("http", "#", "mailto"))]
    assert "bench/RESULTS.md" in local and "LICENSE" in local
    for target in local:
        assert (ROOT / target).exists(), target


def test_readme_says_the_data_is_not_distributed(readme):
    assert "does not distribute" in readme or "not included" in readme
