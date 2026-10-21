"""The generated annotation corpus must match the schemas shipped in the package.

The corpus is not distributed (it is derived from licence-restricted data), so these
tests run in the ``integration`` tier against a locally generated copy: the directory
named by ``SLTK_ANNOTATION_ROOT``, else the in-package ``sltk/data/annotations/v1.0``.
Every manifest is validated, plus a deterministic sample of annotation files from each
dataset (validating all of them on every run is too slow).
"""

import json
import os
from pathlib import Path

import jsonschema
import pytest

ANNOTATIONS = Path(__file__).parents[1] / "sltk" / "data" / "annotations"
SCHEMA_DIR = ANNOTATIONS / "schema"
CORPUS = Path(os.environ.get("SLTK_ANNOTATION_ROOT") or ANNOTATIONS / "v1.0")
SAMPLE_PER_DATASET = 40


def _validator(name):
    schema = json.loads((SCHEMA_DIR / name).read_text(encoding="utf-8"))
    cls = jsonschema.validators.validator_for(schema)
    cls.check_schema(schema)
    return cls(schema, format_checker=cls.FORMAT_CHECKER)


ANNOTATION_VALIDATOR = _validator("sltk_annotation_v1.0.schema.json")
MANIFEST_VALIDATOR = _validator("manifest.schema.json")

DATASETS = sorted(p.name for p in CORPUS.iterdir() if p.is_dir()) if CORPUS.is_dir() else []

integration = pytest.mark.integration


def _sample_files(dataset_dir: Path, n: int) -> list[Path]:
    """Evenly spaced, deterministic sample of annotation files (manifest excluded)."""
    names = sorted(
        e.name
        for e in os.scandir(dataset_dir)
        if e.name.endswith(".json") and e.name != "manifest.json"
    )
    if len(names) <= n:
        return [dataset_dir / name for name in names]
    step = len(names) / n
    return [dataset_dir / names[int(i * step)] for i in range(n)]


# Known defect, tracked by test_timestamps_are_valid_iso8601 below: timestamps are
# written as "...+00:00Z" (invalid ISO 8601). Excluded here so the rest of the
# schema is still enforced.
TIMESTAMP_FIELDS = {"converted_at", "created_at"}


def _is_known_timestamp_error(error) -> bool:
    return error.validator == "format" and error.path and error.path[-1] in TIMESTAMP_FIELDS


def _errors(validator, path: Path, include_known_timestamp: bool = False) -> list[str]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return [
        f"{path.relative_to(CORPUS)}: {'/'.join(map(str, e.absolute_path)) or '<root>'}: {e.message}"
        for e in validator.iter_errors(data)
        if include_known_timestamp or not _is_known_timestamp_error(e)
    ]


def test_date_time_format_is_actually_checked():
    """jsonschema skips "format": "date-time" unless rfc3339-validator is installed.
    Without this guard the schema tests would pass while ignoring timestamps."""
    assert "date-time" in ANNOTATION_VALIDATOR.format_checker.checkers
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(
            "2026-01-28T12:01:09+00:00Z",
            {"type": "string", "format": "date-time"},
            format_checker=ANNOTATION_VALIDATOR.format_checker,
        )


@integration
def test_corpus_has_datasets():
    assert DATASETS, (
        f"no datasets under {CORPUS}; generate them with scripts/convert_all_annotations.py "
        "or set SLTK_ANNOTATION_ROOT"
    )


@integration
@pytest.mark.parametrize("dataset", DATASETS)
def test_manifest_matches_schema(dataset):
    manifest = CORPUS / dataset / "manifest.json"
    assert manifest.exists(), f"{dataset} has no manifest.json"
    errors = _errors(MANIFEST_VALIDATOR, manifest)
    assert not errors, "\n".join(errors)


@integration
@pytest.mark.parametrize("dataset", DATASETS)
def test_sampled_annotations_match_schema(dataset):
    files = _sample_files(CORPUS / dataset, SAMPLE_PER_DATASET)
    assert files, f"{dataset} has no annotation files"
    errors = [err for f in files for err in _errors(ANNOTATION_VALIDATOR, f)]
    assert not errors, f"{len(errors)} schema violations:\n" + "\n".join(errors[:20])


@integration
@pytest.mark.parametrize("dataset", DATASETS)
def test_sampled_annotations_belong_to_their_dataset(dataset):
    for f in _sample_files(CORPUS / dataset, SAMPLE_PER_DATASET):
        data = json.loads(f.read_text(encoding="utf-8"))
        assert data["dataset"].replace("-", "_") == dataset.replace("-", "_"), f


@integration
@pytest.mark.xfail(
    strict=True,
    reason="Known defect: timestamps are written as '...+00:00Z' (invalid ISO 8601). "
    "When this passes, remove this xfail and the TIMESTAMP_FIELDS exclusion above.",
)
@pytest.mark.parametrize("dataset", DATASETS)
def test_timestamps_are_valid_iso8601(dataset):
    files = [CORPUS / dataset / "manifest.json"]
    files += _sample_files(CORPUS / dataset, SAMPLE_PER_DATASET)
    validators = [MANIFEST_VALIDATOR] + [ANNOTATION_VALIDATOR] * (len(files) - 1)
    errors = [
        err
        for v, f in zip(validators, files)
        for err in _errors(v, f, include_known_timestamp=True)
    ]
    assert not errors, "\n".join(errors[:10])
