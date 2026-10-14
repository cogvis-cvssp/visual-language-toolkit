"""Snapshot comparison for deterministic writers (see docs/testing.md).

Usage in a test::

    def test_eaf_output(snapshot, tmp_path):
        path = write_eaf(segments, tmp_path / "out.eaf")
        snapshot.check(path.read_text(), "elan/basic.eaf", normalize=[EAF_DATE])

Expected files live under ``tests/snapshots/``. To regenerate after an intended
output change, run ``pytest --update-snapshots`` and review the diff like code.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from pathlib import Path

SNAPSHOT_DIR = Path(__file__).parent / "snapshots"

Normalizer = Callable[[str], str]


def sub(pattern: str, replacement: str, flags: int = 0) -> Normalizer:
    rx = re.compile(pattern, flags)
    return lambda text: rx.sub(replacement, text)


# Volatile values that legitimately differ between runs.
EAF_DATE = sub(r'DATE="[^"]*"', 'DATE="<DATE>"')
JSON_TIMESTAMP = sub(r'("(?:converted_at|created_at|DATE)": )"[^"]*"', r'\1"<TIMESTAMP>"')


# Media URLs are made absolute against the CWD by the writers (and the separator
# differs by platform), so keep only the file name.
MEDIA_URL = sub(r'(MEDIA_URL=")[^"]*?([^/\\"]+)"', r'\1<MEDIA>/\2"')


def round_floats(sig: int = 6) -> Normalizer:
    """Round long floats to ``sig`` significant figures.

    Keeps snapshots stable across last-digit numpy/scipy/BLAS differences while
    still pinning every value, so a real change shows up in the diff.
    """
    rx = re.compile(r"-?\d+\.\d{7,}(?:[eE][-+]?\d+)?|-?\d+\.\d+[eE][-+]?\d+")

    def _round(text: str) -> str:
        return rx.sub(lambda m: f"{float(m.group()):.{sig}g}", text)

    return _round


def replace_path(path: str | Path, token: str = "<TMP>") -> Normalizer:
    """Replace an absolute directory (in native, POSIX and file-URI forms)."""
    p = Path(path)
    variants = sorted({str(p), p.as_posix(), p.as_uri()}, key=len, reverse=True)

    def _replace(text: str) -> str:
        for v in variants:
            text = text.replace(v, token)
        return text

    return _replace


def h5_header(path: str | Path) -> str:
    """Text dump of an H5 file's root attrs and dataset layout (name, shape,
    dtype), without array values: pins the schema a writer produces."""
    import h5py

    def _fmt(v) -> str:
        v = v.tolist() if hasattr(v, "tolist") else v
        return repr(v.decode() if isinstance(v, bytes) else v)

    lines = ["[attrs]"]
    with h5py.File(path, "r") as f:
        lines += [f"{k} = {_fmt(f.attrs[k])}" for k in sorted(f.attrs)]
        lines.append("[datasets]")
        f.visititems(
            lambda name, obj: (
                lines.append(f"{name} {obj.shape} {obj.dtype}")
                if isinstance(obj, h5py.Dataset)
                else None
            )
        )
    return "\n".join(lines) + "\n"


class Snapshot:
    def __init__(self, update: bool = False):
        self.update = update

    def check(self, actual: str, name: str, normalize: Iterable[Normalizer] = ()) -> None:
        for fn in normalize:
            actual = fn(actual)
        actual = actual.replace("\r\n", "\n")
        path = SNAPSHOT_DIR / name

        if self.update:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(actual, encoding="utf-8", newline="\n")
            return

        assert path.exists(), (
            f"No snapshot {path.relative_to(SNAPSHOT_DIR.parent)}. "
            "Run `pytest --update-snapshots` to create it, then review it."
        )
        expected = path.read_text(encoding="utf-8")
        if actual != expected:
            import difflib

            diff = "".join(
                difflib.unified_diff(
                    expected.splitlines(keepends=True),
                    actual.splitlines(keepends=True),
                    fromfile=f"snapshots/{name}",
                    tofile="actual",
                )
            )
            raise AssertionError(
                f"Output differs from snapshots/{name}. If the change is intended, run "
                f"`pytest --update-snapshots` and review the diff.\n{diff}"
            )
