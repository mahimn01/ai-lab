"""Read raw records in place, or stage only the data from the adjacent release."""

from __future__ import annotations

import tempfile
import zipfile
from contextlib import contextmanager
from pathlib import Path, PurePosixPath

from design import HERE, require, sha

BUNDLE = "mlx-lm-2154-serving-57c68c9"


def stage(bundle, dest, checkout):
    prefix = BUNDLE + "/serving/"
    seen = set()
    with zipfile.ZipFile(bundle) as z:
        for entry in z.infolist():
            if not entry.filename.startswith(prefix):
                continue
            sub = PurePosixPath(entry.filename[len(prefix) :])
            require(
                not sub.is_absolute() and ".." not in sub.parts, "unsafe archive path"
            )
            if len(sub.parts) == 1 and sub.suffix in (".py", ".txt"):
                require(
                    (checkout / sub).read_bytes() == z.read(entry),
                    "changed study code " + str(sub),
                )
            if not sub.parts or sub.parts[0] not in (
                "results",
                "replication",
                "replication.csv",
            ):
                continue
            require(
                sub.suffix in (".json", ".jsonl", ".csv") and sub not in seen,
                "invalid record",
            )
            seen.add(sub)
            target = dest / sub
            target.parent.mkdir(parents=True, exist_ok=True)
            blob = z.read(entry)
            if sub.name == "replication.csv" or (
                sub.parts[0] == "results" and len(sub.parts) == 3
            ):
                require(
                    (checkout / sub).read_bytes() == blob, "changed summary " + str(sub)
                )
            target.write_bytes(blob)
    require(bool(seen), "no records in bundle")


@contextmanager
def records():
    # The standalone download is already unpacked. The Git checkout keeps one
    # compressed copy of the raw traces and browsable copies of the summaries.
    if (HERE / "replication").is_dir():
        yield HERE
        return
    bundle = HERE.parent / (BUNDLE + ".zip")
    checksum = HERE.parent / (BUNDLE + ".zip.sha256")
    require(
        bundle.is_file() and checksum.is_file(), "unpack the complete serving download"
    )
    require(sha(bundle) == checksum.read_text().split()[0], "serving ZIP mismatch")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        stage(bundle, root, HERE)
        yield root
