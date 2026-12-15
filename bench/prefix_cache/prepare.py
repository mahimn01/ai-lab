"""Make isolated MLX-LM source directories from two fetched Git objects."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import shutil
import subprocess
import tarfile
from pathlib import Path

VARIANTS = Path(__file__).resolve().parent / "variants"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def extract(repo, revision, target, version):
    # git archive reads the supplied commit without touching the checkout or index.
    raw = subprocess.check_output(
        ["git", "-C", str(repo), "archive", "--format=tar", revision]
    )
    target.mkdir()
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:") as archive:
        archive.extractall(target, filter="data")
    # setuptools-scm creates this ignored module when installing from a Git checkout.
    (target / "mlx_lm" / "_version.py").write_text(f"__version__ = {version!r}\n")


def prepare(repo, dest):
    manifest = json.loads((VARIANTS / "sources.json").read_text())
    commits = manifest["commits"]
    for revision in commits.values():
        subprocess.run(
            ["git", "-C", str(repo), "cat-file", "-e", revision + "^{commit}"],
            check=True,
        )
    for name, value in manifest["patches"].items():
        if digest(VARIANTS / name) != value:
            raise ValueError(f"Patch checksum mismatch in {name}")
    dest = dest.resolve()
    dest.mkdir(parents=True, exist_ok=False)
    extract(repo, commits["main"], dest / "main", "0.32.2.dev29+gc99e51b")
    extract(repo, commits["original"], dest / "original", "0.32.2.dev27+g37aac53")
    for base, name, diff in (
        ("main", "integrated", "01-integrated.patch"),
        ("integrated", "revised", "02-revised.patch"),
        ("revised", "natural", "03-natural.patch"),
    ):
        tree = dest / name
        shutil.copytree(dest / base, tree, symlinks=True)
        env = dict(os.environ, GIT_CEILING_DIRECTORIES=str(dest))
        for key in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"):
            env.pop(key, None)
        subprocess.run(
            ["git", "apply", "--no-index", str(VARIANTS / diff)],
            cwd=tree,
            env=env,
            check=True,
        )
    for name, files in manifest["files"].items():
        for path, expected in files.items():
            if digest(dest / name / path) != expected:
                raise ValueError(
                    f"{name} does not match the measured version of {path}"
                )
        print(f"Verified {name}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "repository", type=Path, help="MLX-LM Git clone with both commits fetched"
    )
    p.add_argument("destination", type=Path, help="New output directory")
    args = p.parse_args()
    prepare(args.repository, args.destination)


if __name__ == "__main__":
    main()
