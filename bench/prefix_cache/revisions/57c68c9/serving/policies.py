"""Run a balanced, exploratory comparison on the PR source."""

import argparse
from pathlib import Path

from design import HERE
from diagnose import run


def jobs():
    for which in ("aligned", "before", "after"):
        yield which, "boundaries", 0
    for block in range(2):
        order = ["aligned", "before", "after"]
        if block:
            order.reverse()
        for which in order:
            yield which, "mixed", block
        for which in ["before", "aligned"] if not block else ["aligned", "before"]:
            yield which, "unique", block


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--trees", required=True, type=Path)
    cli.add_argument("--reference", required=True, type=Path)
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--resume", action="store_true")
    args = cli.parse_args()
    for policy, case, block in jobs():
        run(
            args,
            "revised",
            args.out / f"{case}-{block}-{policy}.json",
            [HERE / "policy.py", policy, case, str(block)],
        )
