"""The entire closed-loop workload. Only the renderer needs the MLX environment."""

from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = json.loads((HERE / "sources.json").read_text())
REPO = "mlx-community/Qwen3.5-4B-4bit"
SNAPSHOT = "0e7ffd5c629ef7719d4cbc04069232580bfa9d9c"
MIB = 1024**2
# Two independent documents per length across runs. Repeat each under reversed order.
SEEDS = (29, 73, 29, 73)


@dataclasses.dataclass(frozen=True)
class Config:
    name: str
    count: int = 48
    clients: int = 4
    step: int = 512
    cap_mib: int = 3072
    slots: int = 10
    unique: bool = False
    cancel: bool = False


CASES = {
    c.name: c
    for c in (
        Config("mixed"),
        Config("pressure", cap_mib=512),
        Config("unique", unique=True),
        Config("serial", count=24, clients=1),
        Config("wide", count=24, step=8192),
        Config("interrupt", count=24, cap_mib=768, cancel=True),
        Config("smoke", count=8, cap_mib=768, cancel=True),
    )
}


def schedule(plan):
    if plan == "smoke":
        names, blocks = ["smoke"], 1
    elif plan == "primary":
        names, blocks = ["mixed", "pressure", "unique"], 4
    elif plan == "controls":
        names, blocks = ["serial", "wide", "interrupt"], 2
    else:
        raise ValueError(plan)
    for block in range(blocks):
        for name in names[block % len(names) :] + names[: block % len(names)]:
            order = ["main", "revised"]
            if (int(block in (1, 2)) + names.index(name)) % 2:
                order.reverse()
            for variant in order:
                yield name, block, variant


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def code_hashes():
    return {
        n: sha(HERE / n) for n in ("design.py", "drive.py", "suite.py", "sources.json")
    }


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(tokens):
    return hashlib.sha256(",".join(map(str, tokens)).encode("ascii")).hexdigest()


def shared(a, b):
    return next(
        (i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b))
    )


# Four distinct long document sizes, interleaved with shorter one-off requests.
# Questions have a unique identifier. Only the reports recur.
ORDER = "ABACADABACAD"
SIZES = {"A": 4140, "B": 2500, "C": 6150, "D": 3150}
QUESTIONS = (
    "Summarize the delay pattern and suggest one change.",
    "Compare the first and last recorded observations.",
    "Which section should be reviewed first? Use the measurements.",
    "What cannot be concluded from these measurements? Give an example.",
    "Describe the sampling procedure and one limitation.",
    "List the measurements included in a record and give their units.",
)


def spec(i, seed, cfg):
    group, place = divmod(i, 4)
    if place == 3:
        key, length = f"short-{group}", (280, 790, 1310)[group % 3]
    else:
        key = ORDER[(3 * group + place) % len(ORDER)]
        length = SIZES[key]
    if cfg.unique:
        key = f"other-{i}"
    return {
        "index": i,
        "doc": key,
        "size": length,
        "question": (seed + 5 * i) % len(QUESTIONS),
        "limit": (32, 16, 48, 24, 16, 32)[i % 6],
        "cancel_after": 4 if cfg.cancel and i % 6 == 2 else None,
    }


def report(tok, seed, key, length):
    import random

    rng = random.Random(f"reports-{seed}-{key}")
    names = ("Cedar", "Laurel", "Spruce", "Alder", "Birch", "Aspen")
    text = [f"File {key} / series {seed}. Sampling log for a regional parcel service."]
    for n in range(1, length // 30 + 4):
        hour = rng.randrange(24)
        stops = rng.randrange(8, 86)
        delay = rng.randrange(1, 40)
        text.append(
            f"Section {n}. The {rng.choice(names)} depot logged {stops} stops at {hour:02d}:00, "
            f"with {delay} minutes of delay. The shift supervisor checked "
            f"{rng.randint(1, stops)} delivery records against the transit schedule."
        )
    ids = tok.encode("\n".join(text), add_special_tokens=False)
    require(len(ids) >= length, "short report")
    return tok.decode(ids[:length])


def render(tok, cfg, seed):
    from mlx_lm.server_v2 import settings
    from mlx_lm.server_v2.chat import rendering

    pool, prompts, metadata = {}, [], []
    for i in range(cfg.count):
        row = spec(i, seed, cfg)
        key = row["doc"]
        if key not in pool:
            pool[key] = report(tok, seed, key, row["size"])
        question = QUESTIONS[row["question"]]
        text = f"{pool[key]}\n\nRequest {100 + i}. {question}"
        req = rendering.from_messages(
            tok,
            [{"role": "user", "content": text}],
            params=settings.GenerationParams(max_tokens=row["limit"], temperature=0.0),
            template_kwargs={"enable_thinking": False},
        )
        common = max((shared(r.tokens, req.tokens) for r in prompts), default=0)
        require(common < len(req.tokens) - 1, "duplicate follow-up")
        require(not cfg.unique or common < 64, "novel-document control shares a report")
        row.update(
            prompt_hash=digest(req.tokens),
            n=len(req.tokens),
            shared=common,
            checkpoints=[[p, k.value] for p, k in req.checkpoints],
        )
        metadata.append(row)
        prompts.append(req)
    return prompts, metadata
