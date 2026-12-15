"""Deterministic public inputs. The token-position tests do not use chat templates."""

import hashlib

PARAGRAPH = (
    "A service reads a report in blocks. A stored checkpoint can save work "
    "when a second reader asks about the same passage. The service has a "
    "fixed cache budget, so later entries may displace older ones. "
    "A diagnostic run records elapsed time, retained bytes and output tokens."
)


def digest(ids):
    return hashlib.sha256(",".join(map(str, ids)).encode("ascii")).hexdigest()


def common_length(left, right):
    return next(
        (i for i, (a, b) in enumerate(zip(left, right)) if a != b),
        min(len(left), len(right)),
    )


def document(tokenizer, size):
    encode = lambda s: tokenizer.encode(s, add_special_tokens=False)
    count = size // len(encode(PARAGRAPH)) + 3
    ids = encode("".join(f"Section {i}. {PARAGRAPH}\n" for i in range(count)))
    if len(ids) < size:
        raise ValueError("Document was shorter than requested")
    return list(ids[:size])


def pair(tokenizer, shared, *, length=None):
    """Hold length fixed for edit experiments, or place a question after a document."""
    prefix = document(tokenizer, shared)
    tail = [] if length is None else document(tokenizer, length - shared)
    left = tokenizer.encode(
        " Why keep snapshots? Explain in a sentence.", add_special_tokens=False
    )
    right = tokenizer.encode(
        " What does a diagnostic run record? Be specific.", add_special_tokens=False
    )
    if length is not None:
        if not 0 <= shared < length:
            raise ValueError("An edit must precede the end of the input")
        tail[-min(len(right), len(tail)) :] = right[-len(tail) :]
        left, right = [left[0], *tail[1:]], [right[0], *tail[1:]]
    a, b = prefix + list(left), prefix + list(right)
    if common_length(a, b) != shared:
        raise AssertionError("Tokenizer did not produce the intended prefix")
    return a, b


def chat_pair(tokenizer, size):
    """A five-turn transcript. Only the last question changes."""
    doc = tokenizer.decode(document(tokenizer, size))
    messages = [
        {"role": "system", "content": "Answer the question using the report."},
        {"role": "user", "content": "Read this report.\n" + doc},
        {"role": "assistant", "content": "I have read it."},
        {"role": "user", "content": "What does the service read?"},
        {"role": "assistant", "content": "A report in blocks."},
        {"role": "user", "content": "What can save work?"},
        {"role": "assistant", "content": "A stored checkpoint."},
        {"role": "user", "content": "Can a later entry displace an earlier one?"},
        {"role": "assistant", "content": "Yes, because the budget is fixed."},
    ]
    return [
        messages + [{"role": "user", "content": question}]
        for question in (
            "Which resource is limited?",
            "What does the diagnostic run measure?",
        )
    ]
