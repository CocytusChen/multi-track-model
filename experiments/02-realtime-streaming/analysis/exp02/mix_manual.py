"""Shared post-selection exclusions for the P2v2 dry run and export."""
import hashlib
import json
from pathlib import Path
import random


CHAT_SEED = 20261123  # rtstream.p3_chat_mix's mix assembly seed


def chat_sample(chat, n):
    chat = list(chat)
    random.Random(CHAT_SEED).shuffle(chat)
    return chat[:n]


def manual_key(row):
    return row["task"], row["source"], row["id"]


def load_manual(path):
    path = Path(path).absolute()
    data = path.read_bytes()
    entries = {"streaming": {}, "chat": {}}
    ids = set()
    fields = {"task", "source", "id", "kind", "reason"}
    for line in data.splitlines():
        row = json.loads(line)
        if not isinstance(row, dict) or row.keys() != fields or any(not isinstance(v, str) or not v for v in row.values()):
            raise ValueError(f"Invalid manual exclusion in {path}: {row}")
        kind = row["kind"]
        source_ok = (row["task"] == row["source"] == "chat" if kind == "chat"
                     else row["source"] in ("old_p2", "new_p2v2") and row["task"] != "chat")
        if kind not in entries or not source_ok or row["id"] in ids or row["id"].endswith("#branch"):
            raise ValueError(f"Invalid or duplicate manual exclusion in {path}: {row}")
        entries[kind][manual_key(row)] = row
        ids.add(row["id"])
    return dict(path=str(path), sha256=hashlib.sha256(data).hexdigest()), entries


def apply_manual(path, kept, branches, chat):
    """Drop exactly the declared selections and any branches of those episodes."""
    metadata, entries = load_manual(path)
    drop_stream = entries["streaming"]
    drop_chat = entries["chat"]
    chat_key = lambda r: ("chat", "chat", r["id"])
    missing = (drop_stream.keys() - {x[:3] for x in kept}) | (drop_chat.keys() - {chat_key(r) for r in chat})
    if missing:
        raise ValueError(f"Manual exclusions absent from the original selection: {sorted(missing)}")
    dropped = dict(
        streaming=list(drop_stream.values()),
        branch=[dict(drop_stream[key], kind="branch", id=key[2] + "#branch") for key in branches if key in drop_stream],
        chat=list(drop_chat.values()),
    )
    return ([x for x in kept if x[:3] not in drop_stream], [x for x in branches if x not in drop_stream],
            [r for r in chat if chat_key(r) not in drop_chat], dict(metadata, dropped=dropped))
