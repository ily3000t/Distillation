"""Immutable, atomically published units of work for the long PPO sweep."""
import json
import tempfile
from contextlib import contextmanager
from pathlib import Path

from scripts.repro_common import sha256, write_json


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def lines(path, data):
    with path.open("x", encoding="utf-8") as fp:
        for item in data:
            print(json.dumps(item, allow_nan=False), file=fp)


def point(folder, kind, label, step):
    return folder / kind / label / f"{step:09d}"


def completed(folder, kind, label, every):
    parent = folder / kind / label
    steps = sorted(int(p.name) for p in parent.glob("[0-9]*") if p.name.isdigit())
    if steps != [every * (i + 1) for i in range(len(steps))]:
        raise ValueError(f"Noncontiguous steps in {parent}")
    return steps


@contextmanager
def publish(dest, **metadata):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        raise FileExistsError(dest)
    stage = Path(tempfile.mkdtemp(prefix=".pending-", dir=dest.parent))
    yield stage
    files = {p.name: sha256(p) for p in stage.iterdir()}
    write_json(stage / "done.json", dict(metadata, files=files))
    stage.rename(dest)


def verify(dest, **expected):
    meta = read(dest / "done.json")
    if any(meta.get(k) != v for k, v in expected.items()):
        raise ValueError(f"Unexpected checkpoint identity {dest}")
    files = meta["files"]
    if (set(files) != {p.name for p in dest.iterdir()} - {"done.json"}
            or any(sha256(dest / k) != v for k, v in files.items())):
        raise ValueError(f"Checksum mismatch {dest}")
    return meta
