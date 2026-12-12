"""Shared provenance and locked GitHub sources for upstream experiments."""
import hashlib
import json
import platform
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "artifacts" / "upstream"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def source(config):
    """Verify GitHub's commit comment and the files used by this checkout."""
    repo, sha = config["repository"], config["revision"]
    name = repo.split("/")[-1]
    UPSTREAM.mkdir(parents=True, exist_ok=True)
    archive = UPSTREAM / (name + ".zip")
    if not archive.exists():
        url = f"https://codeload.github.com/{repo}/zip/{sha}"
        with tempfile.TemporaryDirectory(dir=UPSTREAM) as folder:
            download = Path(folder) / "source.zip"
            urllib.request.urlretrieve(url, download)
            with zipfile.ZipFile(download) as z:
                if z.comment.decode() != sha:
                    raise ValueError("Unexpected upstream revision")
            download.replace(archive)
    with zipfile.ZipFile(archive) as z:
        if z.comment.decode() != sha:
            raise ValueError(f"Unexpected commit in {archive}")
        folder = UPSTREAM / z.namelist()[0].split("/")[0]
        if not folder.exists():
            with tempfile.TemporaryDirectory(dir=UPSTREAM) as temp:
                z.extractall(temp)
                (Path(temp) / folder.name).rename(folder)
        for item in z.infolist():
            if not item.is_dir() and (UPSTREAM / item.filename).read_bytes() != z.read(item):
                raise ValueError(f"Modified upstream file: {item.filename}")
    return folder


def provenance(config, packages):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()

    if git("status", "--porcelain"):
        raise RuntimeError("Commit code and configs before starting a recorded experiment")
    return {
        "git_sha": git("rev-parse", "HEAD"),
        "dirty": False,
        "started_utc": datetime.now(timezone.utc).isoformat(),
        # sys.argv resolves -m to a file path, which can change import semantics on replay.
        "command": subprocess.list2cmdline([sys.executable, *sys.orig_argv[1:]]),
        "cwd": str(Path.cwd()),
        "config": config,
        "python": sys.version,
        "platform": platform.platform(),
        "versions": {p: version(p) for p in packages},
    }
