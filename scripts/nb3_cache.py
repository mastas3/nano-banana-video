"""Content-addressed store for finished film parts, and the hashes that name them."""

from __future__ import annotations

import ast
import contextlib
import hashlib
import json
import os
import shutil
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def digest(value):
    """SHA-256 of a JSON value, independent of key order."""
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode("utf8")).hexdigest()


def stamp(path):
    info = os.stat(path)
    return info.st_size, info.st_mtime_ns


class Hashes:
    """Hash each file once per run and notice if it changes afterwards."""

    def __init__(self):
        self.known = {}

    def __call__(self, path):
        path = Path(path)
        if path not in self.known:
            seen = stamp(path)
            total = hashlib.sha256()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(1 << 20), b""):
                    total.update(block)
            self.known[path] = total.hexdigest(), seen
        return self.known[path][0]

    def recheck(self, paths):
        """A part drawn while its inputs were being saved must not enter the cache."""
        for path in paths:
            if path in self.known and (not path.is_file() or stamp(path) != self.known[path][1]):
                raise ValueError(f"{path.name} changed while the film was being drawn, run the command again")


def engine(*modules, folder=HERE):
    """Every local source file these modules can load, found by following their imports."""
    found, todo = {}, list(modules)
    while todo:
        name = todo.pop()
        file = Path(folder) / (name + ".py")
        if name in found or not file.is_file():
            continue
        found[name] = file
        for node in ast.walk(ast.parse(file.read_bytes())):
            if isinstance(node, ast.Import):
                todo += [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                todo.append(node.module)
    return {file.name: file for _, file in sorted(found.items())}


class Cache:
    """One data file and one JSON receipt per key.

    The receipt holds the checksum and is written last, so a part exists only
    once it is complete. A part that fails its checksum counts as absent.
    """

    def __init__(self, root):
        self.root = Path(root)
        self.checked = {}

    def _receipt(self, key):
        return self.root / "parts" / key[:2] / (key + ".json")

    def look(self, key):
        """Return ("ready", file, meta), ("missing", None, None) or ("damaged", None, None)."""
        if key in self.checked:
            return self.checked[key]
        receipt = self._receipt(key)
        try:
            note = json.loads(receipt.read_text(encoding="utf8"))
            file = receipt.with_suffix(note["suffix"])
            good = file.stat().st_size == note["size"] and Hashes()(file) == note["sha256"]
            state = ("ready", file, note["meta"]) if good else ("damaged", None, None)
        except FileNotFoundError:
            state = ("damaged" if receipt.exists() else "missing", None, None)
        except (ValueError, KeyError, TypeError, OSError):
            state = ("damaged", None, None)
        if state[0] == "ready":
            self.checked[key] = state
        return state

    def put(self, key, file, meta):
        """Move a finished file into the cache."""
        file, receipt = Path(file), self._receipt(key)
        receipt.parent.mkdir(parents=True, exist_ok=True)
        note = {"suffix": file.suffix, "size": file.stat().st_size, "sha256": Hashes()(file), "meta": meta}
        draft = file.with_suffix(".receipt")
        draft.write_text(json.dumps(note, indent=1) + "\n", encoding="utf8")
        # Without its receipt an old, damaged part cannot be mistaken for the new one.
        if receipt.exists():
            receipt.unlink()
        os.replace(file, receipt.with_suffix(file.suffix))
        os.replace(draft, receipt)
        self.checked[key] = "ready", receipt.with_suffix(file.suffix), meta

    def workspace(self):
        """A private folder on the same disk for files that are still being written."""
        room = self.root / "tmp"
        room.mkdir(parents=True, exist_ok=True)
        ignore = self.root / ".gitignore"
        if not ignore.exists():
            ignore.write_text("*\n", encoding="utf8")
        for old in room.iterdir():
            # Left behind by a run that was killed more than a day ago.
            with contextlib.suppress(OSError):
                if time.time() - old.stat().st_mtime > 86400:
                    shutil.rmtree(old)
        return tempfile.TemporaryDirectory(dir=room)

    def remember(self, name, facts=None):
        """Read, or replace, what a film looked like when it was last complete."""
        file = self.root / "films" / (name + ".json")
        if facts is None:
            try:
                return json.loads(file.read_text(encoding="utf8"))
            except (OSError, ValueError):
                return {}
        file.parent.mkdir(parents=True, exist_ok=True)
        with self.workspace() as tmp:
            draft = Path(tmp) / "facts.json"
            draft.write_text(json.dumps(facts) + "\n", encoding="utf8")
            os.replace(draft, file)
        return facts

    def clean(self):
        """Delete every part that no remembered film uses. Return the bytes freed."""
        keep, freed = set(), 0
        for film in (self.root / "films").glob("*.json"):
            keep.update(self.remember(film.stem).get("keys", []))
        for file in sorted((self.root / "parts").glob("*/*")):
            if file.name.split(".")[0] not in keep:
                freed += file.stat().st_size
                file.unlink()
        self.checked.clear()
        return freed


def changes(old, new, where=""):
    """Yield (path, before, after) for every difference between two JSON values."""
    if isinstance(old, dict) and isinstance(new, dict):
        for key in dict.fromkeys([*old, *new]):
            yield from changes(old.get(key), new.get(key), f"{where}.{key}" if where else str(key))
    elif isinstance(old, list) and isinstance(new, list) and len(old) == len(new):
        for i, (a, b) in enumerate(zip(old, new)):
            yield from changes(a, b, f"{where}[{i}]")
    elif old != new or type(old) is not type(new):
        yield where, old, new
