"""Keep outputs apart from inputs, and write files whole or not at all."""

from __future__ import annotations

import os
import unicodedata
from pathlib import Path


def same(a, b):
    """One file under two names: links, another spelling, or another case where the disk ignores it."""
    try:
        return os.path.samefile(a, b)
    except OSError:
        # Neither may exist yet, so compare names the way a macOS or Windows disk would.
        a, b = (unicodedata.normalize("NFC", str(Path(p).resolve())).casefold() for p in (a, b))
        return a == b


def separate(outputs, inputs):
    """Refuse outputs that are an input, a folder, or the same file as another output.

    outputs: {option: path}, inputs: {what it is: path or list of paths}. Empty values are skipped.
    """
    outputs = {option: Path(path) for option, path in outputs.items() if path}
    for option, path in outputs.items():
        if path.is_dir():
            raise ValueError(f"{option} {path} is a folder, give a file name")
        for what, files in inputs.items():
            for file in files if isinstance(files, (list, tuple, set)) else [files]:
                if file and same(path, file):
                    raise ValueError(f"{option} {path} would replace {what}, choose another name")
    names = list(outputs)
    for i, one in enumerate(names):
        for two in names[i + 1 :]:
            if same(outputs[one], outputs[two]):
                raise ValueError(f"{one} and {two} are the same file, {outputs[one]}")


def publish(path, write):
    """Call write(temporary path) and move the result into place."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        write(temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def publish_text(path, text):
    publish(path, lambda temporary: temporary.write_text(text, encoding="utf8"))


def publish_image(path, image):
    publish(path, lambda temporary: image.save(temporary, format="PNG"))

