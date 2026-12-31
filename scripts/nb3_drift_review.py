"""Read a drift review file and cut figures out of drawings and film frames."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

import nb3_drift_features as features
import nb3_drift_video as video


def load_figure(path, mask_path=None):
    """A drawing as (rgb, mask): alpha when present, otherwise the edge-colour guess."""
    with Image.open(path) as image:
        rgba = np.array(image.convert("RGBA"))
    rgb, alpha = rgba[:, :, :3], rgba[:, :, 3]
    if mask_path:
        mask = load_mask(mask_path, rgb.shape[:2], (0, 0))
    elif alpha.min() < 128:
        mask = alpha >= 128
    else:
        mask = features.estimate_mask(rgb)
    return features.crop_figure(rgb, mask)


def load_mask(path, shape, origin):
    """A mask image the size of the box, or of the whole frame (then cut at origin)."""
    with Image.open(path) as image:
        if "A" in image.getbands():
            mask = np.array(image.getchannel("A")) >= 128
        else:
            mask = np.array(image.convert("L")) >= 128
    if mask.shape != shape:
        x, y = origin
        mask = mask[y : y + shape[0], x : x + shape[1]]
    if mask.shape != shape:
        raise ValueError("Mask %s does not match its box or frame size" % path)
    return mask


class Review:
    def __init__(self, path):
        self.path = Path(path).resolve()
        self.base = self.path.parent
        try:
            doc = json.loads(self.path.read_text(encoding="utf8"))
        except (OSError, ValueError) as err:
            raise ValueError("Cannot read review file %s: %s" % (path, err))
        if not isinstance(doc, dict) or not doc.get("characters"):
            raise ValueError("Review needs a non-empty 'characters' list")
        self.doc = doc
        self.inputs = {self.path}
        self.profiles, self.refs, self.cels = {}, {}, {}
        self.warnings = []
        for item in doc["characters"]:
            name = item.get("name")
            if not name or not item.get("refs"):
                raise ValueError("Every character needs a 'name' and 'refs'")
            files = [self.file(f, "reference of " + name) for f in item["refs"]]
            figures = self.references(name, files)
            self.profiles[name] = features.Profile(name, figures, item.get("palette"))
            self.refs[name] = figures
            if item.get("cels"):
                self.cels[name] = video.image_files(self.base / item["cels"])
                self.inputs.update(p.resolve() for p in self.cels[name])
        film = doc.get("film") or doc.get("frames")
        self.film = (self.base / film).resolve() if film else None
        if self.film:
            self.inputs.add(self.film)
        elif not self.cels:
            raise ValueError("Give a 'film' (or 'frames' folder), or 'cels' per character")
        self.shots = self.read_shots(doc.get("shots", []))
        self.embed = None
        if doc.get("embeddings"):
            with np.load(str(self.file(doc["embeddings"], "embeddings")), allow_pickle=False) as data:
                self.embed = {k: np.atleast_2d(data[k]).astype(float) for k in data.files}

    def references(self, name, files):
        """The figures of a character's approved drawings. Says which ones could not be read."""
        found, lost = [], []
        for path in files:
            figure = load_figure(path)
            if figure is None or features.erode(figure[1]).sum() < 40:
                lost.append(path.name)
            else:
                found.append(figure)
        where = "no figure found in %s. Use transparent pictures" % ", ".join(lost)
        if not found:
            raise ValueError("Character %r has no usable reference drawing, %s" % (name, where))
        if lost:
            self.warnings.append("%d of %d references of %r were not used, %s"
                                 % (len(lost), len(files), name, where))
        return found

    def file(self, name, what):
        path = (self.base / name).resolve()
        if not path.is_file():
            raise ValueError("Missing %s: %s" % (what, path))
        self.inputs.add(path)
        return path

    def read_shots(self, raw):
        shots, end = [], 0
        for i, shot in enumerate(raw):
            ident = str(shot.get("id", "shot%d" % (i + 1)))
            start, stop = shot.get("start"), shot.get("end")
            if not isinstance(start, int) or not isinstance(stop, int) or not end <= start < stop:
                raise ValueError("Shot %s needs whole frames with %d <= start < end" % (ident, end))
            end = stop
            cast = shot.get("characters", {})
            for name, where in cast.items():
                if name not in self.profiles:
                    raise ValueError("Shot %s names unknown character %r" % (ident, name))
                if where.get("mask") and (self.base / where["mask"]).is_dir():
                    folder = (self.base / where["mask"]).resolve()
                    where["mask"] = str(folder)
                    self.inputs.update(folder.iterdir())
                elif where.get("mask"):
                    where["mask"] = str(self.file(where["mask"], "mask in shot " + ident))
                if where.get("plate"):
                    where["plate"] = str(self.file(where["plate"], "plate in shot " + ident))
                box = where.get("box")
                if box is not None and not (len(box) == 4 and 0 <= box[0] < box[2]
                                            and 0 <= box[1] < box[3]):
                    raise ValueError("Shot %s: box must be [x0, y0, x1, y1]" % ident)
            shots.append({"id": ident, "start": start, "end": stop, "characters": cast})
        return shots

    def cut_figure(self, frame, where, frame_no, shot):
        """The figure inside a shot's box/mask/plate, or None if there is nothing to read."""
        h, w = frame.shape[:2]
        x0, y0, x1, y1 = where.get("box") or (0, 0, w, h)
        if x1 > w or y1 > h:
            raise ValueError("Shot %s, frame %d: box leaves the %dx%d picture"
                             % (shot, frame_no, w, h))
        rgb = frame[y0:y1, x0:x1]
        if where.get("mask"):
            path = Path(where["mask"])
            if path.is_dir():
                path = path / ("%06d.png" % frame_no)
                if not path.is_file():
                    return None
            mask = load_mask(path, rgb.shape[:2], (x0, y0))
        elif where.get("plate"):
            with Image.open(where["plate"]) as image:
                plate = np.array(image.convert("RGB"))
            if plate.shape != frame.shape:
                raise ValueError("Shot %s: plate size differs from the film" % shot)
            mask = np.abs(rgb.astype(np.int16) - plate[y0:y1, x0:x1]).max(axis=2) > 10
        elif where.get("box"):
            mask = features.estimate_mask(rgb)
        else:
            return None
        return features.crop_figure(rgb, mask)

    def embedding_score(self, name, keys):
        """Cosine distance to the nearest approved embedding, or None if not supplied."""
        if not self.embed or "ref:" + name not in self.embed:
            return None
        key = next((k for k in keys if "%s:%s" % (name, k) in self.embed), None)
        if key is None:
            return None
        unit = lambda a: a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)
        refs = unit(self.embed["ref:" + name])
        here = unit(self.embed["%s:%s" % (name, key)])
        if here.shape[1] != refs.shape[1]:
            raise ValueError("Embedding %s:%s has a different size from ref:%s" % (name, key, name))
        cross = 1 - refs.dot(refs.T)
        np.fill_diagonal(cross, np.inf)
        usual = cross.min(axis=1).max() if len(refs) > 1 else 0.0
        return float((1 - here.dot(refs.T)).max(axis=1).min() / max(0.05, 1.5 * usual))
