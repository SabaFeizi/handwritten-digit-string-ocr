import hashlib
import random
import re
import tarfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

URL = "https://www.orand.cl/orand_car/ORAND-CAR-2014.tar.gz"
ARCHIVE_SHA256 = "7c4b3d9e820bbcdfd291f5679b74013bd055b4f771dc64ebd8b8ce599ff4a61a"
DIGITS = "0123456789"
BLANK = len(DIGITS)
HEIGHT = 48


@dataclass(frozen=True)
class Sample:
    path: Path
    label: str
    domain: str

    @property
    def key(self):
        return f"{self.domain}/{self.path.name}"


def file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare_data(root):
    root = Path(root)
    if all(any(root.rglob(f"{domain}_{split}_gt.txt"))
           for domain in ("a", "b") for split in ("train", "test")):
        return root
    root.mkdir(exist_ok=True, parents=True)
    archive = root / "ORAND-CAR-2014.tar.gz"
    if not archive.exists():
        temporary = archive.with_suffix(".part")
        urllib.request.urlretrieve(URL, temporary)
        if file_digest(temporary) != ARCHIVE_SHA256:
            raise ValueError(f"Download checksum mismatch: {temporary}")
        temporary.replace(archive)
    if file_digest(archive) != ARCHIVE_SHA256:
        raise ValueError(f"Official archive checksum mismatch: {archive}")
    with tarfile.open(archive, "r:gz") as source:
        for member in source:
            if member.isdir() or member.isfile():
                source.extract(member, root, filter="data")
    return root


def read_split(root, domain, split):
    prefix = f"{domain[-1].lower()}_{split}"
    annotations = list(Path(root).rglob(f"{prefix}_gt.txt"))
    if len(annotations) != 1:
        raise ValueError(f"Expected one annotation file for {prefix}, found {annotations}")
    folder = annotations[0].parent / f"{prefix}_images"
    files = [p for p in folder.rglob("*")
             if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}]
    by_name = {p.name: p for p in files}
    by_stem = {p.stem: p for p in files}
    if len(by_name) != len(files) or len(by_stem) != len(files):
        raise ValueError(f"Ambiguous image names in {folder}")
    output, seen = [], set()
    for number, line in enumerate(annotations[0].read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        fields = re.split(r"[\s,;]+", line.strip(), maxsplit=1)
        if len(fields) != 2 or not re.fullmatch(r"[0-9]+", fields[1]):
            raise ValueError(f"Invalid annotation in {annotations[0]} line {number}: {line!r}")
        name, label = fields
        basename = name.replace("\\", "/").rsplit("/", 1)[-1]
        path = by_name.get(basename) or by_stem.get(basename)
        if path is None or path in seen:
            raise ValueError(f"Missing or duplicate image at {annotations[0]} line {number}: {name}")
        seen.add(path)
        output.append(Sample(path, label, domain))
    if not output:
        raise ValueError(f"Empty split: {annotations[0]}")
    return output


def load_benchmark(root, seed, validation_fraction=0.1):
    train, validation, test = [], [], []
    for domain in ("CAR-A", "CAR-B"):
        source = read_split(root, domain, "train")
        test.extend(read_split(root, domain, "test"))
        groups = {}
        for sample in sorted(source, key=lambda x: x.key):
            groups.setdefault(len(sample.label), []).append(sample)
        rng = random.Random(seed)
        for group in groups.values():
            rng.shuffle(group)
            count = max(1, round(len(group) * validation_fraction)) if len(group) > 1 else 0
            validation.extend(group[:count])
            train.extend(group[count:])
    if len({s.path.resolve() for s in train + validation + test}) != len(train + validation + test):
        raise ValueError("A file occurs in more than one split")
    return train, validation, test


def fingerprint(samples):
    digest = hashlib.sha256()
    for sample in sorted(samples, key=lambda x: x.key):
        digest.update(f"{sample.key}\t{sample.label}\n".encode())
        digest.update(hashlib.sha256(sample.path.read_bytes()).digest())
    return digest.hexdigest()


def grayscale(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("L"))


def line_image(gray, training=False):
    height, width = gray.shape
    scale = np.random.uniform(0.85, 1.15) if training else 1.0
    target_width = max(32, min(768, round(width * HEIGHT / height * scale)))
    target_width = (target_width + 3) // 4 * 4
    resized = cv2.resize(gray, (target_width, HEIGHT), interpolation=cv2.INTER_AREA)
    if training:
        angle = float(np.random.uniform(-4, 4))
        matrix = cv2.getRotationMatrix2D((target_width / 2, HEIGHT / 2), angle, 1)
        matrix[1, 2] += np.random.uniform(-2, 2)
        resized = cv2.warpAffine(resized, matrix, (target_width, HEIGHT), borderMode=cv2.BORDER_REPLICATE)
    return 1.0 - resized.astype(np.float32) / 255.0


def digit_canvas(ink):
    points = cv2.findNonZero((ink > 0).astype(np.uint8))
    output = np.zeros((28, 28), np.float32)
    if points is None:
        return output
    x, y, width, height = cv2.boundingRect(points)
    crop = ink[y:y+height, x:x+width]
    new_width, new_height = max(1, round(20 * width / max(width, height))), max(1, round(20 * height / max(width, height)))
    digit = cv2.resize(crop, (new_width, new_height), interpolation=cv2.INTER_AREA)
    left, top = (28 - new_width) // 2, (28 - new_height) // 2
    output[top:top+new_height, left:left+new_width] = digit / 255.0
    return output


def segment(gray):
    height = gray.shape[0]
    block = min(51, max(3, (height // 2) | 1))
    ink = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                cv2.THRESH_BINARY_INV, block, 13)
    # Join vertically broken strokes before finding occupied columns.
    joined = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((3, 1), np.uint8))
    count, _, stats, _ = cv2.connectedComponentsWithStats(joined)
    components = [tuple(row[:4]) for row in stats[1:count]
                  if row[3] >= max(5, height * 0.22) and row[4] >= max(9, height * 0.18)
                  and row[2] <= 3.2 * row[3]]
    if not components:
        return [], []
    columns = np.zeros(gray.shape[1], dtype=bool)
    for x, _, width, _ in components:
        columns[x:x+width] = True
    transitions = np.flatnonzero(np.diff(np.r_[False, columns, False]))
    boxes, crops = [], []
    for left, right in transitions.reshape(-1, 2):
        members = [(y, y + h) for x, y, w, h in components if x < right and x + w > left]
        top, bottom = min(y for y, _ in members), max(y for _, y in members)
        region = ink[top:bottom, left:right]
        width, local_height = right - left, bottom - top
        cuts = [0, width]
        if width > 1.15 * local_height:
            projection = (region > 0).sum(axis=0).astype(float)
            pieces = min(8, max(2, round(width / (0.65 * local_height))))
            for proposed in np.linspace(0, width, pieces + 1)[1:-1]:
                radius = max(1, round(width / pieces * 0.22))
                lo, hi = max(1, round(proposed) - radius), min(width, round(proposed) + radius + 1)
                if lo < hi:
                    candidates = np.arange(lo, hi)
                    cost = projection[candidates] + 0.15 * np.abs(candidates - proposed)
                    cuts.append(int(candidates[cost.argmin()]))
        cuts = sorted(set(cuts))
        for start, stop in zip(cuts, cuts[1:]):
            crop = region[:, start:stop]
            if np.count_nonzero(crop) >= 5:
                boxes.append((left + start, top, stop - start, local_height))
                crops.append(digit_canvas(crop))
    return boxes, crops
