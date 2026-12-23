"""Image loading and source/target split manifests for suspension bridge data."""
import hashlib
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import transforms


def read_list(path, *, labels_required=True):
    rows = []
    seen = set()
    for line_number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        sample_path = line
        label = None
        fields = line.rsplit(maxsplit=1)
        if len(fields) == 2:
            try:
                label = int(fields[1])
                sample_path = fields[0]
            except ValueError:
                pass
        if labels_required and label is None:
            raise ValueError(f"{path}:{line_number} requires an integer class ID")
        relative_path = Path(sample_path.replace(chr(92), "/"))
        if relative_path.anchor or ".." in relative_path.parts:
            raise ValueError(f"{path}:{line_number} requires a relative image path")
        key = os.path.normcase(relative_path.as_posix())
        if key in seen:
            raise ValueError(f"{path}:{line_number} repeats {sample_path}")
        seen.add(key)
        rows.append((relative_path.as_posix(), label))
    if not rows:
        raise ValueError(f"Empty split: {path}")
    return rows


def prepare_splits(split_root):
    """Map source class IDs to contiguous model indices shared by all splits."""
    split_root = Path(split_root)
    names = ["source", "target_labeled", "unlabeled", "validation"]
    if (split_root / "test.txt").is_file():
        names.append("test")
    lists = {name: split_root / f"{name}.txt" for name in names}
    raw = {
        name: read_list(path, labels_required=name != "unlabeled" or "test" not in lists)
        for name, path in lists.items()
    }
    paths = {
        name: {os.path.normcase(path) for path, _ in rows}
        for name, rows in raw.items()
    }
    for index, name in enumerate(names):
        for other in names[index + 1:]:
            overlap = paths[name] & paths[other]
            if overlap:
                raise ValueError(f"{name} and {other} share {len(overlap)} images")

    class_ids = sorted({label for _, label in raw["source"]})
    if len(class_ids) < 2:
        raise ValueError("The labeled source split must contain at least two classes")
    mapping = {label: index for index, label in enumerate(class_ids)}
    transductive = "test" not in raw
    if transductive:
        raw["test"] = raw["unlabeled"]

    splits = {}
    for name, rows in raw.items():
        if name == "unlabeled":
            splits[name] = [(path, -1) for path, _ in rows]
            continue
        unknown = {label for _, label in rows} - mapping.keys()
        if unknown:
            raise ValueError(f"{name} has class IDs absent from source: {sorted(unknown)}")
        splits[name] = [(path, mapping[label]) for path, label in rows]

    audit = {
        "original_class_ids": class_ids,
        "counts": {name: len(rows) for name, rows in splits.items()},
        "per_class_counts": {
            name: dict(sorted(Counter(label for _, label in rows).items()))
            for name, rows in splits.items() if name != "unlabeled"
        },
        "test_is_unlabeled_transductive_pool": transductive,
        "unlabeled_ground_truth_used_for_optimization": False,
        "filtered_splits_sha256": {
            name: hashlib.sha256(json.dumps(rows).encode("utf-8")).hexdigest()
            for name, rows in splits.items()
        },
    }
    return splits, audit


class ImageStore:
    def __init__(self, root, paths, preload=True):
        self.root = Path(root)
        self.cache = {}
        unique = sorted(set(paths))
        missing = [p for p in unique if not (self.root / p).is_file()]
        if missing:
            raise FileNotFoundError(f"{len(missing)} missing images under {self.root}; first: {missing[:5]}")
        if preload:
            for p in unique:
                self.cache[p] = self._load(p)
            print(f"Cached {len(self.cache)} resized RGB images in RAM", flush=True)

    def _load(self, path):
        with Image.open(self.root / path) as image:
            return image.convert("RGB").resize((256, 256), Image.Resampling.BICUBIC)

    def get(self, path):
        return self.cache[path] if path in self.cache else self._load(path)


class ImageDataset(torch.utils.data.Dataset):
    def __init__(self, rows, store, crop, training=False, hide_labels=False):
        self.rows, self.store, self.hide_labels = rows, store, hide_labels
        augmentation = [transforms.RandomHorizontalFlip(), transforms.RandomCrop(crop)] if training else [transforms.CenterCrop(crop)]
        self.transform = transforms.Compose(augmentation + [transforms.ToTensor(),
                    transforms.Normalize([.485, .456, .406], [.229, .224, .225])])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        path, label = self.rows[index]
        return self.transform(self.store.get(path)), -1 if self.hide_labels else label, path


class BatchStream:
    """Stateful shuffled batches. num_workers=0 ensures exact checkpoint continuation."""
    def __init__(self, dataset, batch_size, seed):
        self.dataset = dataset
        self.batch_size = min(batch_size, len(dataset))
        self.rng = np.random.default_rng(seed)
        self.order = self.rng.permutation(len(dataset))
        self.position = 0

    def next(self):
        if self.position + self.batch_size > len(self.order):
            self.order = self.rng.permutation(len(self.dataset))
            self.position = 0
        indices = self.order[self.position:self.position + self.batch_size]
        self.position += self.batch_size
        values = [self.dataset[int(i)] for i in indices]
        return torch.stack([v[0] for v in values]), torch.tensor([v[1] for v in values], dtype=torch.long)

    def state_dict(self):
        return {"rng": self.rng.bit_generator.state, "order": self.order, "position": self.position}

    def load_state_dict(self, state):
        self.rng.bit_generator.state = state["rng"]
        self.order, self.position = state["order"], state["position"]


class DualViewDataset(torch.utils.data.Dataset):
    """Weak and strong views with labels masked for unlabeled target samples."""
    def __init__(self, rows, store, source=False):
        from .randaugment import RandAugmentMC
        self.rows, self.store, self.source = rows, store, source
        normal = [transforms.ToTensor(), transforms.Normalize([.485,.456,.406],[.229,.224,.225])]
        self.weak = transforms.Compose([transforms.RandomHorizontalFlip(),
            transforms.RandomCrop(224, padding=28)] + normal)
        if source:
            # Official DualTransformFixMatch: augmentation precedes the crop.
            ops = [transforms.RandomHorizontalFlip(), RandAugmentMC(n=2,m=10),
                   transforms.RandomCrop(224,padding=28)]
        else:
            # Official TransformFixMatch: augmentation follows the crop.
            ops = [transforms.RandomHorizontalFlip(), transforms.RandomCrop(224,padding=28),
                   RandAugmentMC(n=2,m=10)]
        self.strong = transforms.Compose(ops + normal)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        path, label = self.rows[index]
        image = self.store.get(path)
        return (self.weak(image), self.strong(image)), label if self.source else -1, path


class DualBatchStream(BatchStream):
    def next(self):
        if self.position + self.batch_size > len(self.order):
            self.order = self.rng.permutation(len(self.dataset))
            self.position = 0
        indices = self.order[self.position:self.position + self.batch_size]
        self.position += self.batch_size
        values = [self.dataset[int(i)] for i in indices]
        return (torch.stack([v[0][0] for v in values]), torch.stack([v[0][1] for v in values])), \
               torch.tensor([v[1] for v in values],dtype=torch.long)


def labeled_target_dataset(rows, store, crop=224):
    ds = ImageDataset(rows,store,crop,training=True)
    ds.transform = transforms.Compose([transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(crop,padding=int(crop*.125)),transforms.ToTensor(),
        transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
    return ds
