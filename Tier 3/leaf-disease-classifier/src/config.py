"""Crop configuration: one JSON file per crop (configs/<crop>.json).

Adding a new Egyptian crop (e.g. date palm, potato, pepper) = add a config file with its
classes and regex patterns. Nothing else in the code is tomato-specific.
"""
import json
import re
from pathlib import Path


def normalize(name: str) -> str:
    """'Tomato___Spider_mites Two-spotted_spider_mite' -> 'tomato_spider_mites_two_spotted_spider_mite'"""
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


class CropConfig:
    def __init__(self, path_or_dict):
        if isinstance(path_or_dict, dict):          # config embedded in a checkpoint
            self.path, d = Path("<embedded>"), path_or_dict
        else:
            self.path = Path(path_or_dict)
            d = json.loads(self.path.read_text())
        self.raw = d
        self.crop = d["crop"]
        self.crop_keyword = d.get("crop_keyword", self.crop.lower())
        self.hf_dataset = d.get("hf_dataset")
        self.hf_config = d.get("hf_config", "color")
        self.max_per_class = d.get("max_per_class", 0)
        self.class_defs = d["classes"]
        self.classes = [c["name"] for c in self.class_defs]
        self._patterns = [(c["name"], re.compile(c["pattern"])) for c in self.class_defs]

    def canonical(self, source_label: str):
        """Map any source folder/label name to a canonical class, or None if it is not this crop / unknown."""
        n = normalize(source_label)
        if self.crop_keyword not in n:
            return None
        for name, pat in self._patterns:
            if pat.search(n):
                return name
        return None

    def display(self, name):
        return next((c["display"] for c in self.class_defs if c["name"] == name), name)

    def note(self, name):
        return next((c.get("note", "") for c in self.class_defs if c["name"] == name), "")
