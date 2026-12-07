"""Image-space detections for the circle-layout plan (DECISIONS 2026-12-06).

The front camera's detector (an open-vocabulary model on the real robot, a fake
in sim) returns **boxes in normalized image coordinates**, not metric positions:
no ground projection or camera calibration is needed to drive toward an object.

Coordinates: u to the right, v down, both in [0, 1] of the image width/height
(top-left = (0, 0)). A detection whose box touches the bottom edge (v1 = 1) is
truncated: part of the object is below the image.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml

Kind = Literal["item", "home"]


@dataclass(frozen=True)
class Detection:
    label: str                                  # detector label (open vocabulary), e.g. "pen", "green box"
    category: str | None                        # item category (stationery/tools/trash/screws) or the home's category
    kind: Kind                                  # "item" (to pick) or "home" (bin / plate to place into)
    box: tuple[float, float, float, float]      # u0, v0, u1, v1 normalized
    score: float = 1.0
    track_id: str | None = None                 # detector/tracker id if it has one
    gt_id: str | None = None                    # simulator ground truth (logging/tests only)

    @property
    def cx(self) -> float:
        return 0.5 * (self.box[0] + self.box[2])

    @property
    def cy(self) -> float:
        return 0.5 * (self.box[1] + self.box[3])

    @property
    def bottom(self) -> float:
        return self.box[3]

    @property
    def width(self) -> float:
        return self.box[2] - self.box[0]

    @property
    def height(self) -> float:
        return self.box[3] - self.box[1]

    @property
    def truncated(self) -> bool:
        return self.box[3] >= 0.999

    def as_dict(self) -> dict[str, Any]:
        return {"label": self.label, "category": self.category, "kind": self.kind,
                "box": [round(v, 4) for v in self.box], "score": round(self.score, 3),
                "track_id": self.track_id, "gt_id": self.gt_id}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Detection:
        return cls(label=str(d["label"]), category=d.get("category"), kind=d.get("kind", "item"),
                   box=tuple(float(v) for v in d["box"]), score=float(d.get("score", 1.0)),  # type: ignore[arg-type]
                   track_id=d.get("track_id"), gt_id=d.get("gt_id"))


@dataclass(frozen=True)
class FrameObs:
    """One front-camera frame: detections and (optionally) the image (H, W, 3 uint8 RGB)."""

    t: float
    boxes: list[Detection]
    image: Any = None


def pixel_bearing(u: float, hfov_deg: float) -> float:
    """Horizontal angle (rad, + = left) of image column u for a pinhole camera with this FOV."""
    return math.atan((0.5 - u) * 2.0 * math.tan(math.radians(hfov_deg) / 2.0))


# ------------------------------------------------------------------ categories
@dataclass
class HomeSpec:
    name: str                       # e.g. green_box
    category: str                   # category it receives
    labels: list[str]               # detector labels that mean this home
    heading_deg: float | None = None  # odometry heading from the start pose (fallback when not detected)
    distance_m: float | None = None   # fallback drive distance from the circle centre


@dataclass
class CategoryMap:
    """label -> category -> home. Loaded from configs/categories.yaml."""

    categories: dict[str, list[str]]            # category -> item labels
    homes: dict[str, HomeSpec]                  # home name -> spec
    default_category: str | None = None         # unknown item labels go here (null = ignore them)
    # category -> {"pick": "...", "place": "..."}: the EXACT language instructions the policy was
    # trained with (e.g. "Grab the screw"). Missing -> the skill's registry template is used.
    instructions: dict[str, dict[str, str]] = field(default_factory=dict)
    _by_label: dict[str, str] = field(default_factory=dict, repr=False)
    _home_by_label: dict[str, str] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        self._by_label = {_norm(lbl): cat for cat, labels in self.categories.items() for lbl in labels}
        self._home_by_label = {_norm(lbl): name for name, h in self.homes.items() for lbl in h.labels}
        cats = set(self.categories)
        for h in self.homes.values():
            if h.category not in cats:
                raise ValueError(f"home {h.name!r}: unknown category {h.category!r}")
        missing = cats - {h.category for h in self.homes.values()}
        if missing:
            raise ValueError(f"categories without a home: {sorted(missing)}")

    @classmethod
    def load(cls, path: Path) -> CategoryMap:
        with path.open() as f:
            raw = yaml.safe_load(f) or {}
        return cls.from_dict(raw)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> CategoryMap:
        cats = {str(k): [str(x) for x in (v or {}).get("labels", [])] for k, v in (raw.get("categories") or {}).items()}
        homes = {}
        for name, h in (raw.get("homes") or {}).items():
            homes[str(name)] = HomeSpec(name=str(name), category=str(h["category"]),
                                        labels=[str(x) for x in h.get("labels", [name])],
                                        heading_deg=h.get("heading_deg"), distance_m=h.get("distance_m"))
        instr: dict[str, dict[str, str]] = {}
        for k, v in (raw.get("categories") or {}).items():
            for action in ("pick", "place"):
                text = (v or {}).get(f"{action}_instruction")
                if text:
                    instr.setdefault(str(k), {})[action] = str(text)
        return cls(categories=cats, homes=homes, default_category=raw.get("default_category"), instructions=instr)

    def instruction(self, action: str, category: str | None) -> str | None:
        """Exact policy instruction for `action` (pick | place) on an item of `category`, if configured."""
        return self.instructions.get(str(category), {}).get(action) if category else None

    def classify(self, label: str) -> tuple[Kind, str | None]:
        """(kind, category) for a detector label. Homes win over items with the same label."""
        key = _norm(label)
        if key in self._home_by_label:
            return "home", self.homes[self._home_by_label[key]].category
        return "item", self._by_label.get(key, self.default_category)

    def home_name(self, label: str) -> str | None:
        return self._home_by_label.get(_norm(label))

    def home_for(self, category: str) -> HomeSpec:
        for h in self.homes.values():
            if h.category == category:
                return h
        raise KeyError(f"no home for category {category!r}")

    def label_vocabulary(self) -> list[str]:
        """Every label the open-vocabulary detector should be prompted with."""
        out = [lbl for labels in self.categories.values() for lbl in labels]
        out += [lbl for h in self.homes.values() for lbl in h.labels]
        return list(dict.fromkeys(out))

    def annotate(self, label: str, box: tuple[float, float, float, float], score: float = 1.0,
                 track_id: str | None = None) -> Detection | None:
        """Raw detector output -> Detection with kind/category, or None if the label maps to nothing."""
        kind, cat = self.classify(label)
        if cat is None:
            return None
        return Detection(label, cat, kind, box, score, track_id)


def _norm(label: str) -> str:
    return " ".join(label.lower().replace("_", " ").split())
