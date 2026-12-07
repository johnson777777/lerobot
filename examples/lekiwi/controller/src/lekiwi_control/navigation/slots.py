"""Fixed-seat reaching on the ring (script controller; docs/HIGH_LEVEL_CONTROLLER.md).

Every item and home sits on a known seat: heading from the start direction and distance
from the start spot (`configs/slots.yaml`). Reaching a seat = turn to its absolute heading,
then drive straight by odometry until the robot centre is `standoff` short of the seat.
No detector is needed. Optional *refine* (v1.5): after the turn, if a detection of the
seat's kind and category lies within `refine_deg` of the seat heading, turn to centre it
first; otherwise keep the seat heading.

Headings are always absolute (relative to the start heading), never relative to the last
seat, so heading errors do not add up along the seat list. Every number in the seat table
is a PLACEHOLDER until measured on the contest table.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from ..core.config import CircleConfig
from ..geometry2d import wrap
from ..perception.detections import CategoryMap, pixel_bearing
from .motion import MotionPort as CirclePort, boxes, drive_straight, turn_to


@dataclass(frozen=True)
class Seat:
    name: str
    kind: str                 # item | home
    heading_deg: float        # from the start heading, counter-clockwise positive
    distance_m: float         # seat centre from the start spot
    category: str
    label: str
    home: str | None = None   # home name in configs/categories.yaml (kind home)

    def as_dict(self) -> dict[str, Any]:
        return {"name": self.name, "kind": self.kind, "heading_deg": self.heading_deg,
                "distance_m": self.distance_m, "category": self.category, "label": self.label, "home": self.home}


@dataclass
class SlotTable:
    seats: list[Seat] = field(default_factory=list)
    pick_standoff_m: float = 0.33    # robot centre -> item at the start of a pick demo (default)
    place_standoff_m: float = 0.30   # robot centre -> container centre at the start of a place demo (default)
    standoff_by_category: dict[str, float] = field(default_factory=dict)  # item category -> pick standoff

    @classmethod
    def load(cls, path: Path, cats: CategoryMap) -> SlotTable:
        return cls.from_dict(yaml.safe_load(Path(path).read_text()) or {}, cats)

    @classmethod
    def from_dict(cls, raw: dict[str, Any], cats: CategoryMap) -> SlotTable:
        seats: list[Seat] = []
        for s in raw.get("seats") or []:
            kind = s.get("kind", "item")
            if kind == "home":
                home = s.get("home", s["name"])
                if home not in cats.homes:
                    raise ValueError(f"seat {s['name']!r}: unknown home {home!r} (configs/categories.yaml)")
                h = cats.homes[home]
                seats.append(Seat(s["name"], "home", float(s["heading_deg"]), float(s["distance_m"]), h.category,
                                  s.get("label") or (h.labels[0] if h.labels else home), home))
            elif kind == "item":
                cat = s["category"]
                if cat not in cats.categories:
                    raise ValueError(f"seat {s['name']!r}: unknown category {cat!r}")
                seats.append(Seat(s["name"], "item", float(s["heading_deg"]), float(s["distance_m"]), cat,
                                  s.get("label") or s["name"]))
            else:
                raise ValueError(f"seat {s.get('name')!r}: kind must be item or home")
        names = [s.name for s in seats]
        if len(set(names)) != len(names):
            raise ValueError("seat names must be unique")
        by_cat = {str(k): float(v) for k, v in (raw.get("standoff_by_category") or {}).items()}
        unknown = sorted(set(by_cat) - set(cats.categories))
        if unknown:
            raise ValueError(f"standoff_by_category: unknown categories {unknown}")
        t = cls(seats, float(raw.get("pick_standoff_m", 0.33)), float(raw.get("place_standoff_m", 0.30)), by_cat)
        for s in t.items():
            if t.home_seat(s.category) is None:
                raise ValueError(f"no home seat for category {s.category!r} (needed by {s.name!r})")
        return t

    def items(self) -> list[Seat]:
        return [s for s in self.seats if s.kind == "item"]

    def seat(self, name: str) -> Seat | None:
        return next((s for s in self.seats if s.name == name), None)

    def home_seat(self, category: str) -> Seat | None:
        return next((s for s in self.seats if s.kind == "home" and s.category == category), None)

    def standoff(self, seat: Seat) -> float:
        if seat.kind != "item":
            return self.place_standoff_m
        return self.standoff_by_category.get(seat.category, self.pick_standoff_m)

    def as_layout(self) -> list[dict[str, Any]]:
        """Seat list for the simulator scene (backends/paraflex.py places the objects on these seats)."""
        return [s.as_dict() for s in self.seats]


async def reach_seat(port: CirclePort, seat: Seat, standoff: float, cfg: CircleConfig,
                     refine_deg: float = 0.0) -> dict[str, Any]:
    """Face the seat from where odometry says the robot stands (cancels the few cm left by
    return-to-centre), optionally centre a matching detection, then drive straight until the
    robot centre is `standoff` short of the seat (backward if already closer)."""
    a = math.radians(cfg.start_heading_deg + seat.heading_deg)
    tx, ty = seat.distance_m * math.cos(a), seat.distance_m * math.sin(a)
    p = port.latest()
    yaw = math.atan2(ty - p.odom.y, tx - p.odom.x)
    p = await turn_to(port, yaw, cfg, cfg.seat_yaw_tol_deg)
    refined = None
    if refine_deg > 0:
        p = await port.hold(cfg.scan_settle_s)
        best, best_e = None, math.radians(refine_deg)
        for d in boxes(p):
            if d.kind != seat.kind or d.category != seat.category:
                continue
            b = wrap(p.odom.yaw + pixel_bearing(d.cx, cfg.hfov_deg))
            if abs(wrap(b - yaw)) <= best_e:
                best, best_e = b, abs(wrap(b - yaw))
        if best is not None:
            refined = round(math.degrees(wrap(best - yaw)), 2)
            yaw = best
            p = await turn_to(port, yaw, cfg, cfg.seat_yaw_tol_deg)
    # distance still to go: seat position projected on the final heading, minus the standoff
    drive = (tx - p.odom.x) * math.cos(yaw) + (ty - p.odom.y) * math.sin(yaw) - standoff
    if abs(drive) > 0.005:
        p = await drive_straight(port, drive, cfg.max_speed_m_s if drive > 0 else cfg.back_speed_m_s)
    return {"seat": seat.name, "kind": seat.kind, "label": seat.label, "category": seat.category,
            "heading_deg": seat.heading_deg, "refined_deg": refined, "travelled_m": round(drive, 3),
            "rule": "slot", "pose": {"x_m": round(p.odom.x, 3), "y_m": round(p.odom.y, 3),
                                     "yaw_deg": round(math.degrees(p.odom.yaw), 1)}}
