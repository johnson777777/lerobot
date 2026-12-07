"""Object layouts for the closed arena (configs/arena_*.yaml): every object along a wall, the robot in the middle.

Rules (the user's arena, 2026-12-06: objects against the walls or a short distance from them, the robot moving only in
the middle, so no obstacle avoidance is needed):
  - each object stands at one of the four walls, its long axis parallel to the wall (containers exactly, the others
    within +-15 deg), the gap between its footprint and the wall from background.arena.wall_gap (containers: against
    the wall; the objects to be grasped: a few cm off it);
  - objects keep min_gap between their footprints and corner_margin to the side walls;
  - every object must be reachable: the robot circle (boundary_radius + 2 cm) on the straight line from the stand-off
    (0.55 m in front of the object, along the wall normal) to the stop pose (APPROACH_STOP) touches no other object
    and no wall;
  - the robot starts within robot_start.half_size of the centre, any heading.
Paired layout (`paired=True`, background.arena.pairing): each object of a group stands at its container's wall,
pairing.offset along the wall from the container (middle to middle, either side; the corridor rule above sets the real
minimum), and the container leaves pairing.search_room on both sides of its stand-off for the robot to drive along the
wall (nav_object.py --strategy two_stage), the robot circle on that path touching no object and no wall. With
pairing.own_wall each container of a group gets a wall of its own, and no small object of another group may stand in
a container's search zone (nav_pipeline.py takes any small object there for the container's own).
Footprints come from the exported collision geometry (assets/generated/manifest.json), in each object's own frame.
"""

from __future__ import annotations

import json
import math

import numpy as np
from paraflex_config import ASSETS

CONTAINERS = ("green_box", "blue_box", "mesh_pen_cup", "white_tin")
STANDOFF = 0.55  # the farthest stand-off of any target (corridor check)
ROBOT_MARGIN = 0.02

# Where the robot stops for each object, the one source for the sampler, the controller and the judge.
#   reference point: the object centre (containers) or its grasp point (origin + grasp_offset, the offsets of
#     configs/final_common.yaml and screws_m5.yaml);
#   aim: the reference point this far straight ahead of the robot centre at the stop, right 0;
#   standoff: the last camera fix before the blind leg (the floor is visible only beyond 0.345 m);
#   region: success. Containers: the place-ready pose of the Isaac final tasks (random.robot_frame). Graspables: the
#     p10..p90 of the gripper point at the close of the real grab episodes of jjjff/lekiwi-all (rev a18a839, forward
#     kinematics of the command, offset set C; medians: screw 24.6, marker 26.2, tool 27.7 cm ahead). The heading at the
#     stop is reported but not judged for graspables: the real data says nothing about it.
_TOOL = {
    "category": "tool",
    "min_px": 200,  # final_tool_*.yaml seen_at_reset
    "aim": 0.277,
    "standoff": 0.45,
    "region": {"forward": (0.233, 0.343), "right": (-0.106, 0.043)},
}
_MARKER = {
    "category": "marker",
    "min_px": 200,  # final_marker_*.yaml seen_at_reset
    "aim": 0.262,
    "standoff": 0.45,
    "region": {"forward": (0.217, 0.324), "right": (-0.037, 0.074)},
}
_SCREW = {
    "category": "screw",
    "min_px": 20,  # final_screw.yaml seen_at_reset
    "aim": 0.246,
    "standoff": 0.45,
    "region": {"forward": (0.211, 0.317), "right": (-0.062, 0.058)},
}
_BOX = {
    "category": "container",
    "min_px": 200,  # [P] as the tools
    "aim": 0.35,
    "standoff": 0.55,
    "region": {"forward": (0.28, 0.40), "right": (-0.15, 0.15), "yaw_deg": (-10.0, 10.0)},
}
TARGETS = {
    "green_box": {**_BOX, "grasp_offset": None},
    "blue_box": {**_BOX, "grasp_offset": None},
    # the white tin / bin: the Isaac white_tin robot_frame (yaw +-30 deg, it is round)
    "mesh_pen_cup": {**_BOX, "grasp_offset": None, "region": {**_BOX["region"], "yaw_deg": (-30.0, 30.0)}},
    "phillips_screwdriver": {**_TOOL, "grasp_offset": (0.0, 0.045)},
    "slotted_screwdriver": {**_TOOL, "grasp_offset": (0.0, 0.050)},
    "cutter": {**_TOOL, "grasp_offset": (0.045, 0.0)},
    "marker_red": {**_MARKER, "grasp_offset": (0.020, 0.0)},
    "marker_blue": {**_MARKER, "grasp_offset": (0.020, 0.0)},
    "m5x40_screw_a": {**_SCREW, "grasp_offset": (0.0, -0.01374)},
    "m5x40_screw_b": {**_SCREW, "grasp_offset": (0.0, -0.01374)},
}


def reference_point(oid: str, origin_xy, yaw_deg: float, footprint_centre_xy=None) -> np.ndarray:
    """The point the robot aims at: the grasp point (origin + R(yaw) grasp_offset) or the footprint centre."""
    go = TARGETS.get(oid, {}).get("grasp_offset")
    if go is None:
        return np.asarray(footprint_centre_xy if footprint_centre_xy is not None else origin_xy, float)
    a = math.radians(yaw_deg)
    return np.asarray(origin_xy, float) + np.array(
        [math.cos(a) * go[0] - math.sin(a) * go[1], math.sin(a) * go[0] + math.cos(a) * go[1]]
    )


def footprints(sim) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """object id -> (lo, hi) of its collision footprint in its own frame (x, y)."""
    from build_scene import bbox_of  # noqa: PLC0415

    man = json.loads((ASSETS / "generated" / "manifest.json").read_text())
    out = {}
    for oid, o in sim.cfg["objects"].items():
        mo = man["objects"].get(o.get("usd"))
        if mo is None:
            continue
        geoms = [g for b in mo["bodies"] for g in b["geoms"] if g["collision"]] or [
            g for b in mo["bodies"] for g in b["geoms"]
        ]
        lo, hi = bbox_of(geoms)
        out[oid] = (lo[:2], hi[:2])
    return out


def _rect(centre, yaw, half) -> np.ndarray:
    """4 corners of an oriented rectangle."""
    c, s = math.cos(yaw), math.sin(yaw)
    r = np.array([[c, -s], [s, c]])
    return np.array(centre) + (r @ (np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]]) * half).T).T


def _rects_overlap(a: np.ndarray, b: np.ndarray, gap: float) -> bool:
    """Separating-axis test for two convex polygons, b inflated by `gap`."""
    for poly in (a, b):
        for i in range(len(poly)):
            e = poly[(i + 1) % len(poly)] - poly[i]
            n = np.array([-e[1], e[0]]) / np.linalg.norm(e)
            pa, pb = a @ n, b @ n
            if pa.max() + gap <= pb.min() or pb.max() + gap <= pa.min():
                return False
    return True


def _circle_hits_rect(c, r, rect: np.ndarray) -> bool:
    """circle (centre c, radius r) against a convex polygon"""

    def cross(a, b):
        return a[0] * b[1] - a[1] * b[0]

    sides = [cross(rect[(i + 1) % 4] - rect[i], np.asarray(c) - rect[i]) for i in range(4)]
    inside = all(s >= 0 for s in sides) or all(s <= 0 for s in sides)
    if inside:
        return True
    for i in range(4):
        p, q = rect[i], rect[(i + 1) % 4]
        t = np.clip(np.dot(c - p, q - p) / np.dot(q - p, q - p), 0, 1)
        if np.linalg.norm(c - (p + t * (q - p))) < r:
            return True
    return False


def pairing(cfg: dict) -> dict:
    """background.arena.pairing: {'groups': {container: [object ids]}, 'offset': [lo, hi], 'search_room': m}, and
    'partner': object id -> its container."""
    p = dict(cfg["background"]["arena"].get("pairing") or {})
    p["partner"] = {o: c for c, objs in p.get("groups", {}).items() for o in objs}
    return p


def sample_arena_layout(sim, rng: np.random.Generator, tries: int = 500, paired: bool = False) -> dict | None:
    """{'objects': {id: (x, y, yaw_deg)}, 'robot': (x, y, yaw_deg), 'walls': {id: (side, normal)}, 'rejects': {...}}"""
    cfg = sim.cfg
    ar = cfg["background"]["arena"]
    pair = pairing(cfg) if paired else {"partner": {}, "groups": {}}
    if paired and not pair["groups"]:
        raise ValueError("paired layout: the config has no background.arena.pairing.groups")
    (cx, cy), (iw, idp) = ar.get("centre", [0.0, 0.0]), ar["inner_size"]
    gaps = ar.get("wall_gap", {"container": [0.0, 0.01], "other": [0.05, 0.12]})
    corner, min_gap = ar.get("corner_margin", 0.03), ar.get("min_gap", 0.03)
    rs = ar.get("robot_start", {"half_size": 0.25, "yaw_deg": [-180.0, 180.0]})
    robot_r = cfg["robot"].get("boundary_radius", 0.19) + ROBOT_MARGIN
    fps = footprints(sim)
    if not hasattr(sim, "_arena_fps"):
        sim._arena_fps = fps
    # walls: inward normal n, tangent t, inner-face offset along n from the centre, length along t
    walls = {
        "north": (np.array([0, -1.0]), np.array([1.0, 0]), idp / 2, iw),
        "south": (np.array([0, 1.0]), np.array([1.0, 0]), idp / 2, iw),
        "east": (np.array([-1.0, 0]), np.array([0, 1.0]), iw / 2, idp),
        "west": (np.array([1.0, 0]), np.array([0, 1.0]), iw / 2, idp),
    }
    centre = np.array([cx, cy])
    rejects: dict[str, int] = {}

    def reject(why):
        rejects[why] = rejects.get(why, 0) + 1

    def inside_walls(p, r):
        return abs(p[0] - cx) <= iw / 2 - r and abs(p[1] - cy) <= idp / 2 - r

    ids = [o for o in cfg["objects"] if o in fps]
    ids.sort(key=lambda o: (o not in CONTAINERS, rng.random()))  # big containers first
    for _ in range(tries):
        placed: dict[str, tuple] = {}
        ok = True
        for oid in ids:
            lo, hi = fps[oid]
            half, off = (hi - lo) / 2, (hi + lo) / 2
            kind = "container" if oid in CONTAINERS else "other"
            partner = pair["partner"].get(oid)
            if partner is not None and partner not in placed:
                ok = False  # the container comes first (containers are sorted first)
                break
            free_walls = list(walls)
            if oid in pair["groups"] and pair.get("own_wall"):  # one container of a group per wall
                free_walls = [
                    w for w in walls if w not in {placed[c][2] for c in pair["groups"] if c in placed}
                ]
            for _ in range(60):
                side = placed[partner][2] if partner is not None else rng.choice(free_walls)
                n, t, d_face, length = walls[side]
                long_x = half[0] >= half[1]
                yaw = math.atan2(t[1], t[0]) + (0.0 if long_x else math.pi / 2)
                yaw += math.pi * int(rng.integers(2))
                if kind == "other":
                    yaw += math.radians(rng.uniform(-15.0, 15.0))
                corners = _rect([0, 0], yaw, half)
                ext_n, ext_t = np.ptp(corners @ n) / 2, np.ptp(corners @ t) / 2
                gap = rng.uniform(*gaps[kind])
                # room at the corner for the object, and for the robot standing in front of it
                along = min(length / 2 - ext_t - corner, length / 2 - robot_r - 0.01)
                if (
                    oid in pair["groups"]
                ):  # room to drive along the wall on both sides of the container's stand-off
                    along = min(along, length / 2 - robot_r - 0.01 - pair["search_room"])
                if along <= 0:
                    continue
                if partner is not None:
                    s_c = float((placed[partner][4] - centre) @ t)
                    s = s_c + rng.choice((-1.0, 1.0)) * rng.uniform(*pair["offset"])
                    if abs(s) > along:
                        continue
                else:
                    s = rng.uniform(-along, along)
                rc = centre - n * d_face + n * (gap + ext_n) + t * s  # footprint centre
                rect = _rect(rc, yaw, half)
                if any(_rects_overlap(rect, p[3], min_gap) for p in placed.values()):
                    continue
                c, si = math.cos(yaw), math.sin(yaw)
                origin = rc - np.array([c * off[0] - si * off[1], si * off[0] + c * off[1]])
                placed[oid] = (origin, math.degrees(yaw), side, rect, rc, kind)
                break
            else:
                ok = False
                break
        if not ok:
            reject("no_room")
            continue
        # every object reachable along its wall normal, from the stand-off to the stop
        blocked = None
        for oid, (origin, yaw_d, side, _, rc, _kind) in placed.items():
            n = walls[side][0]
            ref = reference_point(oid, origin, yaw_d, rc)
            for d in np.linspace(TARGETS.get(oid, {}).get("aim", 0.30), STANDOFF, 5):
                p = ref + n * d
                if not inside_walls(p, robot_r):
                    blocked = f"wall_{oid}"
                    break
                hit = [o for o, q in placed.items() if o != oid and _circle_hits_rect(p, robot_r, q[3])]
                if hit:
                    blocked = "corridor"
                    break
            if blocked:
                break
        if blocked:
            reject(blocked if blocked == "corridor" else "corner")
            continue
        # paired: the search path, along the wall at the container's stand-off, search_room to either side
        for cont in pair["groups"]:
            if cont not in placed:
                continue
            origin, yaw_d, side, _, rc, _kind = placed[cont]
            n, t = walls[side][0], walls[side][1]
            base = reference_point(cont, origin, yaw_d, rc) + n * TARGETS[cont]["standoff"]
            for s in np.linspace(-pair["search_room"], pair["search_room"], 9):
                p = base + t * s
                if not inside_walls(p, robot_r) or any(
                    _circle_hits_rect(p, robot_r, q[3]) for q in placed.values()
                ):
                    blocked = "search_path"
                    break
            if blocked:
                break
        if blocked:
            reject(blocked)
            continue
        # paired: no object of another group in a container's search zone (along its wall up to the farthest pairing
        # offset + 0.2 m, within 0.45 m of the wall), where the robot takes any small object for the container's own
        for cont, members in pair["groups"].items():
            if cont not in placed:
                continue
            n, t = walls[placed[cont][2]][0], walls[placed[cont][2]][1]
            d_wall = walls[placed[cont][2]][2]
            for o, q in placed.items():
                if o == cont or o in members or o in CONTAINERS:
                    continue
                rel = q[4] - placed[cont][4]
                if abs(rel @ t) <= pair["offset"][1] + 0.2 and d_wall - (q[4] - centre) @ -n <= 0.45:
                    blocked = "foreign_in_zone"
                    break
            if blocked:
                break
        if blocked:
            reject(blocked)
            continue
        half_s = rs.get("half_size", 0.25)
        start = centre + rng.uniform(-half_s, half_s, 2)
        if any(_circle_hits_rect(start, robot_r + 0.05, q[3]) for q in placed.values()):
            reject("start")
            continue
        return {
            "objects": {o: (float(q[0][0]), float(q[0][1]), float(q[1])) for o, q in placed.items()},
            "robot": (
                float(start[0]),
                float(start[1]),
                float(rng.uniform(*rs.get("yaw_deg", [-180.0, 180.0]))),
            ),
            "walls": {o: (q[2], walls[q[2]][0].tolist()) for o, q in placed.items()},
            "rejects": rejects,
        }
    return None
