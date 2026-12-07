"""Small pure-Python 2D geometry shared by the 2D table world and the edge guard.

Conventions: poses are (x_m, y_m, yaw_rad); the robot frame has +x forward
(camera direction) and +y to the left; angles are counter-clockwise.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple

Point = tuple[float, float]
Segment = tuple[Point, Point]


class Pose2(NamedTuple):
    x: float
    y: float
    yaw: float  # rad


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def to_frame(pose: Pose2, p: Point) -> Point:
    """World point -> coordinates in the frame of `pose`."""
    dx, dy = p[0] - pose.x, p[1] - pose.y
    c, s = math.cos(pose.yaw), math.sin(pose.yaw)
    return (c * dx + s * dy, -s * dx + c * dy)


def from_frame(pose: Pose2, p: Point) -> Point:
    """Point in the frame of `pose` -> world coordinates."""
    c, s = math.cos(pose.yaw), math.sin(pose.yaw)
    return (pose.x + c * p[0] - s * p[1], pose.y + s * p[0] + c * p[1])


def rotate(v: Point, a: float) -> Point:
    c, s = math.cos(a), math.sin(a)
    return (c * v[0] - s * v[1], s * v[0] + c * v[1])


def closest_on_segment(p: Point, seg: Segment) -> Point:
    (ax, ay), (bx, by) = seg
    dx, dy = bx - ax, by - ay
    L2 = dx * dx + dy * dy
    t = 0.0 if L2 == 0 else max(0.0, min(1.0, ((p[0] - ax) * dx + (p[1] - ay) * dy) / L2))
    return (ax + t * dx, ay + t * dy)


def dist_point_segment(p: Point, seg: Segment) -> float:
    q = closest_on_segment(p, seg)
    return math.hypot(p[0] - q[0], p[1] - q[1])


def seg_length(seg: Segment) -> float:
    return math.hypot(seg[1][0] - seg[0][0], seg[1][1] - seg[0][1])


def point_in_polygon(p: Point, poly: list[Point]) -> bool:
    inside = False
    n = len(poly)
    for i in range(n):
        (x1, y1), (x2, y2) = poly[i], poly[(i + 1) % n]
        if (y1 > p[1]) != (y2 > p[1]) and p[0] < x1 + (p[1] - y1) * (x2 - x1) / (y2 - y1):
            inside = not inside
    return inside


def polygon_edges(poly: list[Point]) -> list[Segment]:
    return [(poly[i], poly[(i + 1) % len(poly)]) for i in range(len(poly))]


def inset_convex_polygon(poly: list[Point], d: float) -> list[Point]:
    """Offset a counter-clockwise convex polygon inward by d (each edge moved by d)."""
    lines = []
    for (ax, ay), (bx, by) in polygon_edges(poly):
        L = math.hypot(bx - ax, by - ay)
        nx, ny = -(by - ay) / L, (bx - ax) / L  # inward normal for CCW
        lines.append(((ax + d * nx, ay + d * ny), (bx - ax, by - ay)))
    out = []
    for i in range(len(lines)):
        (p, r), (q, s) = lines[i - 1], lines[i]
        den = r[0] * s[1] - r[1] * s[0]
        t = ((q[0] - p[0]) * s[1] - (q[1] - p[1]) * s[0]) / den
        out.append((p[0] + t * r[0], p[1] + t * r[1]))
    return out


@dataclass(frozen=True)
class ViewCone:
    """Ground footprint of a forward camera in the robot frame: a wedge of
    half-angle `half_fov_deg` around +x, between `min_range_m` (blind zone
    edge) and `max_range_m`, both measured from the robot centre."""

    half_fov_deg: float
    min_range_m: float
    max_range_m: float

    def contains(self, p: Point) -> bool:
        r = math.hypot(p[0], p[1])
        return (self.min_range_m <= r <= self.max_range_m
                and abs(math.atan2(p[1], p[0])) <= math.radians(self.half_fov_deg))

    def clip_segment(self, seg: Segment) -> list[Segment]:
        """Parts of `seg` (robot frame) inside the cone. Analytic; up to two pieces."""
        h = math.radians(self.half_fov_deg)
        assert 0 < h < math.pi / 2, "wedge clip assumes half FOV < 90 deg"
        (ax, ay), (bx, by) = seg
        dx, dy = bx - ax, by - ay
        lo, hi = 0.0, 1.0
        ch, sh = math.cos(h), math.sin(h)
        # half-planes: sh*x + ch*y >= 0 and sh*x - ch*y >= 0
        for f0, f1 in ((sh * ax + ch * ay, sh * dx + ch * dy), (sh * ax - ch * ay, sh * dx - ch * dy)):
            if abs(f1) < 1e-12:
                if f0 < 0:
                    return []
                continue
            t = -f0 / f1
            if f1 > 0:
                lo = max(lo, t)
            else:
                hi = min(hi, t)
        if lo >= hi:
            return []
        a2 = dx * dx + dy * dy
        if a2 < 1e-18:
            return []

        def roots(r: float) -> tuple[float, float] | None:
            b = 2 * (ax * dx + ay * dy)
            c = ax * ax + ay * ay - r * r
            disc = b * b - 4 * a2 * c
            if disc <= 0:
                return None
            sq = math.sqrt(disc)
            return ((-b - sq) / (2 * a2), (-b + sq) / (2 * a2))

        outer = roots(self.max_range_m)
        if outer is None:
            return []
        lo, hi = max(lo, outer[0]), min(hi, outer[1])
        if lo >= hi:
            return []
        intervals = [(lo, hi)]
        inner = roots(self.min_range_m)
        if inner is not None:
            intervals = [(a, b) for a, b in ((lo, min(hi, inner[0])), (max(lo, inner[1]), hi)) if b > a]
        return [((ax + a * dx, ay + a * dy), (ax + b * dx, ay + b * dy)) for a, b in intervals]


def integrate(pose: Pose2, vx: float, vy: float, wz_rad_s: float, dt: float) -> Pose2:
    """Exact pose update for a constant body-frame twist held for dt."""
    th = wz_rad_s * dt
    if abs(th) < 1e-9:
        dx, dy = vx * dt, vy * dt
    else:
        s, c = math.sin(th), math.cos(th)
        dx = (vx * s - vy * (1 - c)) / wz_rad_s
        dy = (vx * (1 - c) + vy * s) / wz_rad_s
    wx, wy = from_frame(Pose2(0.0, 0.0, pose.yaw), (dx, dy))
    return Pose2(pose.x + wx, pose.y + wy, wrap(pose.yaw + th))
