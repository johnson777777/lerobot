"""Tests of the all-object navigation (nav_object.py, arena.TARGETS): stop regions, the heading gate, the wall-foot
line, one privileged episode to an object to be grasped.

python -m pytest examples/lekiwi/paraflex_sim/tests/test_nav_object.py -q
"""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from arena import TARGETS, reference_point  # noqa: E402
from nav_object import YawGate, wall_heading  # noqa: E402
from paraflex_config import ASSETS  # noqa: E402

needs_assets = pytest.mark.skipif(
    not (ASSETS / "generated" / "manifest.json").exists(), reason="run export_usd.py first"
)


def test_every_aim_lies_in_its_success_region():
    for oid, t in TARGETS.items():
        lo, hi = t["region"]["forward"]
        assert lo <= t["aim"] <= hi, oid
        rlo, rhi = t["region"]["right"]
        assert rlo <= 0.0 <= rhi, oid
        assert t["standoff"] > t["aim"] + 0.1, oid


def test_reference_point_turns_the_grasp_offset_with_the_object():
    # the phillips screwdriver grasps 0.045 m along its local +y; turned 90 deg CCW that is world -x
    assert reference_point("phillips_screwdriver", (1.0, 2.0), 90.0) == pytest.approx([0.955, 2.0])
    # containers: the footprint middle
    assert reference_point("green_box", (1.0, 2.0), 0.0, (1.1, 2.0)) == pytest.approx([1.1, 2.0])


def test_wall_heading_faces_the_wall():
    # robot heading 0 faces +y: the north wall (inward normal -y) is straight ahead
    assert wall_heading((0.0, -1.0)) == pytest.approx(0.0)
    assert wall_heading((1.0, 0.0)) == pytest.approx(math.pi / 2)  # west wall: turn CCW to face -x
    assert wall_heading((-1.0, 0.0)) == pytest.approx(-math.pi / 2)


def test_yaw_gate_drops_a_flip_and_relocks_on_a_lasting_change():
    g = YawGate(max_jump=30.0, relock=5)
    assert g(5.0) == 5.0
    assert g(85.0) == 5.0  # a 90 deg flip of a box edge: held
    assert g(7.0) == 7.0
    g.turn(4.0)  # the robot turned 4 deg CCW: 3 deg left to turn
    assert g(None) == pytest.approx(3.0)
    for _ in range(4):
        assert g(60.0) == pytest.approx(3.0)
    assert g(60.0) == 60.0  # five frames in a row: a real change


@pytest.fixture(scope="module")
def sim():
    from paraflex_env import ParaFlexLeKiwiSim  # noqa: PLC0415

    with ParaFlexLeKiwiSim("arena_final.yaml", cameras=("front",)) as s:
        yield s


@needs_assets
def test_wall_line_from_the_arena_centre(sim):
    import mujoco  # noqa: PLC0415
    from arena import sample_arena_layout  # noqa: PLC0415
    from nav_box import TRAVEL_POSE, FrontCamera  # noqa: PLC0415
    from nav_object import Segmenter, wall_lines  # noqa: PLC0415
    from paraflex_config import dataset_to_sim_deg  # noqa: PLC0415

    cam = FrontCamera(sim)
    layout = sample_arena_layout(sim, np.random.default_rng(0))
    sim.reset(layout=layout["objects"], robot_pose=layout["robot"], settle_s=0.2)
    jaw = float(sim.data.qpos[sim._jaw_qadr])
    seg = Segmenter(sim)
    for n in ((0.0, -1.0), (0.0, 1.0), (-1.0, 0.0), (1.0, 0.0)):
        for a in (-12.0, 0.0, 12.0):  # the turn that would square the robot up to the wall
            sim.set_base_pose(0.0, 0.0, wall_heading(n) - math.radians(a))
            sim.set_arm_sim(np.radians(dataset_to_sim_deg(np.array(TRAVEL_POSE), "C")), jaw)
            mujoco.mj_forward(sim.model, sim.data)
            lines = wall_lines(cam, sim.render("front"), seg() == Segmenter.BACKGROUND)
            front = min(lines, key=lambda ln: abs(ln["yaw_deg"] - a))
            assert front["yaw_deg"] == pytest.approx(a, abs=1.0), (n, a)
            assert front["distance"] == pytest.approx(0.9, abs=0.02), (n, a)


@needs_assets
def test_privileged_episode_reaches_a_grasp_stop(sim):
    from arena import footprints, sample_arena_layout  # noqa: PLC0415
    from nav_box import FrontCamera  # noqa: PLC0415
    from nav_object import _heights, run_episode  # noqa: PLC0415

    sim._arena_fps = footprints(sim)
    sim._arena_heights = _heights(sim)
    layout = sample_arena_layout(sim, np.random.default_rng(7))
    r = run_episode(sim, FrontCamera(sim), layout, "cutter", "privileged", max_s=40.0)
    assert r["success"], r
    assert abs(r["error_to_aim"][0]) < 0.01 and abs(r["error_to_aim"][1]) < 0.01


def test_wall_search_odometry_and_gate():
    from nav_box import FPS  # noqa: PLC0415
    from nav_object import WallSearch  # noqa: PLC0415

    s = WallSearch(room=0.3, speed=0.1)
    cmd = s()
    assert cmd["y.vel"] == pytest.approx(0.1)  # the first leg goes left
    for _ in range(FPS):  # 1 s at 0.1 m/s to the left
        s.update(np.array([0.0, 0.1, 0.0]))
    assert s.pose[:2] == pytest.approx([0.1, 0.0])
    # a point 0.5 m ahead of the robot now is 0.1 m left of the start's straight ahead
    assert s.to_start(0.0, 0.5) == pytest.approx((-0.1, 0.5))
    assert s.gate(0.0, 0.5) and not s.gate(0.0, 1.5) and not s.gate(1.0, 0.5)
    s.pose[2] = 90.0  # turned 90 deg CCW: its forward is the start's left
    assert s.to_start(0.0, 0.5) == pytest.approx((-0.6, 0.0))
    s.pose[:] = [0.3, 0.0, 0.0]  # end of the left leg: the right leg starts
    assert s()["y.vel"] == pytest.approx(-0.1)
    s.pose[0] = -0.3
    assert s() is None  # both legs done: not found


def test_parse_floors():
    from nav_object import parse_floors  # noqa: PLC0415

    assert parse_floors(["screw=80", "tool=400"]) == {"screw": 80, "tool": 400}
    with pytest.raises(ValueError):
        parse_floors(["screwdriver=80"])


@needs_assets
def test_paired_layout_puts_each_object_beside_its_container(sim):
    from arena import footprints, pairing, sample_arena_layout  # noqa: PLC0415

    sim._arena_fps = footprints(sim)
    pair = pairing(sim.cfg)
    rng = np.random.default_rng(1)
    for _ in range(5):
        layout = sample_arena_layout(sim, rng, paired=True)
        assert layout is not None
        for oid, cont in pair["partner"].items():
            side, normal = layout["walls"][oid]
            assert side == layout["walls"][cont][0], oid
            t = np.array([-normal[1], normal[0]])  # along the wall
            d = abs((np.array(layout["objects"][oid][:2]) - np.array(layout["objects"][cont][:2])) @ t)
            # origin to origin; the offset is middle to middle: allow the footprints' origin offsets
            assert pair["offset"][0] - 0.12 <= d <= pair["offset"][1] + 0.12, (oid, d)
        # pairing.own_wall: one container of a group per wall
        walls = [layout["walls"][c][0] for c in pair["groups"]]
        assert len(set(walls)) == len(walls)


def test_track_carries_an_estimate_on_odometry():
    from nav_box import FPS  # noqa: PLC0415
    from vision import Track  # noqa: PLC0415

    t = Track(lost_s=1.0)
    t.update({"forward": 1.0, "right": 0.0, "yaw_deg": 0.0}, t.pose.copy())  # 1 m ahead, wall square ahead
    for _ in range(FPS // 2):  # 0.5 s forward at 0.2 m/s: 0.1 m closer
        t.step(np.array([0.2, 0.0, 0.0]))
    assert t.get()["forward"] == pytest.approx(0.9) and t.get()["right"] == pytest.approx(0.0, abs=1e-9)
    for _ in range(FPS // 3):  # turn 90 deg CCW in 1/3 s: the target is now to the right
        t.step(np.array([0.0, 0.0, 270.0]))
    e = t.get()
    assert e["forward"] == pytest.approx(0.0, abs=0.02) and e["right"] == pytest.approx(0.9, abs=0.02)
    assert e["yaw_deg"] == pytest.approx(-90.0, abs=1.0)  # turn back CW to face the wall
    at = t.pose.copy()  # a detection of this image arrives later: it lands in the frame it was taken in
    for _ in range(5):
        t.step(np.array([0.1, 0.0, 0.0]))
    t.update({"forward": 0.0, "right": 0.9, "yaw_deg": -90.0}, at)
    assert t.get()["forward"] == pytest.approx(-5 * 0.1 / FPS, abs=0.01)
    for _ in range(FPS):  # no detection for 1 s: lost
        t.step(np.zeros(3))
    assert t.get() is None


def test_track_ignores_a_single_far_outlier():
    from vision import Track  # noqa: PLC0415

    t = Track(lost_s=1.0)
    t.update({"forward": 0.6, "right": 0.1, "yaw_deg": 0.0}, t.pose.copy())
    t.update({"forward": 0.6, "right": -0.5, "yaw_deg": 0.0}, t.pose.copy())  # one far box: kept out
    assert t.get()["right"] == pytest.approx(0.1)
    t.update({"forward": 0.6, "right": -0.5, "yaw_deg": 0.0}, t.pose.copy())  # it persists: taken
    assert t.get()["right"] == pytest.approx(-0.5)


@needs_assets
def test_floor_contact_finds_the_middle_of_a_lying_box_without_its_height(sim):
    import cv2  # noqa: PLC0415
    from nav_box import FrontCamera  # noqa: PLC0415
    from vision import floor_contact  # noqa: PLC0415

    cam = FrontCamera(sim)
    # a 16 x 3 x 2.5 cm bar lying 0.5 m ahead, 5 cm to the right, along the robot's right axis (parallel to a wall)
    mid, half, h = np.array([0.05, 0.50]), np.array([0.08, 0.015]), 0.025
    corners = [
        [mid[0] + sx * half[0], mid[1] + sy * half[1], z - cam.root_z]
        for sx in (-1, 1)
        for sy in (-1, 1)
        for z in (0.0, h)
    ]
    px = cam.project(np.array(corners))
    mask = cv2.fillConvexPoly(np.zeros((cam.h, cam.w), np.uint8), cv2.convexHull(px.astype(np.int32)), 1) > 0
    right, fwd = floor_contact(cam, mask, half[1])
    assert right == pytest.approx(mid[0], abs=0.005)
    assert fwd == pytest.approx(mid[1], abs=0.01)
    # the old way, the mask back-projected to half a wrong height (1 cm too high), is several cm short
    from vision import floor_points_cam  # noqa: PLC0415

    ys, xs = np.nonzero(mask)
    assert floor_points_cam(cam, xs + 0.5, ys + 0.5, h / 2 + 0.01)[:, 1].mean() < mid[1] - 0.03


def test_wall_search_dwells_at_each_end_and_revisits():
    from nav_box import FPS  # noqa: PLC0415
    from nav_object import WallSearch  # noqa: PLC0415

    s = WallSearch(room=0.3, dwell_s=0.5)
    s.pose[0] = 0.3  # at the end of the left leg: hold still for 0.5 s, then the right leg
    for _ in range(round(0.5 * FPS)):
        assert s()["y.vel"] == 0.0
    assert s()["y.vel"] < 0
    s.pose[0] = -0.3
    for _ in range(round(0.5 * FPS)):
        s()
    assert s() is None
    s.revisit(0.1)  # seen once at 0.1 m left of the start: drive back there
    assert s()["y.vel"] > 0
    assert WallSearch(room=0.3)() is not None  # no dwell: as before


@needs_assets
def test_stage2_boxes_keep_one_in_the_search_zone_below_better_boxes_elsewhere(sim):
    from nav_box import FrontCamera  # noqa: PLC0415
    from nav_object import WallSearch  # noqa: PLC0415
    from vision import box_near, floor_points_cam, near_small_boxes, small_boxes  # noqa: PLC0415

    cam = FrontCamera(sim)
    search = WallSearch(0.35)  # at its start: 0.25-0.90 m ahead, up to 0.85 m to either side
    rows = np.arange(cam.h - 4, dtype=float)
    fwd = floor_points_cam(cam, np.full(len(rows), cam.w / 2), rows)[:, 1]  # the rows below the horizon only
    v = float(rows[-len(fwd) :][np.argmin(abs(fwd - 0.6))])  # the row of the floor 0.6 m ahead
    # seven high-scoring boxes ending near the top of the image (on a wall, a desk) and a weaker one on the floor
    boxes = [[20 + 70 * i, 10, 70 + 70 * i, 30] for i in range(7)] + [
        [cam.w / 2 - 20, v - 8, cam.w / 2 + 20, v]
    ]
    det = {"boxes": np.array(boxes, float), "obj": np.array([0.5] * 7 + [0.1]), "scores": np.zeros((8, 1))}
    assert not any(box_near(cam, b, search.gate) for b in det["boxes"][:7])
    assert 7 not in small_boxes(det, [0], 0.05, 0.05, [])  # the best 6 by score alone leave it out
    kept, every = near_small_boxes(det, [0], 0.05, 0.05, [], cam, search.gate)
    assert kept == [7] and len(every) == 8


@needs_assets
def test_rotated_camera_model_matches_the_rotated_image(sim):
    from nav_box import FrontCamera  # noqa: PLC0415
    from vision import rotate_camera  # noqa: PLC0415

    cam = FrontCamera(sim)
    cam.cx, cam.cy = cam.cx + 17.0, cam.cy + 28.0  # off-centre, as the calibrated cameras of the Isaac scene
    pts = np.array([[0.0, 0.6, -cam.root_z], [0.2, 0.9, -cam.root_z], [-0.1, 0.5, -cam.root_z]])
    u, v = cam.project(pts).T
    img = np.zeros((cam.h, cam.w), bool)
    img[v.astype(int), u.astype(int)] = True
    for k in range(4):
        c = rotate_camera(cam, k)
        q = c.project(pts)
        r = np.rot90(img, k)
        assert r.shape == (c.h, c.w)
        assert all(
            r[int(y), int(x)] or r[int(y) - 1 : int(y) + 2, int(x) - 1 : int(x) + 2].any() for x, y in q
        )
        back = np.array([c.floor_point(x, y) for x, y in q])  # and back onto the floor
        assert np.abs(back - pts[:, :2]).max() < 1e-6
