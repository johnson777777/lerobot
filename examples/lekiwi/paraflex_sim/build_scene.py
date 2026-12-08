"""Build the MuJoCo scene of the LeKiwi + ParaFlex robot from the Isaac Sim project (MJCF in assets/).

    python examples/lekiwi/paraflex_sim/build_scene.py [--config real_grab_cube.yaml]

Inputs (run export_usd.py once first):
  - assets/generated/manifest.json + meshes: the LeKiwi base and SO-ARM100 arm of lekiwi.usd, the mount of the
    ParaFlex on the wrist roll link as Isaac built it, and the scene objects (export_usd.py).
  - assets/paraflex_src/so101_paraflex.source.xml: the ParaFlex MuJoCo model (FrederikHasecke/paraflex-gripper,
    Apache-2.0): jaws, Fin Ray fins, jaw servo, wrist camera mount. Its `gripper` body goes onto the lekiwi `gripper`
    body through the mount. Change: `solmix="100"` -> `priority="1"` on the fin geoms (MuJoCo 4 has no solmix; the
    fins' solref/solimp/friction win either way).
  - configs/*.yaml: the Isaac configs (scene layout, colours, cameras, start pose, joint limits).
Output: assets/<config stem>.xml (robot and scene in one file; meshes relative to assets/).

What is ported as is: link meshes and joint frames of lekiwi.usd (so the offset sets and start poses of the Isaac
project stay valid), the planar base joints base_x/base_y/base_theta of lekiwi.usd with velocity actuators (no wheel
physics, as in Isaac), the camera poses and fields of view, object meshes/collision shapes/masses, colours.
What is MuJoCo's own: arm actuators = the STS3215 class of the ParaFlex/SO-101 MJCF, gravity compensation of the arm
(Isaac turns the arm's gravity off), the jaw actuator and fin model of the ParaFlex MJCF.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
from paraflex_config import ASSETS, linear_to_srgb, load_config

PF_SRC = ASSETS / "paraflex_src" / "so101_paraflex.source.xml"
GEN = ASSETS / "generated"
ARM_LINKS = ("shoulder", "upper_arm", "lower_arm", "wrist", "gripper")
ARM_CHAIN = (
    ("shoulder_pan", "base", "shoulder"),
    ("shoulder_lift", "shoulder", "upper_arm"),
    ("elbow_flex", "upper_arm", "lower_arm"),
    ("wrist_flex", "lower_arm", "wrist"),
    ("wrist_roll", "wrist", "gripper"),
)
WHEELS = (
    ("fix_back_wheel", "wheel_back"),
    ("fix_left_wheel", "wheel_left"),
    ("fix_right_wheel", "wheel_right"),
)
TIMESTEP = 1.0 / 600.0  # 20 physics steps per 30 Hz control step
STS3215_FORCE = 3.35  # N m, the arm actuators of the ParaFlex MJCF


# ------------------------------------------------------------------------------------------------ helpers
def f(v, nd=7) -> str:
    return " ".join(f"{float(x):.{nd}g}" for x in np.atleast_1d(v))


def quat_to_mat(q) -> np.ndarray:
    w, x, y, z = np.asarray(q, dtype=float) / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def mat_to_quat(r) -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(r, dtype=float).ravel())
    return q if q[0] >= 0 else -q


def tf(pos, quat) -> np.ndarray:
    m = np.eye(4)
    m[:3, :3] = quat_to_mat(quat)
    m[:3, 3] = pos
    return m


def pose_attrs(m: np.ndarray) -> dict:
    return {"pos": f(m[:3, 3]), "quat": f(mat_to_quat(m[:3, :3]))}


def yaw_quat(deg: float) -> np.ndarray:
    a = math.radians(deg) / 2
    return np.array([math.cos(a), 0.0, 0.0, math.sin(a)])


def look_at_xyaxes(pos, target) -> str:
    """MuJoCo camera xyaxes for a camera at pos looking at target, z up."""
    fwd = np.asarray(target, float) - np.asarray(pos, float)
    fwd /= np.linalg.norm(fwd)
    x = np.cross(fwd, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    y = np.cross(x, fwd)
    return f(np.concatenate([x, y]))


def rgba_srgb(rgb_srgb, a=1.0) -> str:
    return f([*rgb_srgb, a], 4)


class Materials:
    """One <material> per distinct rgba."""

    def __init__(self, asset: ET.Element):
        self.asset, self.names = asset, {}

    def __call__(self, rgba) -> str:
        key = tuple(round(float(c), 3) for c in rgba)
        if key not in self.names:
            name = "c_" + "_".join(f"{int(round(c * 1000)):04d}" for c in key)
            ET.SubElement(self.asset, "material", name=name, rgba=f(key, 4), specular="0.1", shininess="0.1")
            self.names[key] = name
        return self.names[key]


def mesh_asset(asset: ET.Element, name: str, file: str) -> str:
    """One <mesh> per file (objects that share a USD, as the two M5 screws, share their meshes); `name` is used for the
    first one. inertia="shell": thin visual meshes have no volume; the bodies give their inertia explicitly."""
    for m in asset.iter("mesh"):
        if m.get("file") == f"generated/{file}":
            return m.get("name")
    ET.SubElement(asset, "mesh", name=name, file=f"generated/{file}", inertia="shell")
    return name


# Visual meshes with more faces than this are thinned by vertex clustering (the omni wheels of lekiwi.usd have
# 314k faces each, two thirds of the scene, and slow every camera down; they barely show in the policy cameras).
DECIMATE_FACES, DECIMATE_CELL_M = 100_000, 0.0015


def decimated(file: str) -> str:
    """OBJ with vertices merged on a DECIMATE_CELL_M grid (cached next to the source)."""
    src, dst = GEN / file, GEN / "decimated" / file
    if dst.exists() and dst.stat().st_mtime >= src.stat().st_mtime:
        return str(Path("decimated") / file)
    verts, faces = [], []
    for line in src.read_text().splitlines():
        if line.startswith("v "):
            verts.append([float(x) for x in line.split()[1:4]])
        elif line.startswith("f "):
            faces.append([int(x.split("/")[0]) - 1 for x in line.split()[1:4]])
    v, fc = np.array(verts), np.array(faces)
    keys = np.floor(v / DECIMATE_CELL_M).astype(np.int64)
    _, inverse = np.unique(keys, axis=0, return_inverse=True)
    inverse = inverse.ravel()
    nv = np.zeros((inverse.max() + 1, 3))
    np.add.at(nv, inverse, v)
    nv /= np.bincount(inverse)[:, None]
    nf = inverse[fc]
    nf = nf[(nf[:, 0] != nf[:, 1]) & (nf[:, 1] != nf[:, 2]) & (nf[:, 0] != nf[:, 2])]
    nf = np.unique(nf, axis=0)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("w") as fh:
        fh.write("".join(f"v {x:.7g} {y:.7g} {z:.7g}\n" for x, y, z in nv))
        fh.write("".join(f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in nf))
    print(f"  decimated {file}: {len(fc)} -> {len(nf)} faces")
    return str(Path("decimated") / file)


def visual_file(g: dict) -> str:
    n_faces = (
        sum(1 for line in (GEN / g["file"]).open() if line.startswith("f "))
        if g.get("npts", 0) > 30_000
        else 0
    )
    return decimated(g["file"]) if n_faces > DECIMATE_FACES else g["file"]


# ------------------------------------------------------------------------------------------------ robot
def robot_color(link: str, geom: dict, cfg: dict) -> list[float] | None:
    """The colours of the spawned robot in Isaac (scene.yaml robot.colors): white arm, black base."""
    colors = cfg["robot"].get("colors", {})
    part = geom["path"].split("/")[-2] if "/" in geom["path"] else geom["name"]
    material = geom.get("material")
    if link in colors.get("base_links", ()) and material in colors.get("repaint", ()):
        keep_white = any(part.startswith(p) for p in colors.get("arm_parts", ()))
        return [*linear_to_srgb(colors["arm" if keep_white else "base"]).tolist(), 1.0]
    if link not in colors.get("base_links", ()) and material == "material_a_3d_printed":
        return [*linear_to_srgb(colors["arm"]).tolist(), 1.0]
    return geom.get("rgba")


def add_link_geoms(body: ET.Element, link: str, man_link: dict, cfg: dict, asset, mats: Materials) -> None:
    for i, g in enumerate(man_link["geoms"]):
        if g["type"] != "mesh":
            raise ValueError(f"robot link {link}: only mesh geoms expected, got {g['type']}")
        if g["visual"]:
            name = mesh_asset(asset, f"lk_{link}_{i:03d}", visual_file(g))
            ET.SubElement(
                body,
                "geom",
                {
                    "class": "lk_visual",
                    "mesh": name,
                    "material": mats(robot_color(link, g, cfg) or [0.5, 0.5, 0.5, 1]),
                },
            )
        if g["collision"]:
            name = mesh_asset(asset, f"lk_{link}_{i:03d}c", g["file"])
            ET.SubElement(body, "geom", {"class": "lk_collision", "mesh": name, "name": f"{link}_col{i:03d}"})


def add_inertial(body: ET.Element, inertial: dict | None, mass_override: float | None = None) -> None:
    if not inertial:
        return
    ET.SubElement(
        body,
        "inertial",
        pos=f(inertial.get("com", [0, 0, 0])),
        quat=f(inertial.get("principal_quat", [1, 0, 0, 0])),
        mass=f(mass_override or inertial["mass"]),
        diaginertia=f(inertial["diag_inertia"]),
    )


def joint_tf(j: dict) -> tuple[np.ndarray, np.ndarray]:
    """child pose in the parent body frame at q = 0, and the joint frame in the child body frame."""
    t0, t1 = tf(j["pos0"], j["quat0"]), tf(j["pos1"], j["quat1"])
    return t0 @ np.linalg.inv(t1), t1


def axis_vec(name: str) -> np.ndarray:
    return np.eye(3)["XYZ".index(name)]


def paraflex_gripper_parts(pf_root: ET.Element) -> tuple[ET.Element, list[ET.Element]]:
    """The MJCF `gripper` body: its inertial and the children that go into the mount frame."""
    grip = next(b for b in pf_root.iter("body") if b.get("name") == "gripper")
    inertial = grip.find("inertial")
    parts = [copy.deepcopy(c) for c in grip if c.tag not in ("joint", "inertial")]
    for p in parts:
        for b in [p] if p.tag == "body" else []:
            for bb in b.iter("body"):
                bb.set(
                    "gravcomp", "1"
                )  # Isaac disables gravity on all gripper bodies (lekiwi_env_cfg disable_arm_gravity)
    return inertial, parts


def build_robot(man: dict, pf_root: ET.Element, cfg: dict, world: ET.Element, asset, mats) -> dict:
    rob = man["robot"]
    links, joints = rob["links"], rob["joints"]
    # Root height: the lowest collision point of base and wheels sits surface_clearance above the floor (Isaac spawn).
    min_z = math.inf
    for link, jname in (("base", None), *((w, j) for j, w in WHEELS)):
        t = np.eye(4) if jname is None else joint_tf(joints[jname])[0]
        for g in links[link]["geoms"]:
            if g["collision"]:
                v = np.loadtxt(GEN / g["file"], usecols=(1, 2, 3), comments="f", dtype=float)
                min_z = min(min_z, float(((t[:3, :3] @ v.T).T + t[:3, 3])[:, 2].min()))
    root_z = cfg["robot"].get("surface_clearance", 0.003) - min_z

    base = ET.SubElement(world, "body", name="base", pos=f([0, 0, root_z]))
    ET.SubElement(base, "joint", name="base_x", type="slide", axis="1 0 0", **{"class": "base_dof"})
    ET.SubElement(base, "joint", name="base_y", type="slide", axis="0 1 0", **{"class": "base_dof"})
    ET.SubElement(base, "joint", name="base_theta", type="hinge", axis="0 0 1", **{"class": "base_dof"})
    add_inertial(base, links["base"]["inertial"])
    add_link_geoms(base, "base", links["base"], cfg, asset, mats)
    ET.SubElement(base, "site", name="base_center", pos="0 0 0", size="0.005", group="4")
    for jname, wheel in WHEELS:
        body = ET.SubElement(base, "body", name=wheel, **pose_attrs(joint_tf(joints[jname])[0]))
        add_inertial(body, links[wheel]["inertial"])
        add_link_geoms(body, wheel, links[wheel], cfg, asset, mats)

    # front camera (scene.yaml cameras.front: pose in the base frame, OpenGL convention = MuJoCo's)
    cams = cfg["cameras"]
    fc = cams["front"]
    f_px = fc["focal_length"] / fc["horizontal_aperture"] * fc["width"]
    ET.SubElement(
        base,
        "camera",
        name="front",
        pos=f(fc["pos"]),
        quat=f(fc["rot"]),
        fovy=f(math.degrees(2 * math.atan(fc["height"] / 2 / f_px))),
        resolution=f"{fc['width']} {fc['height']}",
    )

    limits = cfg["robot"].get("joint_limits_deg", {})
    parent = base
    for jname, _, child in ARM_CHAIN:
        j = joints[jname]
        child_pose, jframe = joint_tf(j)
        body = ET.SubElement(parent, "body", name=child, gravcomp="1", **pose_attrs(child_pose))
        lo, hi = limits.get(jname, (j["lower"], j["upper"]))
        ET.SubElement(
            body,
            "joint",
            name=jname,
            type="hinge",
            pos=f(jframe[:3, 3]),
            axis=f(jframe[:3, :3] @ axis_vec(j["axis"])),
            range=f(np.radians([lo, hi])),
            **{"class": "sts3215"},
        )
        if child == "gripper":
            pf_inertial, parts = paraflex_gripper_parts(pf_root)
            mount = tf(man["mount"]["pos"], man["mount"]["quat"])
            ip = tf(
                [float(x) for x in pf_inertial.get("pos").split()],
                [float(x) for x in pf_inertial.get("quat").split()],
            )
            ET.SubElement(
                body,
                "inertial",
                mass=pf_inertial.get("mass"),
                diaginertia=pf_inertial.get("diaginertia"),
                **pose_attrs(mount @ ip),
            )
            # gripper point of the Isaac robot json (9 mm behind the fin tips), and the wrist camera of paraflex.yaml
            rj = man["mount"]["robot_json"]
            ET.SubElement(
                body, "site", name="gripper_point", pos=f(rj["gripper_point"]), size="0.004", group="4"
            )
            wc, cam = cams["wrist"], rj["wrist_camera_ros"]
            r_ros = quat_to_mat(cam["quat_wxyz"])
            roll = math.radians(wc.get("roll_deg", 90.0))
            rz = np.array(
                [[math.cos(roll), -math.sin(roll), 0], [math.sin(roll), math.cos(roll), 0], [0, 0, 1]]
            )
            r_gl = r_ros @ np.diag([1.0, -1.0, -1.0]) @ rz
            f_px = wc["focal_length"] / wc.get("horizontal_aperture", 36.83) * wc["width"]
            ET.SubElement(
                body,
                "camera",
                name="wrist",
                pos=f(cam["pos"]),
                quat=f(mat_to_quat(r_gl)),
                fovy=f(math.degrees(2 * math.atan(wc["height"] / 2 / f_px))),
                resolution=f"{wc['width']} {wc['height']}",
            )
            frame = ET.SubElement(
                body, "frame", name="paraflex_mount", childclass="so101_new_calib", **pose_attrs(mount)
            )
            frame.extend(parts)
        else:
            add_inertial(body, links[child]["inertial"])
            add_link_geoms(body, child, links[child], cfg, asset, mats)
        parent = body
    return {"root_z": root_z}


# ------------------------------------------------------------------------------------------------ objects
def bbox_of(geoms: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    for g in geoms:
        if g["type"] == "mesh":
            v = np.loadtxt(GEN / g["file"], usecols=(1, 2, 3), comments="f", dtype=float)
        else:
            r = quat_to_mat(g["quat"])
            s = np.array(g["size"])
            ext = (
                np.array([s[0], s[0], s[1]])
                if g["type"] in ("cylinder", "capsule")
                else (np.full(3, s[0]) if g["type"] == "sphere" else s)
            )
            corners = np.array([[a, b, c] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)]) * ext
            v = (r @ corners.T).T + g["pos"]
        lo, hi = np.minimum(lo, v.min(0)), np.maximum(hi, v.max(0))
    return lo, hi


def add_object_geoms(body: ET.Element, oid: str, man_body: dict, asset, mats, friction: float) -> None:
    for i, g in enumerate(man_body["geoms"]):
        attrs = {}
        if g["type"] == "mesh":
            attrs.update(type="mesh", mesh=mesh_asset(asset, f"{oid}_{man_body['name']}_{i:03d}", g["file"]))
        else:
            attrs.update(type=g["type"], size=f(g["size"]), pos=f(g["pos"]), quat=f(g["quat"]))
        if g["visual"] and g["collision"]:
            attrs.update({"class": "obj_both"})
        elif g["visual"]:
            attrs.update({"class": "obj_visual"})
        else:
            attrs.update({"class": "obj_collision"})
        if g["visual"]:
            attrs["material"] = mats(g.get("rgba") or [0.6, 0.6, 0.6, 1.0])
        if g["collision"]:
            attrs.update(name=f"{oid}_{man_body['name']}_col{i:03d}", friction=f([friction, 0.005, 0.0001]))
        ET.SubElement(body, "geom", attrs)


def object_inertial(body: ET.Element, man_body: dict) -> None:
    inert = man_body.get("inertial") or {}
    mass = inert.get("mass") or 0.01
    col = [g for g in man_body["geoms"] if g["collision"]] or man_body["geoms"]
    lo, hi = bbox_of(col)
    com = inert.get("com", ((lo + hi) / 2).tolist())
    d = hi - lo
    diag = (
        inert.get("diag_inertia")
        or (
            mass / 12.0 * np.array([d[1] ** 2 + d[2] ** 2, d[0] ** 2 + d[2] ** 2, d[0] ** 2 + d[1] ** 2])
        ).tolist()
    )
    ET.SubElement(body, "inertial", pos=f(com), mass=f(mass), diaginertia=f(np.maximum(diag, 1e-9)))


def build_objects(man: dict, cfg: dict, world: ET.Element, asset, mats) -> list[str]:
    friction = cfg.get("physics", {}).get("static_friction", 0.6)
    built = []
    for oid, ocfg in cfg.get("objects", {}).items():
        mo = man["objects"].get(ocfg.get("usd"))  # export_usd.py keys the objects by their USD path
        if mo is None:
            print(f"  object {oid}: {ocfg.get('usd')} not exported (rerun export_usd.py), skipped")
            continue
        x, y, yaw = ocfg["pose"]
        z = ocfg.get("z", 0.0)
        kind = ocfg["kind"]
        root_attrs = {"name": oid, "pos": f([x, y, z]), "quat": f(yaw_quat(yaw))}
        if kind == "rigid":
            body = ET.SubElement(world, "body", root_attrs)
            ET.SubElement(body, "freejoint", name=f"{oid}_free")
            mb = mo["bodies"][0]
            object_inertial(body, mb)
            add_object_geoms(body, oid, mb, asset, mats, friction)
        elif kind == "fixed":
            body = ET.SubElement(world, "body", root_attrs, mocap="true")
            for mb in mo["bodies"]:
                add_object_geoms(body, oid, mb, asset, mats, friction)
        elif kind == "articulated":
            base_name = ocfg.get("base")
            housing = next(b for b in mo["bodies"] if b["name"] == base_name)
            body = ET.SubElement(world, "body", root_attrs, mocap="true")
            add_object_geoms(body, oid, housing, asset, mats, friction)
            for j in mo["joints"]:
                child = j["body1"][0].split("/")[-1]
                mb = next(b for b in mo["bodies"] if b["name"] == child)
                child_pose, jframe = joint_tf(j)
                cb = ET.SubElement(body, "body", name=f"{oid}_{child}", **pose_attrs(child_pose))
                drive = j.get("drive") or {}
                ET.SubElement(
                    cb,
                    "joint",
                    name=f"{oid}_{j['name']}",
                    type="slide",
                    pos=f(jframe[:3, 3]),
                    axis=f(jframe[:3, :3] @ axis_vec(j["axis"])),
                    range=f([j["lower"], j["upper"]]),
                    damping=f(drive.get("damping") or 1.0),
                    frictionloss="0.05",
                )
                object_inertial(cb, mb)
                add_object_geoms(cb, f"{oid}_{child}", mb, asset, mats, friction)
        else:
            print(f"  object {oid}: kind {kind} not supported, skipped")
            continue
        built.append(oid)
    return built


# ------------------------------------------------------------------------------------------------ scene
def build_room(cfg: dict, world: ET.Element, asset) -> None:
    bg = cfg["background"]
    floor_rgb = bg["color_srgb"]
    ET.SubElement(
        asset, "material", name="floor", rgba=rgba_srgb(floor_rgb), specular="0.05", shininess="0.05"
    )
    ET.SubElement(
        asset, "material", name="wall", rgba=rgba_srgb(bg.get("wall_color_srgb", floor_rgb)), specular="0"
    )
    sx, sy, _ = bg.get("floor_size", [8.0, 8.0, 0.04])
    friction = cfg.get("physics", {}).get("static_friction", 0.6)
    ET.SubElement(
        world,
        "geom",
        name="floor",
        type="plane",
        size=f([sx / 2, sy / 2, 0.05]),
        material="floor",
        friction=f([friction, 0.005, 0.0001]),
    )
    # Room as leisaac lekiwi_new_env/env_cfg.py builds it: the back wall centred on back_wall_y, a dark band in front of
    # its foot (panel), upright side partitions, and the backdrop sweep (a concave quarter circle of flat strips).
    # A config can drop the back wall (back_wall_y: ~), e.g. the closed arena of arena_final.yaml.
    wy, wh, wt = bg.get("back_wall_y"), bg.get("wall_height", 2.0), bg.get("wall_thickness", 0.025)
    if wy is not None:
        ET.SubElement(
            world,
            "geom",
            name="back_wall",
            type="box",
            pos=f([0, wy, wh / 2]),
            size=f([sx / 2, wt / 2, wh / 2]),
            material="wall",
        )
    panel = bg.get("panel") if wy is not None else None
    if panel:
        pt = panel.get("thickness", 0.02)
        ET.SubElement(asset, "material", name="panel", rgba=rgba_srgb(panel["color_srgb"]), specular="0")
        ET.SubElement(
            world,
            "geom",
            name="wall_panel",
            type="box",
            pos=f([0, wy - wt / 2 - pt / 2, panel["height"] / 2]),
            size=f([sx / 2, pt / 2, panel["height"] / 2]),
            material="panel",
        )
    for i, p in enumerate(bg.get("partitions") or []):
        (y0, y1), pt = p["y"], p.get("thickness", 0.02)
        name = f"partition_{i}"
        ET.SubElement(asset, "material", name=name, rgba=rgba_srgb(p["color_srgb"]), specular="0")
        ET.SubElement(
            world,
            "geom",
            name=name,
            type="box",
            pos=f([p["x"], (y0 + y1) / 2, p["height"] / 2]),
            size=f([pt / 2, (y1 - y0) / 2, p["height"] / 2]),
            material=name,
        )
    arena = bg.get("arena")
    if arena:  # a closed square of walls (MuJoCo-only scenes, configs/arena_*.yaml)
        (ax, ay), (iw, idp) = arena.get("centre", [0.0, 0.0]), arena["inner_size"]
        at, ah = arena.get("thickness", 0.02), arena.get("height", 0.6)
        ET.SubElement(asset, "material", name="arena_wall", rgba=rgba_srgb(arena["color_srgb"]), specular="0")
        panels = arena.get("panels")  # fabric panels with gaps between them and a tripod pole at every junction
        if not panels:
            for name, pos, size in (
                ("north", [ax, ay + idp / 2 + at / 2], [iw / 2 + at, at / 2]),
                ("south", [ax, ay - idp / 2 - at / 2], [iw / 2 + at, at / 2]),
                ("east", [ax + iw / 2 + at / 2, ay], [at / 2, idp / 2]),
                ("west", [ax - iw / 2 - at / 2, ay], [at / 2, idp / 2]),
            ):
                ET.SubElement(
                    world,
                    "geom",
                    name=f"arena_{name}",
                    type="box",
                    pos=f([*pos, ah / 2]),
                    size=f([*size, ah / 2]),
                    material="arena_wall",
                )
        else:
            pw, gap = panels["width"], panels.get("gap", 0.01)
            pole = panels.get("pole", {})
            pr, foot = pole.get("radius", 0.006), pole.get("foot_radius", 0.05)
            ET.SubElement(asset, "material", name="arena_pole", rgba=rgba_srgb(pole.get("color_srgb", [0.8, 0.8, 0.8])),
                          specular="0.5")
            ET.SubElement(asset, "material", name="arena_foot", rgba=rgba_srgb(pole.get("foot_srgb", [0.05, 0.05, 0.05])),
                          specular="0.2")
            # walls: (name, start corner, unit direction along the wall, outward normal, length)
            x0, x1, y0, y1 = ax - iw / 2, ax + iw / 2, ay - idp / 2, ay + idp / 2
            corners = set()
            for name, (sx_, sy_), (dx, dy), (nx, ny), length in (
                ("north", (x0, y1), (1, 0), (0, 1), iw),
                ("south", (x0, y0), (1, 0), (0, -1), iw),
                ("east", (x1, y0), (0, 1), (1, 0), idp),
                ("west", (x0, y0), (0, 1), (-1, 0), idp),
            ):
                if name in arena.get("open", []):
                    continue
                n_p = max(1, round(length / (pw + gap)))
                step = length / n_p
                for k in range(n_p):
                    c = (k + 0.5) * step
                    half = (step - gap) / 2
                    cx, cy = sx_ + dx * c + nx * at / 2, sy_ + dy * c + ny * at / 2
                    size = [half, at / 2] if dx else [at / 2, half]
                    ET.SubElement(world, "geom", name=f"arena_{name}{k}", type="box", pos=f([cx, cy, ah / 2]),
                                  size=f([*size, ah / 2]), material="arena_wall")
                for k in range(n_p + 1):
                    corners.add((round(sx_ + dx * k * step + nx * (at + pr), 4), round(sy_ + dy * k * step + ny * (at + pr), 4)))
            for i, (px, py) in enumerate(sorted(corners)):
                ET.SubElement(world, "geom", name=f"arena_pole{i}", type="cylinder", pos=f([px, py, ah / 2 + 0.02]),
                              size=f([pr, ah / 2 + 0.02]), material="arena_pole", contype="0", conaffinity="0")
                for j in range(3):  # tripod feet: three dark legs on the floor
                    a = 2 * math.pi * j / 3 + 0.3
                    ET.SubElement(world, "geom", name=f"arena_foot{i}_{j}", type="capsule",
                                  fromto=f([px, py, 0.012, px + foot * math.cos(a), py + foot * math.sin(a), 0.006]),
                                  size="0.006", material="arena_foot", contype="0", conaffinity="0")
    sweep = bg.get("sweep") if wy is not None else None
    if sweep:
        r_s, n, st = sweep["radius"], sweep.get("strips", 8), 0.002
        yw = wy - wt / 2
        ch = 2 * r_s * math.sin(math.pi / 4 / n) + 0.001  # chord of one strip + overlap
        for k in range(n):
            m = math.pi / 2 * (k + 0.5) / n  # arc angle at the middle of strip k
            ys = yw - r_s + r_s * math.sin(m) + math.sin(m) * st / 2
            zs = r_s - r_s * math.cos(m) - math.cos(m) * st / 2
            ET.SubElement(
                world,
                "geom",
                name=f"sweep_{k}",
                type="box",
                pos=f([sweep.get("x", 0.0), ys, zs]),
                quat=f([math.cos(m / 2), math.sin(m / 2), 0.0, 0.0]),
                size=f([sweep["width"] / 2, ch / 2, st / 2]),
                material="wall",
            )
    lt = cfg.get("lighting", {})
    sb = lt.get("softbox", {"eye": [-0.5, -0.5, 1.8], "target": [0.0, 0.2, 0.0]})
    d = np.asarray(sb["target"], float) - np.asarray(sb["eye"], float)
    # [P] MuJoCo has no dome or area light: headlight (ambient + diffuse) for the dome, a directional light for the softbox.
    ET.SubElement(
        world,
        "light",
        name="softbox",
        pos=f(sb["eye"]),
        dir=f(d / np.linalg.norm(d)),
        directional="true",
        diffuse="0.55 0.55 0.55",
        specular="0.05 0.05 0.05",
        castshadow="true",
    )
    ov = cfg.get("verification", {}).get("overview", {})
    if "pos" in ov:
        # scene.yaml verification.overview: 1280 x 720, focal 24 mm on a 36 mm aperture (square pixels)
        w, h = ov.get("width", 1280), ov.get("height", 720)
        f_px = ov.get("focal_length", 24.0) / ov.get("horizontal_aperture", 36.0) * w
        ET.SubElement(
            world,
            "camera",
            name="overview",
            pos=f(ov["pos"]),
            xyaxes=look_at_xyaxes(ov["pos"], ov["look_at"]),
            fovy=f(math.degrees(2 * math.atan(h / 2 / f_px))),
            resolution=f"{w} {h}",
        )


def build(config: str, out: Path | None = None) -> Path:
    cfg = load_config(config)
    man = json.loads((GEN / "manifest.json").read_text())
    pf_text = PF_SRC.read_text().replace('solmix="100"', 'priority="1"')
    pf_root = ET.fromstring(pf_text)

    root = ET.Element("mujoco", model=f"lekiwi_paraflex_{Path(config).stem}")
    ET.SubElement(root, "compiler", angle="radian", meshdir=".", autolimits="true")
    ET.SubElement(root, "option", timestep=f(TIMESTEP), cone="elliptic", impratio="10")
    vis = ET.SubElement(root, "visual")
    # fitted to the Isaac renders of scene_final.yaml (new_env_runs/m3/final_scene, overview and front): floor and backdrop
    # patches, log-ratio rms 0.20 -> 0.11; the backdrop stays ~13 % darker (no global illumination here)
    ET.SubElement(vis, "headlight", ambient="0.5 0.5 0.5", diffuse="0.4 0.4 0.4", specular="0 0 0")
    ET.SubElement(vis, "quality", shadowsize="4096")
    ET.SubElement(vis, "global", offwidth="1280", offheight="720")
    ET.SubElement(vis, "map", znear="0.005")

    default = ET.SubElement(root, "default")
    for child in pf_root.find("default"):
        default.append(copy.deepcopy(child))
    lkv = ET.SubElement(default, "default", {"class": "lk_visual"})
    ET.SubElement(lkv, "geom", type="mesh", contype="0", conaffinity="0", group="2", density="0")
    lkc = ET.SubElement(default, "default", {"class": "lk_collision"})
    ET.SubElement(lkc, "geom", type="mesh", group="3", density="0", rgba="0.5 0.5 0.9 0.3")
    for cls, attrs in (
        ("obj_visual", {"contype": "0", "conaffinity": "0", "group": "2", "density": "0"}),
        ("obj_collision", {"group": "3", "density": "0", "condim": "4", "rgba": "0.9 0.5 0.5 0.3"}),
        ("obj_both", {"group": "2", "density": "0", "condim": "4"}),
    ):
        ET.SubElement(ET.SubElement(default, "default", {"class": cls}), "geom", attrs)
    bd = ET.SubElement(default, "default", {"class": "base_dof"})
    ET.SubElement(bd, "joint", damping="0", armature="0.01")

    asset = ET.SubElement(root, "asset")
    world = ET.SubElement(root, "worldbody")
    mats = Materials(asset)
    info = build_robot(man, pf_root, cfg, world, asset, mats)

    # ParaFlex assets that the copied gripper parts use (files relative to assets/paraflex_src)
    used = {e.get(k) for e in world.iter() for k in ("mesh", "material") if e.get(k)}
    used |= {s.get("material") for s in pf_root.iter("skin")}
    arm_white = rgba_srgb(linear_to_srgb(cfg["robot"]["colors"]["arm"]))
    for a in pf_root.find("asset"):
        if a.get("name") in used:
            a = copy.deepcopy(a)
            if a.get("file"):
                a.set("file", "paraflex_src/" + a.get("file"))
            # Isaac paints the printed ParaFlex parts (body, carriers, fins: material_a_3d_printed in its USD) with the
            # arm colour of scene.yaml, like the white printed gripper of the real set
            if a.tag == "material" and a.get("name") in ("paraflex_pla", "paraflex_tpu"):
                a.set("rgba", arm_white)
            asset.append(a)

    build_room(cfg, world, asset)
    objects = build_objects(man, cfg, world, asset, mats)

    for section in ("deformable", "equality"):
        src = pf_root.find(section)
        if src is not None:
            root.append(copy.deepcopy(src))
    contact = ET.SubElement(root, "contact")
    for a, b in cfg["robot"].get("no_collision", []):
        ET.SubElement(contact, "exclude", body1=a.replace("lower_arm", "lower_arm"), body2=b)

    act = ET.SubElement(root, "actuator")
    for jname, _, _ in ARM_CHAIN:
        rng = next(j for j in world.iter("joint") if j.get("name") == jname).get("range")
        ET.SubElement(
            act,
            "general",
            name=jname,
            joint=jname,
            ctrlrange=rng,
            forcerange=f([-STS3215_FORCE, STS3215_FORCE]),
            **{"class": "sts3215"},
        )
    act.append(copy.deepcopy(next(a for a in pf_root.find("actuator") if a.get("name") == "gripper")))
    # base: velocity drives on the planar joints (Isaac: damping 100 N s/m, effort 30 N on x/y; the yaw drive here is
    # softer than Isaac's 1000 so the explicit integrator stays stable at this timestep)
    ET.SubElement(act, "velocity", name="base_x", joint="base_x", kv="100", forcerange="-30 30")
    ET.SubElement(act, "velocity", name="base_y", joint="base_y", kv="100", forcerange="-30 30")
    ET.SubElement(act, "velocity", name="base_theta", joint="base_theta", kv="5", forcerange="-100 100")

    ET.indent(root)
    out = out or ASSETS / f"{Path(config).stem}.xml"
    out.write_text(
        f"<!-- Generated by build_scene.py from configs/{Path(config).name}; do not edit. -->\n"
        + ET.tostring(root, encoding="unicode")
    )
    print(f"wrote {out}  (root height {info['root_z']:.5f} m, objects {objects})")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="real_grab_cube.yaml")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    build(args.config, args.out)


if __name__ == "__main__":
    main()
