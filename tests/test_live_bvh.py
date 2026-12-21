# SPDX-License-Identifier: Apache-2.0
"""Recorded motion read from BVH text and handed to the retargeter. The files here are written by the tests."""
import numpy as np

from starforge.live import bvh
from starforge.live.retarget import retarget

TINY = """HIERARCHY
ROOT Base
{
	OFFSET 0.0 0.0 0.0
	CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
	JOINT Arm
	{
		OFFSET 10.0 0.0 0.0
		CHANNELS 3 Zrotation Xrotation Yrotation
		JOINT Hand
		{
			OFFSET 5.0 0.0 0.0
			CHANNELS 6 Xposition Yposition Zposition Yrotation Xrotation Zrotation
			End Site
			{
				OFFSET 1.0 0.0 0.0
			}
		}
	}
	JOINT Leg
	{
		OFFSET 0.0 -4.0 0.0
		CHANNELS 3 Zrotation Xrotation Yrotation
		End Site
		{
			OFFSET 0.0 -1.0 0.0
		}
	}
}
MOTION
Frames: 2
Frame Time: 0.0333333
0 0 0  0 0 0   0 0 0   5 0 0  0 0 0   0 0 0
1 2 3  90 0 0  0 90 0  6 0 0  0 0 90  30 20 10
"""


def rx(a):
    c, s = np.cos(np.radians(a)), np.sin(np.radians(a))
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def ry(a):
    c, s = np.cos(np.radians(a)), np.sin(np.radians(a))
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rz(a):
    c, s = np.cos(np.radians(a)), np.sin(np.radians(a))
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def test_read_gives_the_skeleton_and_each_frame(tmp_path):
    path = tmp_path / "tiny.bvh"
    path.write_text(TINY, encoding="ascii")
    m = bvh.read(path)
    assert m.names == ("Base", "Arm", "Hand", "Leg") and list(m.parents) == [-1, 0, 1, 0]  # end sites are no joints
    assert np.allclose(m.offsets, [[0, 0, 0], [10, 0, 0], [5, 0, 0], [0, -4, 0]]) and abs(m.fps - 30.0) < 1e-3
    assert m.rot.shape == (2, 4, 3, 3) and np.allclose(m.rot[0], np.eye(3))
    # channels turn in the order they are listed: Z then X then Y means Rz @ Rx @ Ry
    assert np.allclose(m.rot[1, 0], rz(90)) and np.allclose(m.rot[1, 1], rx(90))
    assert np.allclose(m.rot[1, 2], rz(90)) and np.allclose(m.rot[1, 3], rz(30) @ rx(20) @ ry(10))
    # a joint's place in its parent is its position channels where it has them, else its offset
    assert np.allclose(m.pos[1], [[1, 2, 3], [10, 0, 0], [6, 0, 0], [0, -4, 0]])
    world, at = m.world()
    assert np.allclose(at[0], [[0, 0, 0], [10, 0, 0], [15, 0, 0], [0, -4, 0]])
    assert np.allclose(at[1], [[1, 2, 3], [1, 12, 3], [1, 18, 3], [5, 2, 3]])  # the base turned a quarter about Z
    assert np.allclose(world[1, 2], rz(90) @ rx(90) @ rz(90))


# A body built the way capture skeletons are: at rest its joints are not turned like the world (the own X of the
# spine's and the legs' joints is up, the own X of each arm's joints runs out along the arm).
UP = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])  # a joint's own X is up, its own Z forward
NAMES = ("pelvis", "l_hip", "r_hip", "spine", "l_knee", "r_knee", "chest", "l_ankle", "r_ankle", "l_toe", "r_toe", "neck",
         "l_collar", "r_collar", "head", "l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_wrist", "r_wrist")
PARENT = (-1, 0, 0, 0, 1, 2, 3, 4, 5, 7, 8, 6, 6, 6, 11, 12, 13, 15, 16, 17, 18)
T_POSE = np.array([[0, 90, 0], [9, 86, 0], [-9, 86, 0], [0, 100, 0], [9, 46, 0], [-9, 46, 0], [0, 120, 0], [9, 8, 0], [-9, 8, 0],
                   [9, 2, 12], [-9, 2, 12], [0, 142, 0], [3, 138, 0], [-3, 138, 0], [0, 152, 0], [17, 138, 0], [-17, 138, 0],
                   [44, 138, 0], [-44, 138, 0], [68, 138, 0], [-68, 138, 0]], float)  # cm; Y up, facing +Z, left is +X
TURNED = {n: UP for n in NAMES} | {n: np.eye(3) for n in ("l_shoulder", "l_elbow", "l_wrist")} | {
    n: np.diag([-1.0, -1.0, 1.0]) for n in ("r_shoulder", "r_elbow", "r_wrist")}  # the arms: own X runs out along the arm
PROFILE = bvh.Profile(
    joints=("pelvis", "l_hip", "r_hip", "spine", "l_knee", "r_knee", "chest", "l_ankle", "r_ankle", "chest", "l_toe", "r_toe",
            "neck", "l_collar", "r_collar", "head", "l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_wrist", "r_wrist"),
    turned=TURNED, unit=0.01, ball_height=0.02)


def body_file(path, frames):
    """Writes the body as BVH; frames: (T, 21, 3, 3) world rotations from the T
    pose and (T, 3) pelvis positions in cm."""
    turned, hips = frames
    built = np.stack([TURNED[n] for n in NAMES])
    world = turned @ built  # what each joint's own axes are in the world
    rows, lines = [], ["HIERARCHY"]

    def emit(j, depth):
        pad = "\t" * depth
        off = T_POSE[j] if PARENT[j] < 0 else built[PARENT[j]].T @ (T_POSE[j] - T_POSE[PARENT[j]])
        lines.extend([f"{pad}{'ROOT' if PARENT[j] < 0 else 'JOINT'} {NAMES[j]}", pad + "{",
                      f"{pad}\tOFFSET {off[0]:.6f} {off[1]:.6f} {off[2]:.6f}",
                      f"{pad}\tCHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation"])
        kids = [k for k in range(len(NAMES)) if PARENT[k] == j]
        for k in kids:
            emit(k, depth + 1)
        if not kids:
            lines.extend([pad + "\tEnd Site", pad + "\t{", pad + "\t\tOFFSET 0.0 0.0 0.0", pad + "\t}"])
        lines.append(pad + "}")

    emit(0, 0)
    order = []

    def visit(j):
        order.append(j)
        for k in range(len(NAMES)):
            if PARENT[k] == j:
                visit(k)

    visit(0)
    for t in range(len(hips)):
        row = []
        for j in order:
            local = world[t, j] if PARENT[j] < 0 else world[t, PARENT[j]].T @ world[t, j]
            x = np.arcsin(np.clip(local[2, 1], -1, 1))  # local = Rz @ Rx @ Ry
            z, y = np.arctan2(-local[0, 1], local[1, 1]), np.arctan2(-local[2, 0], local[2, 2])
            at = hips[t] if PARENT[j] < 0 else built[PARENT[j]].T @ (T_POSE[j] - T_POSE[PARENT[j]])
            row += [*at, *np.degrees([z, x, y])]
        rows.append(" ".join(f"{v:.6f}" for v in row))
    lines.extend(["MOTION", f"Frames: {len(hips)}", "Frame Time: 0.0333333", *rows])
    path.write_text("\n".join(lines) + "\n", encoding="ascii")


def test_source_stands_the_body_in_a_t_and_turns_it_from_there(tmp_path):
    """The file's joints are turned every which way at rest; the source handed to the retargeter is the same motion
    measured from the body standing in a T: unturned where the performer stands in a T, and a bend that is a bend."""
    n = 3
    turned = np.tile(np.eye(3), (n, len(NAMES), 1, 1))
    hips = np.tile(T_POSE[0], (n, 1))
    turned[1, :] = ry(60)  # frame 1: the whole body turns to its left
    hips[1] += [30.0, 0.0, 0.0]
    for j in (4, 7, 9):  # frame 2: the left knee bent back by 40 degrees (shank, foot and toes follow)
        turned[2, j] = rx(40)
    body_file(tmp_path / "body.bvh", (turned, hips))
    rotmat, transl, rest, parents, floor = bvh.source(bvh.read(tmp_path / "body.bvh"), PROFILE)
    assert rotmat.shape == (n, 22, 3, 3) and rest.shape == (22, 3) and list(parents[:4]) == [-1, 0, 0, 0]
    assert np.allclose(rest[[0, 1, 4, 7, 10]], T_POSE[[0, 1, 4, 7, 9]] * 0.01 + [0, floor, 0], atol=1e-6)  # metres
    assert abs(rest[10, 1] - floor - 0.02) < 1e-9 and np.allclose(rest[9], rest[6])  # no third spine joint: a copy
    assert np.allclose(rotmat[0], np.eye(3), atol=1e-6) and np.allclose(transl[0], 0, atol=1e-6)
    assert np.allclose(rotmat[1, 0], ry(60), atol=1e-6) and np.allclose(rotmat[1, 1:], np.eye(3), atol=1e-6)
    assert np.allclose(transl[1], [0.3, 0, 0], atol=1e-6)
    assert np.allclose(rotmat[2, 4], rx(40), atol=1e-6) and np.allclose(rotmat[2, [0, 1, 7, 10, 5]], np.eye(3), atol=1e-6)


def test_a_recorded_walk_reaches_her_rig(tmp_path, her_rig):
    """End to end on the retargeter: a file in which the body sways and steps in place comes out as a clip on the
    live rig, feet under her, upright, nothing turned over."""
    n = 60
    turned = np.tile(np.eye(3), (n, len(NAMES), 1, 1))
    swing = 25 * np.sin(np.linspace(0, 4 * np.pi, n))
    for t in range(n):
        turned[t, [1, 4, 7, 9]] = rx(-swing[t])  # left leg forward as the right goes back
        turned[t, [2, 5, 8, 10]] = rx(swing[t])
    hips = np.tile(T_POSE[0], (n, 1)) + np.stack([np.zeros(n), -3 * np.abs(np.sin(np.linspace(0, 4 * np.pi, n))), np.linspace(0, 80, n)], 1)
    body_file(tmp_path / "walk.bvh", (turned, hips))
    m = bvh.read(tmp_path / "walk.bvh")
    clip = retarget(*bvh.source(m, PROFILE), her_rig, m.fps)
    assert len(clip.root) == n and np.all(np.isfinite(clip.quats))
    assert clip.root[-1, 1] - clip.root[0, 1] > 0.5  # she went forward (engine +Y)
    rest_z = float(her_rig.rest_world[her_rig.index("hips"), 2])
    assert np.all(np.abs(clip.root[:, 2] - rest_z) < 0.12)  # hips near their standing height: upright, feet below


def test_the_bandai_namco_profile_stands_a_body_built_its_way_in_a_t(tmp_path):
    """A skeleton laid out as that library's files are (every bone along its joint's own X, the right side's along
    -X, made-up lengths), all rotations zero: the T handed to the retargeter is a body, upright and even-sided."""
    offset = {"Hips": (0, 90, 0), "Spine": (15, 0, 0), "Chest": (9, 0, 0), "Neck": (16, 0, 0), "Head": (7, 0, 0),
              "Shoulder_L": (13, 0, 5), "UpperArm_L": (5, 0, 0), "LowerArm_L": (24, 0, 0), "Hand_L": (22, 0, 0),
              "Shoulder_R": (13, 0, -5), "UpperArm_R": (-5, 0, 0), "LowerArm_R": (-24, 0, 0), "Hand_R": (-22, 0, 0),
              "UpperLeg_L": (-2, -6.5, 0), "LowerLeg_L": (39, 0, 0), "Foot_L": (41, 0, 0), "Toes_L": (12, 0, 0),
              "UpperLeg_R": (-2, 6.5, 0), "LowerLeg_R": (-39, 0, 0), "Foot_R": (-41, 0, 0), "Toes_R": (-12, 0, 0)}
    kids = {"Hips": ("Spine", "UpperLeg_L", "UpperLeg_R"), "Spine": ("Chest",), "Chest": ("Neck", "Shoulder_L", "Shoulder_R"),
            "Neck": ("Head",), "Shoulder_L": ("UpperArm_L",), "UpperArm_L": ("LowerArm_L",), "LowerArm_L": ("Hand_L",),
            "Shoulder_R": ("UpperArm_R",), "UpperArm_R": ("LowerArm_R",), "LowerArm_R": ("Hand_R",),
            "UpperLeg_L": ("LowerLeg_L",), "LowerLeg_L": ("Foot_L",), "Foot_L": ("Toes_L",),
            "UpperLeg_R": ("LowerLeg_R",), "LowerLeg_R": ("Foot_R",), "Foot_R": ("Toes_R",)}
    channels = "CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation"
    lines, frame = ["HIERARCHY", "ROOT joint_Root", "{", "OFFSET 0 0 0", channels], [0, 0, 0, 0, 0, 0]

    def emit(name):
        lines.extend([f"JOINT {name}", "{", "OFFSET {} {} {}".format(*offset[name]), channels])
        frame.extend([*offset[name], 0, 0, 0])
        for k in kids.get(name, ()):
            emit(k)
        if name not in kids:
            lines.extend(["End Site", "{", "OFFSET 0 0 0", "}"])
        lines.append("}")

    emit("Hips")
    lines.extend(["}", "MOTION", "Frames: 1", "Frame Time: 0.0333333", " ".join(str(v) for v in frame)])
    (tmp_path / "zero.bvh").write_text("\n".join(lines) + "\n", encoding="ascii")
    rotmat, transl, rest, parents, floor = bvh.source(bvh.read(tmp_path / "zero.bvh"), bvh.BANDAI_NAMCO)
    left, up, front = rest[:, 0], rest[:, 1], rest[:, 2]
    assert up[15] > up[12] > up[6] > up[3] > up[0] > up[4] > up[7] > up[10] and np.allclose(left[[0, 3, 6, 12, 15]], 0)  # a spine
    assert left[20] > left[18] > left[16] > left[13] > 0 > left[14] > left[17] > left[19] > left[21]  # arms out to the sides
    assert np.allclose(up[[16, 18, 20, 17, 19, 21]], up[13], atol=1e-6)
    assert np.allclose(rest[[1, 4, 7, 10, 13, 16, 18, 20]] * [-1, 1, 1], rest[[2, 5, 8, 11, 14, 17, 19, 21]], atol=1e-6)  # even-sided
    assert left[1] > 0 and np.allclose(left[[4, 7]], left[1]) and np.allclose(front[[1, 4, 7]], 0, atol=1e-6)  # legs straight down
    assert front[10] > 0.08 and abs(up[10] - 0.043) < 1e-9 and floor == 0.0  # feet forward, standing on the floor


def test_the_accad_profile_reads_a_body_written_standing_in_a_t(tmp_path):
    """That library writes its skeleton already standing in a T, with three joints up the spine (made-up lengths
    here): all rotations zero is that T in metres on the floor, and a turn or a bend comes through as written."""
    offset = {"Hips": (0, 99.1, 0), "ToSpine": (0, 1, -7), "Spine": (0, 10, 1), "Spine1": (0, 12, 2), "Neck": (0, 27, 2),
              "Head": (0, 9, 2), "LeftShoulder": (8, 20, 3), "LeftArm": (12, 1, 1), "LeftForeArm": (19, 0, -2),
              "LeftHand": (23, 0, 0), "RightShoulder": (-8, 20, 3), "RightArm": (-12, 1, 1), "RightForeArm": (-19, 0, -2),
              "RightHand": (-23, 0, 0), "LeftUpLeg": (9, -7, 0), "LeftLeg": (0, -44, 0), "LeftFoot": (0, -36, 0),
              "LeftToeBase": (0, -5, 13), "RightUpLeg": (-9, -7, 0), "RightLeg": (0, -44, 0), "RightFoot": (0, -36, 0),
              "RightToeBase": (0, -5, 13)}
    kids = {"Hips": ("ToSpine", "LeftUpLeg", "RightUpLeg"), "ToSpine": ("Spine",), "Spine": ("Spine1",),
            "Spine1": ("Neck", "LeftShoulder", "RightShoulder"), "Neck": ("Head",), "LeftShoulder": ("LeftArm",),
            "LeftArm": ("LeftForeArm",), "LeftForeArm": ("LeftHand",), "RightShoulder": ("RightArm",),
            "RightArm": ("RightForeArm",), "RightForeArm": ("RightHand",), "LeftUpLeg": ("LeftLeg",), "LeftLeg": ("LeftFoot",),
            "LeftFoot": ("LeftToeBase",), "RightUpLeg": ("RightLeg",), "RightLeg": ("RightFoot",), "RightFoot": ("RightToeBase",)}
    lines, order = ["HIERARCHY"], []

    def emit(name):
        root = name == "Hips"
        lines.extend([f"{'ROOT' if root else 'JOINT'} {name}", "{", "OFFSET {} {} {}".format(*offset[name]),
                      f"CHANNELS {'6 Xposition Yposition Zposition' if root else '3'} Zrotation Xrotation Yrotation"])
        order.append(name)
        for k in kids.get(name, ()):
            emit(k)
        if name not in kids:
            lines.extend(["End Site", "{", "OFFSET 0 1 6", "}"])
        lines.append("}")

    emit("Hips")
    still = {n: (0, 0, 0) for n in order}
    moved = still | {"Hips": (0, 0, 30), "LeftLeg": (0, 40, 0)}  # degrees about Z, X, Y: a turn to her left, a bent knee
    rows = [" ".join(str(v) for v in [*at, *(c for n in order for c in pose[n])]) for at, pose in (((0, 99.1, 0), still), ((20, 99.1, 0), moved))]
    (tmp_path / "t.bvh").write_text("\n".join([*lines, "MOTION", "Frames: 2", "Frame Time: 0.0333333", *rows]) + "\n", encoding="ascii")
    rotmat, transl, rest, parents, floor = bvh.source(bvh.read(tmp_path / "t.bvh"), bvh.ACCAD)
    left, up, front = rest[:, 0], rest[:, 1], rest[:, 2]
    assert floor == 0.0 and abs(up[10] - 0.071) < 1e-9 and abs(up[0] - (0.071 + 0.05 + 0.36 + 0.44 + 0.07)) < 1e-9  # on the floor
    assert up[15] > up[12] > up[9] > up[6] > up[3] > up[0] > up[4] > up[7] > up[10]  # three spine joints, each its own
    assert left[20] > left[18] > left[16] > left[13] > 0 > left[14] > left[17] > left[19] > left[21] and front[10] > 0.1
    assert np.allclose(rest[[1, 4, 7, 10, 13, 16, 18, 20]] * [-1, 1, 1], rest[[2, 5, 8, 11, 14, 17, 19, 21]], atol=1e-9)
    assert np.allclose(rotmat[0], np.eye(3)) and np.allclose(transl[0], 0, atol=1e-9)
    assert np.allclose(rotmat[1, 0], ry(30)) and np.allclose(rotmat[1, 4], rx(40)) and np.allclose(transl[1], [0.2, 0, 0])
    assert np.allclose(rotmat[1, [1, 2, 3, 5, 6, 7, 9, 12, 16, 20]], np.eye(3))


def written(path, offset, kids, channels, frames):
    """A BVH of the skeleton `offset` / `kids` under "Hips", each joint turning by `channels`; frames: the hips'
    place and {joint: its three channel values}, zero for the joints not named."""
    lines, order = ["HIERARCHY"], []

    def emit(name):
        root = name == "Hips"
        lines.extend([f"{'ROOT' if root else 'JOINT'} {name}", "{", "OFFSET {} {} {}".format(*offset[name]),
                      f"CHANNELS {'6 Xposition Yposition Zposition' if root else '3'} {channels}"])
        order.append(name)
        for k in kids.get(name, ()):
            emit(k)
        if name not in kids:
            lines.extend(["End Site", "{", "OFFSET 0 1 0", "}"])
        lines.append("}")

    emit("Hips")
    rows = [" ".join(str(v) for v in [*at, *(c for n in order for c in pose.get(n, (0, 0, 0)))]) for at, pose in frames]
    path.write_text("\n".join([*lines, "MOTION", f"Frames: {len(rows)}", "Frame Time: 0.0333333", *rows]) + "\n", encoding="ascii")


def test_the_interact_profile_reads_a_body_with_more_joints_than_the_retargeter_does(tmp_path):
    """That set writes its skeleton standing in a T that faces +X, its right along +Z, with four joints up the spine
    and two in the neck (made-up lengths here). The retargeter reads three and one: the bones of the joints left out
    add up, and what they turn is carried by the next joint read."""
    offset = {"Hips": (0, 96, 0), "Spine": (0, 12, 0), "Spine1": (-2, 11, 0), "Spine2": (-1, 12, 0), "Spine3": (0, 12, 0),
              "Neck": (1.5, 15, 0), "Neck1": (0.5, 5, 0), "Head": (1, 5, 0), "RightShoulder": (0, 10, 0), "RightArm": (0, 0, 19),
              "RightForeArm": (0, 0, 31), "RightHand": (0, 0, 23), "LeftShoulder": (0, 10, 0), "LeftArm": (0, 0, -19),
              "LeftForeArm": (0, 0, -31), "LeftHand": (0, 0, -23), "RightUpLeg": (0, 0, 11), "RightLeg": (0, -50, 0),
              "RightFoot": (0, -42, 0), "RightToeBase": (13, -3.4, 0), "LeftUpLeg": (0, 0, -11), "LeftLeg": (0, -50, 0),
              "LeftFoot": (0, -42, 0), "LeftToeBase": (13, -3.4, 0)}
    kids = {"Hips": ("Spine", "RightUpLeg", "LeftUpLeg"), "Spine": ("Spine1",), "Spine1": ("Spine2",), "Spine2": ("Spine3",),
            "Spine3": ("Neck", "RightShoulder", "LeftShoulder"), "Neck": ("Neck1",), "Neck1": ("Head",),
            "RightShoulder": ("RightArm",), "RightArm": ("RightForeArm",), "RightForeArm": ("RightHand",),
            "LeftShoulder": ("LeftArm",), "LeftArm": ("LeftForeArm",), "LeftForeArm": ("LeftHand",),
            "RightUpLeg": ("RightLeg",), "RightLeg": ("RightFoot",), "RightFoot": ("RightToeBase",),
            "LeftUpLeg": ("LeftLeg",), "LeftLeg": ("LeftFoot",), "LeftFoot": ("LeftToeBase",)}
    # degrees about Z, Y, X: a turn to her left, a knee bent back, and a lean forward in a spine joint that is left out
    moved = {"Hips": (0, 30, 0), "LeftLeg": (-40, 0, 0), "Spine1": (-20, 0, 0)}
    written(tmp_path / "t.bvh", offset, kids, "Zrotation Yrotation Xrotation", [((0, 96, 0), {}), ((0, 96, -20), moved)])
    rotmat, transl, rest, parents, floor = bvh.source(bvh.read(tmp_path / "t.bvh"), bvh.INTERACT)
    left, up, front = rest[:, 0], rest[:, 1], rest[:, 2]
    assert floor == 0.0 and abs(up[10] - 0.006) < 1e-9 and abs(up[0] - (0.006 + 0.034 + 0.42 + 0.50)) < 1e-9  # on the floor
    assert up[15] > up[12] > up[9] > up[6] > up[3] > up[0] > up[4] > up[7] > up[10] and front[10] > 0.1  # facing +Z here
    assert np.allclose(rest[6] - rest[3], [0, 0.23, -0.03]) and np.allclose(rest[15] - rest[12], [0, 0.10, 0.015])  # bones added up
    assert left[20] > left[18] > left[16] > left[13] == 0 == left[14] > left[17] > left[19] > left[21]
    assert np.allclose(rest[[1, 4, 7, 10, 13, 16, 18, 20]] * [-1, 1, 1], rest[[2, 5, 8, 11, 14, 17, 19, 21]], atol=1e-9)
    assert np.allclose(rotmat[0, 0], ry(90)) and np.allclose(rotmat[0, 1:], np.eye(3)) and np.allclose(transl[0], 0, atol=1e-9)
    assert np.allclose(rotmat[1, 0], ry(120)) and np.allclose(rotmat[1, 4], rx(40)) and np.allclose(transl[1], [0, 0, -0.2])
    assert np.allclose(rotmat[1, 6], rx(20)) and np.allclose(rotmat[1, [1, 2, 3, 5, 7, 9, 12, 15, 16, 20]], np.eye(3))


def test_the_100style_profile_reads_its_t_and_leaves_one_spine_joint_out(tmp_path):
    """That set writes its skeleton standing in a T that faces +Z with four joints up the spine (made-up lengths)."""
    offset = {"Hips": (0, 99, 0), "Chest": (0, 13, 0), "Chest2": (0, 10, 0), "Chest3": (0, 9, 0), "Chest4": (0, 9, 0),
              "Neck": (0, 13, 0), "Head": (0, 9, 0), "RightCollar": (-3, 7.5, 0), "RightShoulder": (-16, 0, 0),
              "RightElbow": (-31, 0, 0), "RightWrist": (-25, 0, 0), "LeftCollar": (3, 7.5, 0), "LeftShoulder": (16, 0, 0),
              "LeftElbow": (31, 0, 0), "LeftWrist": (25, 0, 0), "RightHip": (-11, 0, 0), "RightKnee": (0, -44, 0),
              "RightAnkle": (0, -43, 0), "RightToe": (0, -10, 19), "LeftHip": (11, 0, 0), "LeftKnee": (0, -44, 0),
              "LeftAnkle": (0, -43, 0), "LeftToe": (0, -10, 19)}
    kids = {"Hips": ("Chest", "RightHip", "LeftHip"), "Chest": ("Chest2",), "Chest2": ("Chest3",), "Chest3": ("Chest4",),
            "Chest4": ("Neck", "RightCollar", "LeftCollar"), "Neck": ("Head",), "RightCollar": ("RightShoulder",),
            "RightShoulder": ("RightElbow",), "RightElbow": ("RightWrist",), "LeftCollar": ("LeftShoulder",),
            "LeftShoulder": ("LeftElbow",), "LeftElbow": ("LeftWrist",), "RightHip": ("RightKnee",), "RightKnee": ("RightAnkle",),
            "RightAnkle": ("RightToe",), "LeftHip": ("LeftKnee",), "LeftKnee": ("LeftAnkle",), "LeftAnkle": ("LeftToe",)}
    # degrees about Y, X, Z: a turn to her left, a knee bent back, and a lean forward in the spine joint that is left out
    moved = {"Hips": (30, 0, 0), "LeftKnee": (0, 40, 0), "Chest2": (0, 20, 0)}
    written(tmp_path / "t.bvh", offset, kids, "Yrotation Xrotation Zrotation", [((0, 99, 0), {}), ((20, 99, 0), moved)])
    rotmat, transl, rest, parents, floor = bvh.source(bvh.read(tmp_path / "t.bvh"), bvh.STYLE100)
    left, up, front = rest[:, 0], rest[:, 1], rest[:, 2]
    assert floor == 0.0 and abs(up[10] - 0.02) < 1e-9 and abs(up[0] - (0.02 + 0.10 + 0.43 + 0.44)) < 1e-9  # on the floor
    assert up[15] > up[12] > up[9] > up[6] > up[3] > up[0] > up[4] > up[7] > up[10] and front[10] > 0.1
    assert np.allclose(rest[6] - rest[3], [0, 0.19, 0])  # Chest2's bone and Chest3's
    assert left[20] > left[18] > left[16] > left[13] > 0 > left[14] > left[17] > left[19] > left[21]
    assert np.allclose(rest[[1, 4, 7, 10, 13, 16, 18, 20]] * [-1, 1, 1], rest[[2, 5, 8, 11, 14, 17, 19, 21]], atol=1e-9)
    assert np.allclose(rotmat[0], np.eye(3)) and np.allclose(transl[0], 0, atol=1e-9)
    assert np.allclose(rotmat[1, 0], ry(30)) and np.allclose(rotmat[1, 4], rx(40)) and np.allclose(transl[1], [0.2, 0, 0])
    assert np.allclose(rotmat[1, 6], rx(20)) and np.allclose(rotmat[1, [1, 2, 3, 5, 7, 9, 12, 15, 16, 20]], np.eye(3))


def test_the_lafan1_profile_stands_a_body_built_its_way_in_a_t(tmp_path):
    """That set's skeleton (its lengths, rounded): every bone along its joint's own X on both sides, no T in any take.
    The T handed to the retargeter is a body, upright and even-sided; a body written standing in it is not turned,
    and a knee bent about its own Z bends back."""
    offset = {"Hips": (0, 93, 0), "LeftUpLeg": (0.1, 1.9, 10.5), "LeftLeg": (43.5, 0, 0), "LeftFoot": (42.4, 0, 0),
              "LeftToe": (17.3, 0, 0), "RightUpLeg": (0.1, 1.9, -10.5), "RightLeg": (43.5, 0, 0), "RightFoot": (42.4, 0, 0),
              "RightToe": (17.3, 0, 0), "Spine": (6.9, -2.6, 0), "Spine1": (12.6, 0, 0), "Spine2": (12.3, 0, 0),
              "Neck": (25.8, 0, 0), "Head": (11.8, 0, 0), "LeftShoulder": (19.7, -1.5, 6), "LeftArm": (11.3, 0, 0),
              "LeftForeArm": (33, 0, 0), "LeftHand": (25.2, 0, 0), "RightShoulder": (19.7, -1.5, -6), "RightArm": (11.3, 0, 0),
              "RightForeArm": (33, 0, 0), "RightHand": (25.2, 0, 0)}
    kids = {"Hips": ("LeftUpLeg", "RightUpLeg", "Spine"), "LeftUpLeg": ("LeftLeg",), "LeftLeg": ("LeftFoot",),
            "LeftFoot": ("LeftToe",), "RightUpLeg": ("RightLeg",), "RightLeg": ("RightFoot",), "RightFoot": ("RightToe",),
            "Spine": ("Spine1",), "Spine1": ("Spine2",), "Spine2": ("Neck", "LeftShoulder", "RightShoulder"), "Neck": ("Head",),
            "LeftShoulder": ("LeftArm",), "LeftArm": ("LeftForeArm",), "LeftForeArm": ("LeftHand",),
            "RightShoulder": ("RightArm",), "RightArm": ("RightForeArm",), "RightForeArm": ("RightHand",)}
    # degrees about Z, Y, X: the hips upright and facing +Z, the thighs straight down, the left knee bent 40
    standing = {"Hips": (90, 0, 90), "LeftUpLeg": (0, 180, 0), "RightUpLeg": (0, 180, 0), "LeftLeg": (-40, 0, 0)}
    written(tmp_path / "t.bvh", offset, kids, "Zrotation Yrotation Xrotation", [((0, 93, 0), {}), ((0, 93, 0), standing)])
    rotmat, transl, rest, parents, floor = bvh.source(bvh.read(tmp_path / "t.bvh"), bvh.LAFAN1)
    left, up, front = rest[:, 0], rest[:, 1], rest[:, 2]
    assert floor == 0.0 and abs(up[10] - 0.017) < 1e-9 and front[10] > 0.15  # feet forward, standing on the floor
    assert up[15] > up[12] > up[9] > up[6] > up[3] > up[0] > up[4] > up[7] > up[10] and np.allclose(left[[0, 3, 6, 9, 12, 15]], 0)
    assert left[20] > left[18] > left[16] > left[13] > 0 > left[14] > left[17] > left[19] > left[21]  # arms out to the sides
    assert np.allclose(up[[16, 18, 20, 17, 19, 21]], up[13], atol=1e-6)
    assert np.allclose(rest[[1, 4, 7, 10, 13, 16, 18, 20]] * [-1, 1, 1], rest[[2, 5, 8, 11, 14, 17, 19, 21]], atol=1e-6)
    assert np.allclose(rest[[4, 7]][:, [0, 2]], rest[1, [0, 2]]) and np.allclose(rest[[5, 8]][:, [0, 2]], rest[2, [0, 2]])  # legs down
    assert np.allclose(rotmat[1, [0, 1, 2]], np.eye(3), atol=1e-9) and np.allclose(rotmat[1, 4], rx(40))


def test_the_soma_profile_stands_a_body_built_its_way_in_a_t(tmp_path):
    """The SOMA body (its lengths, rounded): bones along their joint's own X, against it on the right; two neck joints.
    The T is an upright, even-sided body, and an elbow bent about its own Z brings the hand forward."""
    arm, leg = {"Arm": 15.7, "ForeArm": 29.0, "Hand": 27.0}, {"Shin": 43.3, "Foot": 42.4, "ToeBase": 14.2}
    offset = {"Hips": (0, 100, 0), "Spine1": (5.1, 0, 0), "Spine2": (7.2, 0, 0), "Chest": (7.3, 0, 0), "Neck1": (26.4, 0, 0),
              "Neck2": (7, 0, 0), "Head": (7.5, 0, 0)}
    kids = {"Hips": ("Spine1", "LeftLeg", "RightLeg"), "Spine1": ("Spine2",), "Spine2": ("Chest",),
            "Chest": ("Neck1", "LeftShoulder", "RightShoulder"), "Neck1": ("Neck2",), "Neck2": ("Head",)}
    for side, s in (("Left", 1), ("Right", -1)):
        offset |= {f"{side}Shoulder": (23.4, 5, 1.6 * s), f"{side}Leg": (-8.3, 2.2, 10 * s)}
        offset |= {f"{side}{n}": (s * v, 0, 0) for n, v in {**arm, **leg}.items()}
        for chain in (("Shoulder", *arm), ("Leg", *leg)):
            kids |= {f"{side}{a}": (f"{side}{b}",) for a, b in zip(chain, chain[1:])}
    # degrees about Z, Y, X: the hips upright and facing +Z; the left arm out to its side, its elbow bent 40
    frames = [((0, 100, 0), {}), ((0, 100, 0), {"Hips": (90, 0, 90), "LeftForeArm": (40, 0, 0)})]
    written(tmp_path / "t.bvh", offset, kids, "Zrotation Yrotation Xrotation", frames)
    rotmat, transl, rest, parents, floor = bvh.source(bvh.read(tmp_path / "t.bvh"), bvh.SOMA)
    left, up, front = rest[:, 0], rest[:, 1], rest[:, 2]
    assert abs(up[10] - 0.022) < 1e-9 and front[10] - front[7] > 0.12
    assert up[15] > up[12] > up[9] > up[6] > up[3] > up[0] > up[4] > up[7] > up[10] and np.allclose(left[[0, 3, 6, 9, 12, 15]], 0)
    assert left[20] > left[18] > left[16] > left[13] > 0 and np.allclose(up[[16, 18, 20]], up[13], atol=1e-6)
    assert np.allclose(rest[[1, 4, 7, 10, 13, 16, 18, 20]] * [-1, 1, 1], rest[[2, 5, 8, 11, 14, 17, 19, 21]], atol=1e-6)
    assert np.allclose(rotmat[1, 0], np.eye(3), atol=1e-9)
    assert np.allclose(rotmat[1, 18] @ [1, 0, 0], [np.cos(np.radians(40)), 0, np.sin(np.radians(40))], atol=1e-9)
