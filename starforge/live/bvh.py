# SPDX-License-Identifier: Apache-2.0

"""Recorded motion (motion capture) from BVH files, as a source for the retargeter.

read() gives a file's skeleton and frames as they are written. Capture skeletons differ in which joints they have
and in how each joint is turned at rest, so a Profile says, for one family of files, which joint stands for each of
the 22 the retargeter reads and how its joints are turned when the body stands in a T; source() then hands
retarget() the motion measured from that T:

    motion = read(path)
    clip = retarget(*source(motion, profile), rig, motion.fps)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

# the retargeter's 22 joints: pelvis, hips l r, spine, knees, spine, ankles, spine, balls of the feet, neck, collars,
# head, shoulders, elbows, wrists; each one's parent
PARENTS = np.array([-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19])
BALLS = (10, 11)


@dataclass
class Motion:
    """A BVH file as written, in its own units and axes."""

    names: tuple[str, ...]
    parents: np.ndarray  # (J,) -1 for the root
    offsets: np.ndarray  # (J, 3) each joint's place in its parent at rest
    fps: float
    rot: np.ndarray  # (T, J, 3, 3) each joint's rotation in its parent
    pos: np.ndarray  # (T, J, 3) each joint's place in its parent: its position channels where it has them, else its offset

    def world(self) -> tuple[np.ndarray, np.ndarray]:
        """Every joint's rotation (T, J, 3, 3) and position (T, J, 3) in the file's world."""
        rot, at = np.empty_like(self.rot), np.empty_like(self.pos)
        for j, p in enumerate(self.parents):  # a parent is always written before its children
            rot[:, j] = self.rot[:, j] if p < 0 else rot[:, p] @ self.rot[:, j]
            at[:, j] = self.pos[:, j] if p < 0 else at[:, p] + np.einsum("tij,tj->ti", rot[:, p], self.pos[:, j])
        return rot, at


@dataclass(frozen=True)
class Profile:
    """How one family of capture skeletons is built."""

    joints: tuple[str, ...]  # its joint for each of the retargeter's 22, in their order (a skeleton with two spine
    # joints over the pelvis names its chest twice; one with four leaves one out)
    turned: dict[str, np.ndarray]  # each of those joints' own axes in the world (3, 3) when the body stands in a T:
    # +Y up, facing +Z, its left along +X
    unit: float  # metres per unit of the file
    ball_height: float  # m: how high the joint at the ball of a standing foot is over the floor


def _axis(name: str, degrees: np.ndarray) -> np.ndarray:
    """(T, 3, 3) rotations about one axis, named as a BVH channel names it."""
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    out = np.tile(np.eye(3), (len(degrees), 1, 1))
    a, b = {"X": (1, 2), "Y": (2, 0), "Z": (0, 1)}[name[0]]
    out[:, a, a], out[:, b, b], out[:, a, b], out[:, b, a] = c, c, -s, s
    return out


def read(path: Path | str) -> Motion:
    """The skeleton and frames of a BVH file. End sites are not joints. A joint's rotation channels turn it in the
    order they are listed."""
    head, _, motion = Path(path).read_text(encoding="ascii").partition("MOTION")
    names, parents, offsets, channels, stack, end = [], [], [], [], [], False
    for line in head.splitlines():
        word = line.split()
        if not word:
            continue
        if word[0] in ("ROOT", "JOINT"):
            names.append(word[1])
            parents.append(stack[-1] if stack else -1)
            channels.append([])
        elif word[0] == "End":
            end = True
        elif word[0] == "{":
            stack.append(None if end else len(names) - 1)
        elif word[0] == "}":
            stack.pop()
            end = False
        elif word[0] == "OFFSET" and not end:
            offsets.append([float(v) for v in word[1:4]])
        elif word[0] == "CHANNELS":
            channels[-1] = word[2:]
    lines = motion.split("\n", 3)  # "", "Frames: N", "Frame Time: s", the numbers
    count, fps = int(lines[1].split()[1]), 1.0 / float(lines[2].split()[2])
    data = np.array(lines[3].split(), float).reshape(count, -1)
    offsets = np.array(offsets)
    rot = np.tile(np.eye(3), (count, len(names), 1, 1))
    pos = np.tile(offsets, (count, 1, 1))
    column = 0
    for j, listed in enumerate(channels):
        for name in listed:
            if name.endswith("position"):
                pos[:, j, "XYZ".index(name[0])] = data[:, column]
            else:
                rot[:, j] = rot[:, j] @ _axis(name, data[:, column])
            column += 1
    return Motion(tuple(names), np.array(parents), offsets, fps, rot, pos)


def source(motion: Motion, profile: Profile) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """What retarget() reads, from a recorded motion: each of the 22 joints' rotation in its parent (T, 22, 3, 3)
    measured from the body standing in a T, the pelvis's translation from its place there (T, 3), the joints of that
    T (22, 3), their parents, and the floor's height under it; metres, +Y up, the T facing +Z."""
    pick = [motion.names.index(n) for n in profile.joints]
    built = np.stack([profile.turned[n] for n in profile.joints])
    world, at = motion.world()
    turned = world[:, pick] @ np.swapaxes(built, -1, -2)  # every joint's rotation in the world, from the T
    rest = np.zeros((22, 3))
    rotmat = turned.copy()
    for s in range(1, 22):
        p = int(PARENTS[s])
        rotmat[:, s] = np.swapaxes(turned[:, p], -1, -2) @ turned[:, s]
        if pick[s] != pick[p]:  # the bone as the file has it, stood in the T; where joints the retargeter does not
            # read lie between the two, their bones add up (a joint the profile does not turn is turned as the one read)
            j, bone = pick[s], np.zeros(3)
            while j != pick[p]:
                up = int(motion.parents[j])
                if up < 0:
                    raise ValueError(f"{profile.joints[s]} does not hang from {profile.joints[p]} in this file")
                bone += profile.turned.get(motion.names[up], built[p]) @ motion.offsets[j]
                j = up
            rest[s] = rest[p] + bone * profile.unit
        else:
            rest[s] = rest[p]
    rest[:, 1] += profile.ball_height - rest[list(BALLS), 1].min()
    return rotmat, at[:, pick[0]] * profile.unit - rest[0], rest, PARENTS, 0.0


def _turn(code: str) -> np.ndarray:
    """Axes from a code like "+y-x+z": the world axis that a joint's own X, then Y, then Z points along."""
    out = np.zeros((3, 3))
    for own in range(3):
        out["xyz".index(code[2 * own + 1]), own] = 1.0 if code[2 * own] == "+" else -1.0
    return out


def _bandai_namco() -> Profile:
    spine, arm_l, arm_r, leg_l, leg_r = (_turn(c) for c in ("+y+z+x", "+x+y+z", "+x-y-z", "-y+x+z", "+y+x-z"))
    flat = _axis("X", np.array([-50.4]))[0]  # a standing foot: the bone from ankle to ball, this far forward of straight down
    turned = {"Hips": _turn("+y-x+z")} | {n: spine for n in ("Spine", "Chest", "Neck", "Head")}
    for side, arm, leg in (("L", arm_l, leg_l), ("R", arm_r, leg_r)):
        turned |= {f"{n}_{side}": arm for n in ("Shoulder", "UpperArm", "LowerArm", "Hand")}
        turned |= {f"{n}_{side}": leg for n in ("UpperLeg", "LowerLeg")} | {f"{n}_{side}": flat @ leg for n in ("Foot", "Toes")}
    return Profile(("Hips", "UpperLeg_L", "UpperLeg_R", "Spine", "LowerLeg_L", "LowerLeg_R", "Chest", "Foot_L", "Foot_R", "Chest",
                    "Toes_L", "Toes_R", "Neck", "Shoulder_L", "Shoulder_R", "Head", "UpperArm_L", "UpperArm_R", "LowerArm_L",
                    "LowerArm_R", "Hand_L", "Hand_R"), turned, unit=0.01, ball_height=0.043)


# Bandai Namco Research Motion Dataset (github.com/BandaiNamcoResearchInc/Bandai-Namco-Research-Motiondataset):
# 21 joints under a joint_Root, centimetres, 30 fps, every bone along its joint's own X, no T pose in any take.
# Measured on its 24 normal walks: each joint's mean orientation relative to the body's heading (the hanging arms
# first raised to the side) is within 2 to 24 degrees of these right-angle turns for the spine, legs and upper arms;
# the knees bend about their own Y alone and the elbows nearly so, as these turns say they must; and a standing
# foot's ankle is 7.5 cm over its ball joint along an 11.75 cm bone, with the ball joint 4.3 cm over the floor.
BANDAI_NAMCO = _bandai_namco()


def _accad() -> Profile:
    joints = ("Hips", "LeftUpLeg", "RightUpLeg", "ToSpine", "LeftLeg", "RightLeg", "Spine", "LeftFoot", "RightFoot", "Spine1",
              "LeftToeBase", "RightToeBase", "Neck", "LeftShoulder", "RightShoulder", "Head", "LeftArm", "RightArm",
              "LeftForeArm", "RightForeArm", "LeftHand", "RightHand")
    return Profile(joints, {n: np.eye(3) for n in joints}, unit=0.01, ball_height=0.071)


# ACCAD's open motion capture, its "Female 1" takes (accad.osu.edu/research/motion-lab/mocap-system-and-data):
# centimetres, 30 fps, the skeleton written standing in a T that faces +Z with its left along +X, so no joint is
# turned. Measured on those 81 takes: standing and walking, the hips stay within 4 to 7 degrees of that T's upright,
# and the joint at the ball of a standing foot is 7.1 cm over the floor.
ACCAD = _accad()


def _interact() -> Profile:
    joints = ("Hips", "LeftUpLeg", "RightUpLeg", "Spine", "LeftLeg", "RightLeg", "Spine2", "LeftFoot", "RightFoot", "Spine3",
              "LeftToeBase", "RightToeBase", "Neck", "LeftShoulder", "RightShoulder", "Head", "LeftArm", "RightArm",
              "LeftForeArm", "RightForeArm", "LeftHand", "RightHand")
    return Profile(joints, {n: _turn("+z+y-x") for n in joints}, unit=0.01, ball_height=0.006)


# InterAct (huggingface.co/datasets/leohocs/interact, its bvhs folder): two people at a time in one room, centimetres,
# 30 fps, 60 joints with the fingers. The skeleton is written standing in a T that faces +X with its right along +Z, so
# every joint is turned the same way. Four joints up the spine and two in the neck: Spine1 and Neck1 are left out, and
# what they turn is carried by Spine2 and Head. Measured on a take of actor 006: the joint at the ball of a standing
# foot is 0.6 cm over the floor (the ankle joint 4.9 cm).
INTERACT = _interact()


def _style100() -> Profile:
    joints = ("Hips", "LeftHip", "RightHip", "Chest", "LeftKnee", "RightKnee", "Chest3", "LeftAnkle", "RightAnkle", "Chest4",
              "LeftToe", "RightToe", "Neck", "LeftCollar", "RightCollar", "Head", "LeftShoulder", "RightShoulder",
              "LeftElbow", "RightElbow", "LeftWrist", "RightWrist")
    return Profile(joints, {n: np.eye(3) for n in joints}, unit=0.01, ball_height=0.02)


# 100STYLE (zenodo.org/records/8127870): one performer, 100 styles of locomotion, centimetres, 60 fps, the skeleton
# written standing in a T that faces +Z with its left along +X, so no joint is turned. Four joints up the spine: Chest2
# is left out, and what it turns is carried by Chest3. A take is good between its two frames in the set's
# Frame_Cuts.csv. Measured on five of its idle takes: the toe joint of a standing foot is 2.0 cm over the floor.
STYLE100 = _style100()


def _lafan1() -> Profile:
    trunk, leg, arm_l, arm_r = (_turn(c) for c in ("+y+z+x", "-y+z-x", "+x-z+y", "-x-z-y"))
    flat = _axis("X", np.array([20.7]))[0] @ _turn("+z+y-x")  # a standing foot: ankle to ball, this far below level
    turned = {n: trunk for n in ("Hips", "Spine", "Spine1", "Spine2", "Neck", "Head")}
    for side, arm in (("Left", arm_l), ("Right", arm_r)):
        turned |= {f"{side}{n}": arm for n in ("Shoulder", "Arm", "ForeArm", "Hand")}
        turned |= {f"{side}UpLeg": leg, f"{side}Leg": leg, f"{side}Foot": flat, f"{side}Toe": _turn("+z+y-x")}
    return Profile(("Hips", "LeftUpLeg", "RightUpLeg", "Spine", "LeftLeg", "RightLeg", "Spine1", "LeftFoot", "RightFoot", "Spine2",
                    "LeftToe", "RightToe", "Neck", "LeftShoulder", "RightShoulder", "Head", "LeftArm", "RightArm", "LeftForeArm",
                    "RightForeArm", "LeftHand", "RightHand"), turned, unit=0.01, ball_height=0.017)


# Ubisoft La Forge's LAFAN1 (github.com/ubisoft/ubisoft-laforge-animation-dataset): five performers on one skeleton,
# centimetres, 30 fps, every bone along its joint's own X, no T pose in any take. Measured on walk1_subject5 against
# the body's heading: standing, the thighs are within 4 to 5 degrees of these right-angle turns and the shins 13 to 15
# (walking, the hips 2, the clavicles 23 to 25); the knees and the elbows bend about their own Z (-43 and -38 degrees
# on average), as these turns say they must, so the arms, which hang, take their clavicles' turn; a standing foot's
# ankle is 6.1 cm over its ball joint along a 17.3 cm bone (20.7 degrees), the ball joint 1.7 cm over the floor.
LAFAN1 = _lafan1()


def _soma() -> Profile:
    joints = ("Hips", "LeftLeg", "RightLeg", "Spine1", "LeftShin", "RightShin", "Spine2", "LeftFoot", "RightFoot", "Chest",
              "LeftToeBase", "RightToeBase", "Neck1", "LeftShoulder", "RightShoulder", "Head", "LeftArm", "RightArm",
              "LeftForeArm", "RightForeArm", "LeftHand", "RightHand")
    turned = {n: _turn("+y+z+x") for n in ("Hips", "Spine1", "Spine2", "Chest", "Neck1", "Neck2", "Head")}
    foot, toes = (_axis("X", np.array([d]))[0] for d in (21.1, 16.0))  # below level: ankle to ball, ball to toe tip
    for side, leg, flat, arm in (("Left", "-y-z+x", "+z-y+x", "+x+z-y"), ("Right", "+y+z+x", "-z+y+x", "+x-z+y")):
        turned |= {f"{side}{n}": _turn(arm) for n in ("Shoulder", "Arm", "ForeArm", "Hand")}
        turned |= {f"{side}{n}": _turn(leg) for n in ("Leg", "Shin")}
        turned |= {f"{side}Foot": foot @ _turn(flat), f"{side}ToeBase": toes @ _turn(flat)}
    return Profile(joints, turned, unit=0.01, ball_height=0.022)


# The SOMA body, which NVIDIA's motion generators speak (Kimodo, MotionBricks): centimetres, every bone along its
# joint's own X (against it on the right side), Neck2 between the neck and the head. Read off the bind pose of its
# mesh, which stands with its arms down: each joint's own axes there, set square; the elbow bends about its own Z; the
# ball joint of a standing foot is 2.2 cm over the floor.
SOMA = _soma()
