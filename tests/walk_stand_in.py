# SPDX-License-Identifier: Apache-2.0
"""A body and a network for starforge.live.walker without the weights: the network glides from the last frame it is
shown to the goal, in the pose of the one turning into the pose of the other."""
import numpy as np

from starforge.live.walker import J, NAMES


def body():
    rest = np.zeros((len(NAMES), 3))
    for name, at in {"Hips": (0, .95, 0), "Spine1": (0, 1.05, 0), "Spine2": (0, 1.13, 0), "Chest": (0, 1.21, 0),
                     "Neck1": (0, 1.45, 0), "Neck2": (0, 1.5, .01), "Head": (0, 1.55, .02), "Jaw": (0, 1.57, .04)}.items():
        rest[J[name]] = at
    for side, k in (("Left", 1), ("Right", -1)):
        for name, at in {"Eye": (.03, 1.62, .1), "Shoulder": (.05, 1.4, 0), "Arm": (.18, 1.4, 0), "ForeArm": (.45, 1.4, 0),
                         "Hand": (.7, 1.4, 0), "HandThumbEnd": (.8, 1.4, .05), "HandMiddleEnd": (.88, 1.4, 0), "Leg": (.1, .9, 0),
                         "Shin": (.1, .48, .01), "Foot": (.1, .07, 0), "ToeBase": (.1, .022, .13)}.items():
            rest[J[side + name]] = at[0] * k, *at[1:]
    return rest - rest[0], np.tile(np.eye(3), (len(NAMES), 1, 1))


def net(hips, has, speeds, moving, poses, known, lengths):
    n = np.argmax(lengths, 1) + 6
    out = np.zeros((len(hips), 64, 366))
    for x, h, b, k, tokens in zip(out, hips, poses, known, n):
        w = np.clip((np.arange(64) - 3) / (tokens * 4 - 7), 0.0, 1.0)[:, None]
        x[:, :5] = (1 - w) * h[3] + w * h[4]
        x[:, 5:272] = (1 - w) * b[3] + w * b[4 if k[4] else 3]
    return out, n


def load(folder):
    return net, *body()
