"""Clips played one after another on the synthetic rig."""
import numpy as np
import pytest

from starforge.live.playback import Playback, _heading
from starforge.live.retarget import Clip


def straight(rig, seconds=1.0, turn=0.5):
    """She glides 1 m/s forward while turning left by `turn` radians."""
    bones = tuple(n for n in rig.names if not any(f in n for f in ("Thumb", "Index", "Middle", "Ring", "Little")))
    n = round(seconds * 30) + 1
    t = np.arange(n) / 30
    quats = np.zeros((n, len(bones), 4))
    quats[..., 3] = 1.0
    quats[:, 0] = np.stack([0 * t, 0 * t, np.sin(turn * t / seconds / 2), np.cos(turn * t / seconds / 2)], -1)
    return Clip(bones, 30.0, np.stack([0 * t, t, 0 * t + 0.9], -1), quats, np.zeros((n, 2), dtype=bool))


def test_the_frames_of_a_clip_come_out_as_they_are(her_rig):
    clip = straight(her_rig)
    play = Playback([clip], her_rig)
    frames = [play.step(1 / 30) for _ in range(40)]
    n = len(clip.root)
    assert np.allclose([f.root_position for f in frames[:n]], clip.root, atol=1e-6)
    assert np.allclose([f.rotations[:len(clip.bones)] for f in frames[:n]], clip.quats, atol=1e-6)
    assert np.allclose(frames[-1].root_position, clip.root[-1], atol=1e-6)  # then she holds the last pose
    assert len(play.bones) == frames[0].rotations.shape[0]


def test_the_next_clip_starts_where_the_last_one_left_her(her_rig):
    clip = straight(her_rig)
    play = Playback([clip, clip], her_rig)
    frames = [play.step(1 / 60) for _ in range(121)]
    root = np.stack([f.root_position for f in frames])
    assert np.linalg.norm(np.diff(root, axis=0), axis=1).max() < 1.6 / 60  # no jump at the join
    assert np.allclose(root[-1], [-np.sin(0.5), 1.0 + np.cos(0.5), 0.9], atol=1e-3)
    assert _heading(frames[-1].rotations[0]) == pytest.approx(1.0, abs=1e-3)


def test_clips_of_other_bones_are_refused(her_rig):
    clip = straight(her_rig)
    other = Clip(clip.bones[:-1], 30.0, clip.root, clip.quats[:, :-1], clip.planted)
    with pytest.raises(ValueError, match="same bones"):
        Playback([clip, other], her_rig)
