"""Joint temporal decoding interface."""


def decode_frames(frames):
    raise NotImplementedError("D4c decoder")


def joint_notes(samples, tuning, fret_count, capo):
    raise NotImplementedError("D4c PCM")
