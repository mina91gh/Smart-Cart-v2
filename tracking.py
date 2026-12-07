"""Helpers for reducing tracker ID switches."""

from math import sqrt


def distance(p1, p2):
    """Euclidean distance between two (x, y) points."""
    return sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)


def find_similar_track(center, label, last_positions, max_distance=80):
    """Find the nearest recent track of the same label near `center`.

    Lightweight re-identification on top of the tracker: when ByteTrack
    assigns a new ID to a detection whose class is unchanged, the nearest
    recent track with the same label and a centre within `max_distance`
    pixels is preferred. This reduces ID switching and double counting.

    Args:
        center: (cx, cy) centre of the current detection.
        label: class name of the current detection.
        last_positions: dict mapping track_id -> {"center": ..., "label": ...}.
        max_distance: maximum centre distance in pixels for a match.

    Returns:
        The matching track_id, or None when no recent track qualifies.
    """
    best_id = None
    best_d = float("inf")

    for old_id, data in last_positions.items():
        if data["label"] != label:
            continue

        d = distance(center, data["center"])
        if d < max_distance and d < best_d:
            best_d = d
            best_id = old_id

    return best_id
