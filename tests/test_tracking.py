from tracking import distance, find_similar_track


def test_distance():
    assert distance((0, 0), (3, 4)) == 5.0


def test_find_similar_track_returns_nearest_same_label():
    positions = {
        10: {"center": (100, 100), "label": "Remote"},
        11: {"center": (100, 108), "label": "Glasses"},
        12: {"center": (200, 200), "label": "Remote"},
    }

    assert find_similar_track((104, 100), "Remote", positions, max_distance=80) == 10


def test_find_similar_track_ignores_other_labels():
    positions = {
        10: {"center": (100, 100), "label": "Glasses"},
    }

    assert find_similar_track((100, 100), "Remote", positions, max_distance=80) is None


def test_find_similar_track_respects_max_distance():
    positions = {
        10: {"center": (100, 100), "label": "Remote"},
    }

    assert find_similar_track((500, 500), "Remote", positions, max_distance=80) is None


def test_find_similar_track_empty_memory():
    assert find_similar_track((100, 100), "Remote", {}, max_distance=80) is None
