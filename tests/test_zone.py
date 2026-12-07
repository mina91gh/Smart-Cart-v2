from zone import overlap_ratio

ZONE = (100, 100, 400, 400)


def test_no_overlap_returns_zero():
    # box entirely to the right of the zone
    assert overlap_ratio((500, 100, 600, 200), ZONE) == 0.0


def test_fully_inside_returns_one():
    assert overlap_ratio((150, 150, 300, 300), ZONE) == 1.0


def test_partial_overlap_is_fraction_of_box_area():
    # box half inside the zone: intersection 50x50, box area 100x100
    assert overlap_ratio((350, 350, 450, 450), ZONE) == 0.25


def test_touching_edges_returns_zero():
    # sharing an edge with no positive area of intersection
    assert overlap_ratio((400, 100, 500, 200), ZONE) == 0.0


def test_invalid_box_returns_zero():
    # x2 < x1 (degenerate box) must not crash
    assert overlap_ratio((300, 100, 200, 200), ZONE) == 0.0
