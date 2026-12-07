"""Basket-zone geometry helpers."""


def overlap_ratio(box, zone):
    """Return the fraction of `box` that lies inside `zone` (0.0 to 1.0).

    Args:
        box: (x1, y1, x2, y2) bounding box.
        zone: (x1, y1, x2, y2) basket zone rectangle.

    Returns:
        0.0 when there is no intersection, otherwise
        intersection_area / box_area.
    """
    x1, y1, x2, y2 = box
    zx1, zy1, zx2, zy2 = zone

    inter_x1 = max(x1, zx1)
    inter_y1 = max(y1, zy1)
    inter_x2 = min(x2, zx2)
    inter_y2 = min(y2, zy2)

    if inter_x2 <= inter_x1 or inter_y2 <= inter_y1:
        return 0.0

    intersection = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
    box_area = (x2 - x1) * (y2 - y1)

    if box_area <= 0:
        return 0.0

    return intersection / box_area
