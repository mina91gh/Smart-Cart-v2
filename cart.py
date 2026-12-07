"""Shopping cart state machine.

Tracks the inside/outside state of every tracked object and only changes
the cart after an object has stayed in a state for a minimum number of
frames (debounce). This prevents flicker, false positives and double
counting.
"""

from collections import defaultdict


class Cart:
    """Keeps item counts and computes the total price."""

    def __init__(self, prices, min_inside_frames=5, min_outside_frames=12):
        self.prices = prices
        self.min_inside_frames = min_inside_frames
        self.min_outside_frames = min_outside_frames

        # item label -> quantity
        self.items = defaultdict(int)

        self._inside_counter = defaultdict(int)
        self._outside_counter = defaultdict(int)
        self._counted_ids = set()

    def update(self, track_id, label, now_inside):
        """Feed one frame observation for a tracked object.

        Args:
            track_id: tracker ID of the detected object.
            label: detected class name.
            now_inside: True when the object overlaps the basket zone.

        Returns:
            ("added", label), ("removed", label) or None when the cart
            did not change in this frame.
        """
        if now_inside:
            self._inside_counter[track_id] += 1
            self._outside_counter[track_id] = 0

            if (
                self._inside_counter[track_id] >= self.min_inside_frames
                and track_id not in self._counted_ids
            ):
                self.items[label] += 1
                self._counted_ids.add(track_id)
                return "added", label

        else:
            self._outside_counter[track_id] += 1
            self._inside_counter[track_id] = 0

            if (
                self._outside_counter[track_id] >= self.min_outside_frames
                and track_id in self._counted_ids
            ):
                if self.items[label] > 0:
                    self.items[label] -= 1
                self._counted_ids.remove(track_id)
                return "removed", label

        return None

    def total(self):
        """Return the total price of all items currently in the cart."""
        return sum(
            self.prices.get(label, 0) * count
            for label, count in self.items.items()
        )
