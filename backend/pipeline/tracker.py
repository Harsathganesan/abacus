"""Stable bead IDs and 4-of-5 temporal state smoothing."""
from collections import deque


class TemporalBeadTracker:
    """Smooth per-bead states over a sliding window; change state only after agree_count of window agree."""

    def __init__(self, window=5, agree_count=4):
        self.window = int(window)
        self.agree_count = int(agree_count)
        self._history = {}
        self._stable = {}

    def reset(self):
        self._history.clear()
        self._stable.clear()

    def update(self, bead_id, raw_state):
        if bead_id not in self._history:
            self._history[bead_id] = deque(maxlen=self.window)
            self._stable[bead_id] = raw_state
        hist = self._history[bead_id]
        hist.append(raw_state)
        if hist.count(raw_state) >= self.agree_count:
            self._stable[bead_id] = raw_state
        return self._stable[bead_id]

