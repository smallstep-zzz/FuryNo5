"""Shared Python-compatible geometry for positive static read/write slices."""
from dataclasses import dataclass


@dataclass(frozen=True)
class SliceGeometry:
    input_size: int
    start: int
    stop: int
    step: int
    count: int

    @property
    def indices(self):
        return range(self.start, self.stop, self.step)

    def position(self, index):
        """Return the source position for a selected base coordinate, else None."""
        if type(index) is not int or not 0 <= index < self.input_size:
            raise ValueError('slice coordinate must be a static in-range integer')
        distance = index - self.start
        if index >= self.stop or distance < 0 or distance % self.step:
            return None
        return distance // self.step


def normalize_slice(size, start=None, end=None, step=1):
    """Normalize bounds without allocating index arrays; empty slices retain count0."""
    if type(size) is not int or size <= 0 or type(step) is not int or step <= 0:
        raise ValueError('slice needs a positive static dimension and step')
    if any(value is not None and type(value) is not int for value in (start, end)):
        raise ValueError('slice bounds require static integers or None')
    start, stop, step = slice(start, end, step).indices(size)
    count = (max(0, stop-start) + step-1) // step
    return SliceGeometry(size, start, stop, step, count)
