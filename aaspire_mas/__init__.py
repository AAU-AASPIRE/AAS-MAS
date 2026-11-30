"""aaspire_mas: the AASPIRE line's agents and the small runtime they run on.

- ``clock``: the wall clock, or simulated time for tests and the discrete-event simulation.
"""
from .clock import Clock, SimClock, WallClock, run

__all__ = ["Clock", "SimClock", "WallClock", "run"]
