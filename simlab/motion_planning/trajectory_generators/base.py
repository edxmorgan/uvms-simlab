from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Sequence

import numpy as np


class VehicleTrajectoryGeneratorTemplate(ABC):
    """Base interface for vehicle Cartesian trajectory generators."""

    registry_name = ""
    visible = True

    active: bool

    @abstractmethod
    def current_reference(self):
        """Return owned XYZ position, velocity, acceleration arrays, or None.

        This read-only snapshot uses the execution clock without advancing it.
        It is available immediately after start, and absent when inactive.
        """
        pass

    def preview_samples(self, *, horizon=None, sample_dt=0.05):
        """Return (seconds-from-now, xyz) for the actual generated trajectory.

        Unsupported generators fail closed at the execution validation boundary.
        Preview must not advance the execution clock or consume a control step.
        """
        raise NotImplementedError('trajectory generator does not implement timed preview')

    @abstractmethod
    def preview_position(self, t_offset):
        """Evaluate the reference at an offset without advancing execution."""
        pass

    @abstractmethod
    def speed_bound(self):
        """Return a conservative speed bound for the remaining reference."""
        pass

    @abstractmethod
    def start_from_path(
        self,
        current_position: Sequence[float],
        path_xyz: np.ndarray,
        max_vel: Sequence[float],
        max_acc: Sequence[float],
        max_jerk: Sequence[float],
        current_velocity: Sequence[float] | None = None,
    ) -> None:
        pass

    @abstractmethod
    def install_pose_calculation(self, prepared) -> None:
        """Install one checked pose timeline without starting its execution clock."""
        pass

    @abstractmethod
    def reference_at(self, elapsed: float):
        """Read one complete pose/twist/acceleration sample at owner-supplied time.

        The execution owner supplies elapsed time. Implementations must not
        advance time by a callback count, wall clock, or independent timer.
        """
        pass

    @abstractmethod
    def close(self) -> None:
        pass


class WholeBodyTrajectorySamplerTemplate(ABC):
    """Evaluate the same continuous reference that was validated by the planner.

    The source solver/library owns interpolation and derivative mathematics.
    Implementations are read-only and use the request's world frame, body FRD
    derivatives and declared joint order. Execution supplies one elapsed time.
    """

    @property
    @abstractmethod
    def duration(self) -> float:
        pass

    @abstractmethod
    def sample(self, time_from_start: float):
        """Return one WholeBodyReference for 0 <= time_from_start <= duration.

        Evaluation outside the domain must raise ValueError. At duration the
        trajectory must provide a complete stationary endpoint for final hold.
        Repeated sampling at a time must not advance the trajectory.
        """
        pass
