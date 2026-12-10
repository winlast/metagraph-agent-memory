"""Circuit breaker state for a single asynchronous storage client."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from time import monotonic


@dataclass(frozen=True)
class CircuitBreakerConfig:
    failure_threshold: int = 5
    recovery_seconds: float = 30.0

    def __post_init__(self):
        if type(self.failure_threshold) is not int or self.failure_threshold < 1:
            raise ValueError("failure_threshold must be a positive integer")
        if (
            isinstance(self.recovery_seconds, bool)
            or not isinstance(self.recovery_seconds, (int, float))
            or not isfinite(self.recovery_seconds)
            or self.recovery_seconds <= 0
        ):
            raise ValueError("recovery_seconds must be finite and positive")


@dataclass(frozen=True)
class _Permit:
    generation: int
    probe: bool = False


class _CircuitBreaker:
    def __init__(self, config: CircuitBreakerConfig):
        self.config = config
        self.failures = 0
        self._generation = 0
        self._open_until: float | None = None
        self._probe_in_flight = False

    @property
    def retry_after(self) -> float:
        return max(0.0, self._open_until - monotonic()) if self._open_until is not None else 0.0

    def admit(self) -> _Permit | None:
        # All state transitions are synchronous and belong to the client's event loop.
        if self._open_until is None:
            return _Permit(self._generation)
        if self.retry_after or self._probe_in_flight:
            return None
        self._probe_in_flight = True
        return _Permit(self._generation, probe=True)

    def complete(self, permit: _Permit, outage: bool | None) -> None:
        if permit.generation != self._generation:
            return  # A request from before the last opening cannot change the current state.
        if permit.probe:
            self._probe_in_flight = False
        if outage is None:
            return
        if not outage:
            self.failures = 0
            self._open_until = None
            return
        self.failures += 1
        if permit.probe or self.failures >= self.config.failure_threshold:
            self._generation += 1
            self._open_until = monotonic() + self.config.recovery_seconds
