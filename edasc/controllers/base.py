from abc import ABC, abstractmethod
from typing import Any, Dict, Mapping


class BaseController(ABC):
    """Minimal interface shared by experiment controllers."""

    @abstractmethod
    def reset(self) -> None:
        """Reset all stream-dependent controller state."""

    @abstractmethod
    def step(self, sample: Mapping[str, Any]) -> Dict[str, Any]:
        """Process one sample and return a decision record."""
