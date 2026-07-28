from dataclasses import dataclass


@dataclass
class EDASCState:
    """Mutable mode state of the deterministic EDASC policy."""

    mode: str = "L0"
    last_switch_t: float = -1e9
    burst_until_t: float = -1e9
