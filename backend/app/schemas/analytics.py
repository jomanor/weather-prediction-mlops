"""Analytics schemas (``docs/batch4-contract.md`` → Contract 4).

Every field is null-tolerant: a missing observation serializes as ``null``
instead of a fabricated ``0``. Counts (``n``/``count``) default to ``0``;
nothing else is invented.
"""

from datetime import datetime

from pydantic import BaseModel


class WindSpeedBands(BaseModel):
    """Per-sector sample counts by km/h speed band (Beaufort-aligned).

    - ``calm``: ``< 5 km/h``
    - ``light``: ``5 <= speed < 15 km/h``
    - ``moderate``: ``15 <= speed < 30 km/h``
    - ``strong``: ``30 <= speed < 50 km/h``
    - ``gale``: ``>= 50 km/h``
    """

    calm: int = 0
    light: int = 0
    moderate: int = 0
    strong: int = 0
    gale: int = 0


class WindSector(BaseModel):
    sector: int  # 0..15, clockwise from N
    count: int = 0
    mean_speed: float | None = None  # km/h
    avg_speed: float | None = None  # km/h (additive alias of mean_speed)
    max_speed: float | None = None  # km/h
    bands: WindSpeedBands | None = None


class WindRoseResponse(BaseModel):
    city: str
    days: int
    generated_at: datetime
    sectors: list[WindSector]


class DiurnalCell(BaseModel):
    city: str
    hour: int  # local hour 0..23
    tmean: float | None = None
    n: int = 0


class DiurnalResponse(BaseModel):
    days: int
    generated_at: datetime
    cells: list[DiurnalCell]
