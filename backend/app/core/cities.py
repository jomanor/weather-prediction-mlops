"""Seed data for the station registry.

These are the fourteen Spanish stations the ingest covers. On startup the API
inserts them into the ``cities`` collection when it is empty — that is all this
tuple is for. Once seeded, the Mongo registry is the only runtime source of the
station set: the ingest, the backfill, the quality meter and the analytics
aggregates all read their cities from it, so adding or deleting a station
through ``/cities`` immediately changes what they ingest and report. The tuple
is also the fallback when the registry is empty or unreadable. Names are kept
byte-for-byte as the ingest writer uses them, including the unaccented
``"Malaga"``. The country is the ISO 3166-1 alpha-2 code that completes the
registry identity: ``(name_key, country)`` is the unique key, so a second city
with the same name in another country can coexist. It is also the lookup the
country migration (``scripts/migrate_cities_country.py``) uses to backfill an
existing registry without guessing.

Every entry is a Spanish municipality with an AEMET forecast, so the AEMET
benchmark covers the whole registry. Pasadena, the only US station, was removed
on 2026-11-11 (owner decision, audit finding 16): the product is Iberia-only and
the map's camera cannot show it, so it only made "15 estaciones" disagree with
the pins on screen.
"""

from typing import Final

#: ``(name, latitude, longitude, country)`` for the default stations.
DEFAULT_CITIES: Final[tuple[tuple[str, float, float, str], ...]] = (
    ("El Ejido", 36.7756, -2.8144, "ES"),
    ("Almería", 36.8381, -2.4597, "ES"),
    ("Granada", 37.1773, -3.5986, "ES"),
    ("Paterna", 39.5028, -0.4408, "ES"),
    ("Madrid", 40.4168, -3.7038, "ES"),
    ("Barcelona", 41.3851, 2.1734, "ES"),
    ("Valencia", 39.4699, -0.3763, "ES"),
    ("Sevilla", 37.3891, -5.9845, "ES"),
    ("Zaragoza", 41.6488, -0.8891, "ES"),
    ("Malaga", 36.7213, -4.4214, "ES"),
    ("Murcia", 37.9922, -1.1307, "ES"),
    ("Palma", 39.5696, 2.6502, "ES"),
    ("Bilbao", 43.2630, -2.9350, "ES"),
    ("Alicante", 38.3452, -0.4810, "ES"),
)
