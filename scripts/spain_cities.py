"""Authoritative 54-city persistent Spanish station catalog.

Covers every Spanish administrative territory:
- All 50 provincial capitals (INE provinces 01..50),
- Both autonomous cities: Ceuta (51) and Melilla (52),
- Both legacy persistent stations: El Ejido (04079) and Paterna (46190).

Existing station names are preserved byte-for-byte — including the unaccented
``"Malaga"`` — so historical ``raw_weather`` / ``weather_features`` series,
trained models, and deep links remain uninterrupted. Every entry carries its
verified official 5-digit AEMET/INE municipality code (``aemet_code``),
coordinates, elevation (meters above sea level), province, autonomous
community, and climatic/geographic region.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final, Literal

CityKind = Literal["capital", "autonomous_city", "legacy"]


@dataclass(frozen=True, slots=True)
class SpainCity:
    """Immutable metadata for one persistent Spanish meteorological station."""

    name: str
    latitude: float
    longitude: float
    elevation: int
    aemet_code: str
    province: str
    autonomous_community: str
    region: str
    country: str = "ES"
    kind: CityKind = "capital"

    @property
    def name_key(self) -> str:
        """Case-insensitive identity matching ``backend/app/repositories/city_repo.py``."""
        return self.name.strip().casefold()

    @property
    def ine_province(self) -> str:
        """Two-digit INE province prefix (``"01"`` .. ``"52"``)."""
        return self.aemet_code[:2]

    def to_mongo_document(self) -> dict[str, object]:
        """MongoDB ``cities`` registry document shape (backward-compatible)."""
        return {
            "name": self.name,
            "name_key": self.name_key,
            "country": self.country,
            "latitude": self.latitude,
            "longitude": self.longitude,
            "elevation": self.elevation,
            "aemet_code": self.aemet_code,
            "province": self.province,
            "autonomous_community": self.autonomous_community,
            "region": self.region,
        }


#: Complete 54-station Spanish persistent ML catalog (14 existing + 40 added).
SPAIN_CITIES: Final[tuple[SpainCity, ...]] = (
    # --- Existing 14 persistent stations (exact legacy names & coordinates) ---
    SpainCity(
        name="Madrid",
        latitude=40.4168,
        longitude=-3.7038,
        elevation=667,
        aemet_code="28079",
        province="Madrid",
        autonomous_community="Comunidad de Madrid",
        region="Centro",
    ),
    SpainCity(
        name="Barcelona",
        latitude=41.3851,
        longitude=2.1734,
        elevation=12,
        aemet_code="08019",
        province="Barcelona",
        autonomous_community="Cataluña",
        region="Mediterráneo",
    ),
    SpainCity(
        name="Valencia",
        latitude=39.4699,
        longitude=-0.3763,
        elevation=15,
        aemet_code="46250",
        province="Valencia",
        autonomous_community="Comunitat Valenciana",
        region="Mediterráneo",
    ),
    SpainCity(
        name="Sevilla",
        latitude=37.3891,
        longitude=-5.9845,
        elevation=7,
        aemet_code="41091",
        province="Sevilla",
        autonomous_community="Andalucía",
        region="Sur",
    ),
    SpainCity(
        name="Zaragoza",
        latitude=41.6488,
        longitude=-0.8891,
        elevation=199,
        aemet_code="50297",
        province="Zaragoza",
        autonomous_community="Aragón",
        region="Valle del Ebro",
    ),
    SpainCity(
        # Byte-exact legacy unaccented name preserved intentionally.
        name="Malaga",
        latitude=36.7213,
        longitude=-4.4214,
        elevation=11,
        aemet_code="29067",
        province="Málaga",
        autonomous_community="Andalucía",
        region="Sur",
    ),
    SpainCity(
        name="Murcia",
        latitude=37.9922,
        longitude=-1.1307,
        elevation=43,
        aemet_code="30030",
        province="Murcia",
        autonomous_community="Región de Murcia",
        region="Mediterráneo",
    ),
    SpainCity(
        name="Palma",
        latitude=39.5696,
        longitude=2.6502,
        elevation=13,
        aemet_code="07040",
        province="Illes Balears",
        autonomous_community="Illes Balears",
        region="Baleares",
    ),
    SpainCity(
        name="Bilbao",
        latitude=43.2630,
        longitude=-2.9350,
        elevation=19,
        aemet_code="48020",
        province="Bizkaia",
        autonomous_community="País Vasco",
        region="Cantábrico",
    ),
    SpainCity(
        name="Alicante",
        latitude=38.3452,
        longitude=-0.4810,
        elevation=8,
        aemet_code="03014",
        province="Alicante",
        autonomous_community="Comunitat Valenciana",
        region="Mediterráneo",
    ),
    SpainCity(
        name="Granada",
        latitude=37.1773,
        longitude=-3.5986,
        elevation=738,
        aemet_code="18087",
        province="Granada",
        autonomous_community="Andalucía",
        region="Sur",
    ),
    SpainCity(
        name="Almería",
        latitude=36.8381,
        longitude=-2.4597,
        elevation=23,
        aemet_code="04013",
        province="Almería",
        autonomous_community="Andalucía",
        region="Sur",
    ),
    SpainCity(
        name="El Ejido",
        latitude=36.7756,
        longitude=-2.8144,
        elevation=80,
        aemet_code="04079",
        province="Almería",
        autonomous_community="Andalucía",
        region="Sur",
        kind="legacy",
    ),
    SpainCity(
        name="Paterna",
        latitude=39.5028,
        longitude=-0.4408,
        elevation=70,
        aemet_code="46190",
        province="Valencia",
        autonomous_community="Comunitat Valenciana",
        region="Mediterráneo",
        kind="legacy",
    ),
    # --- Remaining 38 provincial capitals (INE provinces 01..49) ---
    SpainCity(
        name="Vitoria-Gasteiz",
        latitude=42.8467,
        longitude=-2.6716,
        elevation=525,
        aemet_code="01059",
        province="Álava",
        autonomous_community="País Vasco",
        region="Cantábrico",
    ),
    SpainCity(
        name="Albacete",
        latitude=38.9943,
        longitude=-1.8585,
        elevation=686,
        aemet_code="02003",
        province="Albacete",
        autonomous_community="Castilla-La Mancha",
        region="Centro",
    ),
    SpainCity(
        name="Ávila",
        latitude=40.6567,
        longitude=-4.6812,
        elevation=1132,
        aemet_code="05019",
        province="Ávila",
        autonomous_community="Castilla y León",
        region="Centro",
    ),
    SpainCity(
        name="Badajoz",
        latitude=38.8794,
        longitude=-6.9707,
        elevation=185,
        aemet_code="06015",
        province="Badajoz",
        autonomous_community="Extremadura",
        region="Oeste",
    ),
    SpainCity(
        name="Burgos",
        latitude=42.3439,
        longitude=-3.6969,
        elevation=856,
        aemet_code="09059",
        province="Burgos",
        autonomous_community="Castilla y León",
        region="Centro",
    ),
    SpainCity(
        name="Cáceres",
        latitude=39.4753,
        longitude=-6.3724,
        elevation=459,
        aemet_code="10037",
        province="Cáceres",
        autonomous_community="Extremadura",
        region="Oeste",
    ),
    SpainCity(
        name="Cádiz",
        latitude=36.5271,
        longitude=-6.2886,
        elevation=11,
        aemet_code="11012",
        province="Cádiz",
        autonomous_community="Andalucía",
        region="Sur",
    ),
    SpainCity(
        name="Castellón de la Plana",
        latitude=39.9864,
        longitude=-0.0513,
        elevation=30,
        aemet_code="12040",
        province="Castellón",
        autonomous_community="Comunitat Valenciana",
        region="Mediterráneo",
    ),
    SpainCity(
        name="Ciudad Real",
        latitude=38.9848,
        longitude=-3.9274,
        elevation=628,
        aemet_code="13034",
        province="Ciudad Real",
        autonomous_community="Castilla-La Mancha",
        region="Centro",
    ),
    SpainCity(
        name="Córdoba",
        latitude=37.8882,
        longitude=-4.7794,
        elevation=106,
        aemet_code="14021",
        province="Córdoba",
        autonomous_community="Andalucía",
        region="Sur",
    ),
    SpainCity(
        name="A Coruña",
        latitude=43.3623,
        longitude=-8.4115,
        elevation=26,
        aemet_code="15030",
        province="A Coruña",
        autonomous_community="Galicia",
        region="Noroeste",
    ),
    SpainCity(
        name="Cuenca",
        latitude=40.0704,
        longitude=-2.1374,
        elevation=946,
        aemet_code="16078",
        province="Cuenca",
        autonomous_community="Castilla-La Mancha",
        region="Centro",
    ),
    SpainCity(
        name="Girona",
        latitude=41.9794,
        longitude=2.8214,
        elevation=76,
        aemet_code="17079",
        province="Girona",
        autonomous_community="Cataluña",
        region="Mediterráneo",
    ),
    SpainCity(
        name="Guadalajara",
        latitude=40.6337,
        longitude=-3.1674,
        elevation=708,
        aemet_code="19130",
        province="Guadalajara",
        autonomous_community="Castilla-La Mancha",
        region="Centro",
    ),
    SpainCity(
        name="San Sebastián",
        latitude=43.3183,
        longitude=-1.9812,
        elevation=6,
        aemet_code="20069",
        province="Gipuzkoa",
        autonomous_community="País Vasco",
        region="Cantábrico",
    ),
    SpainCity(
        name="Huelva",
        latitude=37.2614,
        longitude=-6.9447,
        elevation=54,
        aemet_code="21041",
        province="Huelva",
        autonomous_community="Andalucía",
        region="Sur",
    ),
    SpainCity(
        name="Huesca",
        latitude=42.1401,
        longitude=-0.4089,
        elevation=488,
        aemet_code="22125",
        province="Huesca",
        autonomous_community="Aragón",
        region="Valle del Ebro",
    ),
    SpainCity(
        name="Jaén",
        latitude=37.7796,
        longitude=-3.7849,
        elevation=573,
        aemet_code="23050",
        province="Jaén",
        autonomous_community="Andalucía",
        region="Sur",
    ),
    SpainCity(
        name="León",
        latitude=42.5987,
        longitude=-5.5671,
        elevation=837,
        aemet_code="24089",
        province="León",
        autonomous_community="Castilla y León",
        region="Centro",
    ),
    SpainCity(
        name="Lleida",
        latitude=41.6176,
        longitude=0.6200,
        elevation=155,
        aemet_code="25120",
        province="Lleida",
        autonomous_community="Cataluña",
        region="Mediterráneo",
    ),
    SpainCity(
        name="Logroño",
        latitude=42.4627,
        longitude=-2.4450,
        elevation=384,
        aemet_code="26089",
        province="La Rioja",
        autonomous_community="La Rioja",
        region="Valle del Ebro",
    ),
    SpainCity(
        name="Lugo",
        latitude=43.0097,
        longitude=-7.5567,
        elevation=465,
        aemet_code="27028",
        province="Lugo",
        autonomous_community="Galicia",
        region="Noroeste",
    ),
    SpainCity(
        name="Pamplona",
        latitude=42.8125,
        longitude=-1.6458,
        elevation=450,
        aemet_code="31201",
        province="Navarra",
        autonomous_community="Comunidad Foral de Navarra",
        region="Valle del Ebro",
    ),
    SpainCity(
        name="Ourense",
        latitude=42.3358,
        longitude=-7.8639,
        elevation=139,
        aemet_code="32054",
        province="Ourense",
        autonomous_community="Galicia",
        region="Noroeste",
    ),
    SpainCity(
        name="Oviedo",
        latitude=43.3619,
        longitude=-5.8494,
        elevation=232,
        aemet_code="33044",
        province="Asturias",
        autonomous_community="Principado de Asturias",
        region="Cantábrico",
    ),
    SpainCity(
        name="Palencia",
        latitude=42.0096,
        longitude=-4.5288,
        elevation=749,
        aemet_code="34120",
        province="Palencia",
        autonomous_community="Castilla y León",
        region="Centro",
    ),
    SpainCity(
        name="Las Palmas de Gran Canaria",
        latitude=28.1235,
        longitude=-15.4363,
        elevation=8,
        aemet_code="35016",
        province="Las Palmas",
        autonomous_community="Canarias",
        region="Canarias",
    ),
    SpainCity(
        name="Pontevedra",
        latitude=42.4310,
        longitude=-8.6444,
        elevation=20,
        aemet_code="36038",
        province="Pontevedra",
        autonomous_community="Galicia",
        region="Noroeste",
    ),
    SpainCity(
        name="Salamanca",
        latitude=40.9701,
        longitude=-5.6635,
        elevation=802,
        aemet_code="37274",
        province="Salamanca",
        autonomous_community="Castilla y León",
        region="Centro",
    ),
    SpainCity(
        name="Santa Cruz de Tenerife",
        latitude=28.4636,
        longitude=-16.2518,
        elevation=4,
        aemet_code="38038",
        province="Santa Cruz de Tenerife",
        autonomous_community="Canarias",
        region="Canarias",
    ),
    SpainCity(
        name="Santander",
        latitude=43.4623,
        longitude=-3.8099,
        elevation=15,
        aemet_code="39075",
        province="Cantabria",
        autonomous_community="Cantabria",
        region="Cantábrico",
    ),
    SpainCity(
        name="Segovia",
        latitude=40.9429,
        longitude=-4.1088,
        elevation=1005,
        aemet_code="40194",
        province="Segovia",
        autonomous_community="Castilla y León",
        region="Centro",
    ),
    SpainCity(
        name="Soria",
        latitude=41.7665,
        longitude=-2.4790,
        elevation=1063,
        aemet_code="42173",
        province="Soria",
        autonomous_community="Castilla y León",
        region="Centro",
    ),
    SpainCity(
        name="Tarragona",
        latitude=41.1189,
        longitude=1.2445,
        elevation=68,
        aemet_code="43148",
        province="Tarragona",
        autonomous_community="Cataluña",
        region="Mediterráneo",
    ),
    SpainCity(
        name="Teruel",
        latitude=40.3456,
        longitude=-1.1065,
        elevation=915,
        aemet_code="44216",
        province="Teruel",
        autonomous_community="Aragón",
        region="Valle del Ebro",
    ),
    SpainCity(
        name="Toledo",
        latitude=39.8628,
        longitude=-4.0273,
        elevation=529,
        aemet_code="45168",
        province="Toledo",
        autonomous_community="Castilla-La Mancha",
        region="Centro",
    ),
    SpainCity(
        name="Valladolid",
        latitude=41.6523,
        longitude=-4.7245,
        elevation=698,
        aemet_code="47186",
        province="Valladolid",
        autonomous_community="Castilla y León",
        region="Centro",
    ),
    SpainCity(
        name="Zamora",
        latitude=41.5035,
        longitude=-5.7467,
        elevation=652,
        aemet_code="49275",
        province="Zamora",
        autonomous_community="Castilla y León",
        region="Centro",
    ),
    # --- Autonomous cities (INE provinces 51 & 52) ---
    SpainCity(
        name="Ceuta",
        latitude=35.8894,
        longitude=-5.3213,
        elevation=10,
        aemet_code="51001",
        province="Ceuta",
        autonomous_community="Ceuta",
        region="Norte de África",
        kind="autonomous_city",
    ),
    SpainCity(
        name="Melilla",
        latitude=35.2923,
        longitude=-2.9381,
        elevation=30,
        aemet_code="52001",
        province="Melilla",
        autonomous_community="Melilla",
        region="Norte de África",
        kind="autonomous_city",
    ),
)

#: ``(name, latitude, longitude, country)`` tuple matching ``app.core.cities.DEFAULT_CITIES``.
SPAIN_DEFAULT_CITIES: Final[tuple[tuple[str, float, float, str], ...]] = tuple(
    (city.name, city.latitude, city.longitude, city.country) for city in SPAIN_CITIES
)

#: ``name -> official 5-digit AEMET/INE municipality code``.
SPAIN_AEMET_INE_CODES: Final[dict[str, str]] = {city.name: city.aemet_code for city in SPAIN_CITIES}

#: ``name -> SpainCity`` lookup table.
SPAIN_CITIES_BY_NAME: Final[dict[str, SpainCity]] = {city.name: city for city in SPAIN_CITIES}

#: Legacy non-capital stations preserved from the original 14-city registry.
LEGACY_CITY_NAMES: Final[frozenset[str]] = frozenset(
    city.name for city in SPAIN_CITIES if city.kind == "legacy"
)

#: Autonomous cities (INE provinces 51 & 52).
AUTONOMOUS_CITY_NAMES: Final[frozenset[str]] = frozenset(
    city.name for city in SPAIN_CITIES if city.kind == "autonomous_city"
)
