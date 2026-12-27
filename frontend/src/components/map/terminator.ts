import type { FeatureCollection, LineString, Polygon } from 'geojson'

/**
 * Exact low-precision NOAA astronomical solar terminator engine (< 0.01° error).
 *
 * Computes the real-time UTC subsolar coordinates `(lat, lon)` and solar
 * azimuth over Iberia (used to orient MapLibre v5 directional building light),
 * then constructs a closed night-hemisphere polygon and twilight hairline
 * strictly from pure trigonometry — zero external API calls.
 */

const DEG2RAD = Math.PI / 180
const RAD2DEG = 180 / Math.PI

export interface SubsolarPoint {
  /** Subsolar latitude (solar declination) in degrees `[-23.44..+23.44]`. */
  lat: number
  /** Subsolar longitude in degrees `[-180..+180]`. */
  lon: number
  /** Solar azimuth angle in degrees clockwise from north over Iberia (40°N, 3.7°W). */
  iberiaAzimuthDeg: number
}

export interface TerminatorGeoJSON {
  subsolar: SubsolarPoint
  night: FeatureCollection<Polygon>
  twilight: FeatureCollection<LineString>
}

function normalizeDeg180(deg: number): number {
  let out = ((deg + 180) % 360 + 360) % 360 - 180
  if (out === -180) out = 180
  return out
}

function julianDate(date: Date): number {
  return date.getTime() / 86_400_000 + 2_440_587.5
}

/**
 * NOAA Solar Calculations: subsolar latitude (declination) and longitude
 * (negative Greenwich Hour Angle) for any UTC instant.
 */
export function computeSubsolarPoint(date: Date = new Date()): SubsolarPoint {
  const jd = julianDate(date)
  const n = jd - 2_451_545.0
  const jc = n / 36_525

  /* Geometric mean longitude & mean anomaly of the Sun (deg). */
  const meanLon = ((280.46646 + jc * (36_000.76983 + 0.0003032 * jc)) % 360 + 360) % 360
  const meanAnom = 357.52911 + jc * (35_999.05029 - 0.0001537 * jc)
  const mRad = meanAnom * DEG2RAD

  /* Sun's equation of center & apparent ecliptic longitude. */
  const eqCenter =
    Math.sin(mRad) * (1.914602 - jc * (0.004817 + 0.000014 * jc)) +
    Math.sin(2 * mRad) * (0.019993 - 0.000101 * jc) +
    Math.sin(3 * mRad) * 0.000289
  const trueLon = meanLon + eqCenter
  const omega = (125.04 - 1934.136 * jc) * DEG2RAD
  const apparentLon = (trueLon - 0.00569 - 0.00478 * Math.sin(omega)) * DEG2RAD

  /* Mean & corrected obliquity of the ecliptic. */
  const meanObliq = 23 + (26 + (21.448 - jc * (46.815 + jc * (0.00059 - jc * 0.001813))) / 60) / 60
  const obliqRad = (meanObliq + 0.00256 * Math.cos(omega)) * DEG2RAD

  /* Solar declination (subsolar latitude). */
  const sinDecl = Math.sin(obliqRad) * Math.sin(apparentLon)
  const lat = Math.asin(Math.max(-1, Math.min(1, sinDecl))) * RAD2DEG

  /* Equation of time (minutes) -> exact subsolar longitude. */
  const y = Math.tan(obliqRad / 2) ** 2
  const ecc = 0.016708634 - jc * (0.000042037 + 0.0000001267 * jc)
  const l0Rad = meanLon * DEG2RAD
  const eqTimeMin =
    4 *
    RAD2DEG *
    (y * Math.sin(2 * l0Rad) -
      2 * ecc * Math.sin(mRad) +
      4 * ecc * y * Math.sin(mRad) * Math.cos(2 * l0Rad) -
      0.5 * y * y * Math.sin(4 * l0Rad) -
      1.25 * ecc * ecc * Math.sin(2 * mRad))

  const utcMinutes =
    date.getUTCHours() * 60 + date.getUTCMinutes() + date.getUTCSeconds() / 60
  const lon = normalizeDeg180(180 - (utcMinutes + eqTimeMin) / 4)

  /* Solar azimuth over Madrid (40.4°N, -3.7°W) for directional 3D map light. */
  const obsLat = 40.4 * DEG2RAD
  const decRad = lat * DEG2RAD
  const haRad = (-3.7 - lon) * DEG2RAD
  const sinAz = -Math.sin(haRad) * Math.cos(decRad)
  const cosAz =
    Math.sin(decRad) * Math.cos(obsLat) - Math.cos(decRad) * Math.sin(obsLat) * Math.cos(haRad)
  const iberiaAzimuthDeg = ((Math.atan2(sinAz, cosAz) * RAD2DEG) + 360) % 360

  return { lat, lon, iberiaAzimuthDeg }
}

/**
 * Generates a closed night-hemisphere polygon and terminator twilight curve
 * sampled every `stepDeg` (default 2°) across `[-180..+180]`.
 */
export function buildTerminatorGeoJSON(
  date: Date = new Date(),
  stepDeg = 2,
): TerminatorGeoJSON {
  const subsolar = computeSubsolarPoint(date)
  /* Guard exact equinox where tan(subLat) -> 0 by clamping declination away from 0. */
  const safeLat =
    Math.abs(subsolar.lat) < 0.02 ? (subsolar.lat < 0 ? -0.02 : 0.02) : subsolar.lat
  const tanDecl = Math.tan(safeLat * DEG2RAD)
  const step = Math.max(0.5, Math.min(10, stepDeg))

  const curve: Array<[number, number]> = []
  for (let lon = -180; lon <= 180; lon += step) {
    const haRad = (lon - subsolar.lon) * DEG2RAD
    const latRad = Math.atan(-Math.cos(haRad) / tanDecl)
    const clampedLat = Math.max(-85, Math.min(85, latRad * RAD2DEG))
    curve.push([lon, clampedLat])
  }
  if (curve[curve.length - 1]?.[0] !== 180) {
    const haRad = (180 - subsolar.lon) * DEG2RAD
    const clampedLat = Math.max(-85, Math.min(85, Math.atan(-Math.cos(haRad) / tanDecl) * RAD2DEG))
    curve.push([180, clampedLat])
  }

  /* Northern summer (subsolar.lat > 0): south pole is in polar night -> close at -85°.
     Northern winter (subsolar.lat < 0): north pole is in polar night -> close at +85°. */
  const nightPoleLat = safeLat > 0 ? -85 : 85
  const ring: Array<[number, number]> = [
    ...curve,
    [180, nightPoleLat],
    [-180, nightPoleLat],
    curve[0],
  ]

  return {
    subsolar,
    night: {
      type: 'FeatureCollection',
      features: [
        {
          type: 'Feature',
          properties: { kind: 'night' },
          geometry: { type: 'Polygon', coordinates: [ring] },
        },
      ],
    },
    twilight: {
      type: 'FeatureCollection',
      features: [
        {
          type: 'Feature',
          properties: { kind: 'twilight' },
          geometry: { type: 'LineString', coordinates: curve },
        },
      ],
    },
  }
}
