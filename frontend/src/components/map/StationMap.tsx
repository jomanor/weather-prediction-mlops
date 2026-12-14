import maplibregl from "maplibre-gl";
import type {
  FilterSpecification,
  GeoJSONSource,
  MapMouseEvent,
  PropertyValueSpecification,
  RasterTileSource,
  StyleSpecification,
} from "maplibre-gl";
import {
  useCallback,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
} from "react";

import type { StationCollection } from "@/api/schemas";
import { usePreferences, type BasemapId } from "@/app/preferences";
import { MAP_PAINT } from "@/lib/chart-theme";
import { cn } from "@/lib/cn";
import { clamp } from "@/lib/format";
import { RAMP_DOMAINS, rampBreaks, rampHex, type RampName } from "@/lib/ramps";

import {
  toAircraftGeoJSON,
  useAircraft,
  viewportBbox,
  type AircraftProperties,
} from "./aircraft";
import {
  failingLayerId,
  geojsonSourceSpec,
  layerSpecFor,
  loadedLayerId,
  opacityExpression,
  orderedLayerPrefs,
  overlayLayerId,
  overlaySourceId,
  sourceSpecFor,
} from "./layer-engine";
import { LAYER_CATALOG } from "./layer-catalog";
import { MapLayersPanel } from "./MapLayersControl";
import { MobileMapLayers } from "./MobileMapLayers";
import { RadarControls } from "./RadarControls";
import { radarTileUrl, useRadar } from "./radar";
import { stationSourceSpec, toStationGeoJSON } from "./station-geojson";
import { StationPopup } from "./StationPopup";
import { useLayerPrefs } from "./use-layer-prefs";
import { WEATHER_IMAGE_PREFIX, ensureMapIcons } from "./weather-icons";
import { WindFieldCanvas } from "./WindFieldCanvas";
import type { WindStation } from "./wind-field";

import "maplibre-gl/dist/maplibre-gl.css";

/* Keyless providers only. Carto supplies the vector basemaps; OpenTopoMap the
 * raster relief basemap. Elevation is one optional overlay (`hillshade`) over
 * whichever basemap is active. */
const CARTO_STYLES: Record<"positron" | "dark", string> = {
  positron: "https://basemaps.cartocdn.com/gl/positron-gl-style/style.json",
  dark: "https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json",
};

const TOPO_STYLE: StyleSpecification = {
  version: 8,
  // Symbol layers (cluster counts) need a glyph source; this one is keyless.
  glyphs: "https://fonts.openmaptiles.org/{fontstack}/{range}.pbf",
  sources: {
    opentopomap: {
      type: "raster",
      tiles: ["https://tile.opentopomap.org/{z}/{x}/{y}.png"],
      tileSize: 256,
      maxzoom: 17,
      attribution: "© OpenStreetMap · SRTM · © OpenTopoMap",
    },
  },
  layers: [{ id: "opentopomap", type: "raster", source: "opentopomap" }],
};

export function basemapStyle(basemap: BasemapId): string | StyleSpecification {
  return basemap === "topo" ? TOPO_STYLE : CARTO_STYLES[basemap];
}

const IBERIA_CENTER: [number, number] = [-3.9, 39.9];

/** Finger-sized hit tolerance around a tap, in CSS px (the minimum touch target). */
const TAP_TOLERANCE_PX = 22;

/* MapLibre ships English strings; the app is Spanish. Only the ones this map
   renders (zoom pair, and the cooperative-gesture hint on touch) are patched. */
const MAP_LOCALE: Record<string, string> = {
  "CooperativeGesturesHandler.MobileHelpText":
    "Usa dos dedos para mover el mapa",
  "NavigationControl.ZoomIn": "Acercar",
  "NavigationControl.ZoomOut": "Alejar",
};

/* Phones put the zoom/compass pair in the top-right corner: the bottom-right
   slot sits under the bottom navigation and the layers sheet (v3 §2.3). */
function usesPhoneChrome(): boolean {
  return (
    typeof window !== "undefined" &&
    typeof window.matchMedia === "function" &&
    window.matchMedia("(max-width: 767px)").matches
  );
}

/* A touch device drags the page with one finger: on the map, that drag would
   otherwise pan the map and trap the page, so touches use cooperative gestures
   (two fingers to move the map) while the 44 px zoom pair stays one-finger. */
function usesCooperativeGestures(): boolean {
  return (
    typeof window !== "undefined" &&
    typeof window.matchMedia === "function" &&
    window.matchMedia("(pointer: coarse)").matches
  );
}

const STATIONS_SOURCE = "meteoml-stations";
const AIRCRAFT_SOURCE = overlaySourceId("aircraft");
const AIRCRAFT_LAYER = overlayLayerId("aircraft");
const STATION_HALO_LAYER = "meteoml-stations-halo";
const STATION_SELECTED_LAYER = "meteoml-stations-selected";
const STATION_POINTS_LAYER = "meteoml-stations-points";
const CLUSTERS_LAYER = "meteoml-stations-clusters";
const CLUSTER_COUNT_LAYER = "meteoml-stations-cluster-count";
const UNCLUSTERED_FILTER: FilterSpecification = ["!", ["has", "point_count"]];

/** Map transitions follow the resolved motion setting, in-app + OS. */
function motionDuration(ms: number, motion: string): number {
  return motion === "full" ? ms : 0;
}

/** Data-driven `['step', …]` expression straight from the token ramp. */
function rampStepExpression(
  name: RampName,
  property: string,
  domain: readonly [number, number] = RAMP_DOMAINS[name],
): PropertyValueSpecification<string> {
  const values: Array<string | number> = [rampHex(name, 0)];
  rampBreaks(name, domain).forEach((threshold, index) => {
    values.push(threshold, rampHex(name, index + 1));
  });
  return [
    "step",
    ["get", property],
    ...values,
  ] as unknown as PropertyValueSpecification<string>;
}

interface StationMapProps {
  collection: StationCollection | null;
  selectedCity: string | null;
  onSelect: (city: string) => void;
  className?: string;
}

export function StationMap({
  collection,
  selectedCity,
  onSelect,
  className,
}: StationMapProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const workspaceRef = useRef<HTMLDivElement>(null);
  const mapRef = useRef<maplibregl.Map | null>(null);
  const resizeFrameRef = useRef<number | null>(null);
  /* State, not just the ref, so the wind canvas can attach to the instance. */
  const [mapInstance, setMapInstance] = useState<maplibregl.Map | null>(null);
  const { isDark, palette, basemap, setBasemap, units, effectiveMotion } =
    usePreferences();
  const effectiveMotionRef = useRef(effectiveMotion);
  const layerPrefs = useLayerPrefs();
  const radarVisible =
    layerPrefs.layers.find((pref) => pref.id === "radar")?.visible === true;
  const radar = useRadar(radarVisible);
  const [layerErrors, setLayerErrors] = useState<Record<string, string>>({});

  /* One resize per frame, shared by the ResizeObserver, the sidebar track and
     the collapse animation: dragging the separator cannot queue two calls. */
  const scheduleResize = useCallback(() => {
    if (mapRef.current === null) return;
    if (resizeFrameRef.current !== null) return;
    resizeFrameRef.current = requestAnimationFrame(() => {
      resizeFrameRef.current = null;
      mapRef.current?.resize();
    });
  }, []);

  const geoJson = useMemo(() => toStationGeoJSON(collection), [collection]);

  /* UI-10: the interpolated field is built from the same observations the pins
     show; a station without a wind reading is not invented into the field. */
  const windStations = useMemo<WindStation[]>(() => {
    const features = collection?.features ?? [];
    const result: WindStation[] = [];
    for (const feature of features) {
      const properties = feature.properties;
      if (properties.wind_speed === null || properties.wind_direction === null) continue;
      const [lon, lat] = feature.geometry.coordinates;
      result.push({
        lat,
        lon,
        speed: properties.wind_speed,
        direction: properties.wind_direction,
      });
    }
    return result;
  }, [collection]);
  const windPref = layerPrefs.layers.find((pref) => pref.id === "wind");
  const windVisible = windPref?.visible ?? true;
  const windOpacity = windPref?.opacity ?? 0.35;

  /* PLAT-07: off by default; the hook stops polling when the tab is hidden and
     reports `skipped` for a viewport too wide for OpenSky's 10° budget. */
  const aircraftVisible =
    layerPrefs.layers.find((pref) => pref.id === "aircraft")?.visible === true;
  const getBounds = useCallback(() => mapRef.current?.getBounds() ?? null, []);
  /* Bumped on moveend when the viewport changed, so a zoom into the 10° budget
     refetches at once instead of waiting for the next 60 s poll. */
  const [aircraftRefresh, setAircraftRefresh] = useState(0);
  const aircraft = useAircraft(aircraftVisible, getBounds, undefined, undefined, aircraftRefresh);
  const aircraftCount = aircraft.data?.aircraft.length ?? 0;
  const zoomToAircraft = useCallback(() => {
    const map = mapRef.current;
    if (!map) return;
    /* Fit roughly 6 degrees across the viewport instead of a fixed zoom 10.
       Zoom 10 on an 810 px map is a 0.6 deg box, which routinely contains no
       aircraft at all — the action looked broken. The 10 deg cap is the
       request budget, not a target. */
    const width = map.getContainer().clientWidth || 800;
    const targetSpan = 6;
    const fitted = Math.log2((360 * width) / (512 * targetSpan));
    const zoom = Math.max(map.getZoom(), Math.min(10, fitted));
    map.easeTo({ zoom, duration: motionDuration(480, effectiveMotion) });
  }, [effectiveMotion]);
  const aircraftGeoJson = useMemo(
    () => toAircraftGeoJSON(aircraft.data),
    [aircraft.data],
  );
  const aircraftGeoJsonRef = useRef(aircraftGeoJson);
  const [aircraftTip, setAircraftTip] = useState<{
    x: number;
    y: number;
    properties: AircraftProperties;
  } | null>(null);

  /* UI-01: a pin opens this station's popover instead of navigating away. The
     zoom, active layers and preferences are untouched; `onSelect` only runs
     when its "Abrir estación" button is pressed. */
  const [activeCity, setActiveCity] = useState<string | null>(null);
  const [anchor, setAnchor] = useState<{ x: number; y: number } | null>(null);
  const popupRef = useRef<HTMLDivElement>(null);
  const activeFeature = useMemo(
    () =>
      activeCity
        ? (geoJson.features.find(
            (feature) => feature.properties.city === activeCity,
          ) ?? null)
        : null,
    [activeCity, geoJson],
  );

  /* Latest props/state for callbacks bound once at map creation. */
  const selectedCityRef = useRef(selectedCity);
  const geoJsonRef = useRef(geoJson);
  const basemapRef = useRef(basemap);
  const radarUrl =
    radar.host && radar.current
      ? radarTileUrl(radar.host, radar.current)
      : null;

  useEffect(() => {
    selectedCityRef.current = selectedCity;
  }, [selectedCity]);
  useEffect(() => {
    geoJsonRef.current = geoJson;
  }, [geoJson]);
  useEffect(() => {
    effectiveMotionRef.current = effectiveMotion;
  }, [effectiveMotion]);
  useEffect(() => {
    aircraftGeoJsonRef.current = aircraftGeoJson;
  }, [aircraftGeoJson]);
  useEffect(() => {
    basemapRef.current = basemap;
  }, [basemap]);
  useEffect(() => {
    if (!aircraftVisible) setAircraftTip(null);
  }, [aircraftVisible]);

  useEffect(() => {
    if (!containerRef.current || mapRef.current) return;

    const map = new maplibregl.Map({
      container: containerRef.current,
      style: basemapStyle(basemapRef.current),
      center: IBERIA_CENTER,
      zoom: 5.1,
      attributionControl: { compact: true },
      locale: MAP_LOCALE,
      cooperativeGestures: usesCooperativeGestures(),
      /* One resize owner: MapLibre's own observer would add a second call per
         frame on top of the shared scheduler below. */
      trackResize: false,
    });

    const navigation = new maplibregl.NavigationControl({ showCompass: true });
    map.addControl(navigation, usesPhoneChrome() ? "top-right" : "bottom-right");
    /* Rotation (or a resize across 768) moves the pair without losing it. */
    const phoneChrome = window.matchMedia("(max-width: 767px)");
    const onChromeChange = (event: MediaQueryListEvent) => {
      map.removeControl(navigation);
      map.addControl(navigation, event.matches ? "top-right" : "bottom-right");
    };
    phoneChrome.addEventListener("change", onChromeChange);
    mapRef.current = map;
    setMapInstance(map);

    /* One delegated handler per event; layer ids are checked at event time so
       it survives style swaps and StrictMode remounts. */
    const handleClick = (event: MapMouseEvent) => {
      setActiveCity(null);
      setAircraftTip(null);
      const clusterLayers = [CLUSTERS_LAYER].filter((id) => map.getLayer(id));
      if (clusterLayers.length) {
        const feature = map.queryRenderedFeatures(event.point, {
          layers: clusterLayers,
        })[0];
        const clusterId = feature?.properties?.cluster_id;
        const source = map.getSource(STATIONS_SOURCE) as
          GeoJSONSource | undefined;
        if (feature && typeof clusterId === "number" && source) {
          void source.getClusterExpansionZoom(clusterId).then((zoom) => {
            if (mapRef.current !== map) return;
            const geometry = feature.geometry;
            if (geometry.type !== "Point") return;
            map.easeTo({
              center: geometry.coordinates as [number, number],
              zoom,
              duration: motionDuration(500, effectiveMotionRef.current),
            });
          });
          return;
        }
      }
      const pointLayers = [STATION_POINTS_LAYER].filter((id) =>
        map.getLayer(id),
      );
      if (!pointLayers.length) return;

      /* A weather glyph is ~24px: query a finger-sized box around the tap and
         keep the nearest station, instead of the one the fingertip landed on. */
      const point = event.point;
      const box: [{ x: number; y: number }, { x: number; y: number }] = [
        { x: point.x - TAP_TOLERANCE_PX, y: point.y - TAP_TOLERANCE_PX },
        { x: point.x + TAP_TOLERANCE_PX, y: point.y + TAP_TOLERANCE_PX },
      ];
      const candidates = map.queryRenderedFeatures(box as never, {
        layers: pointLayers,
      });
      if (!candidates.length) return;

      const distance = (candidate: (typeof candidates)[number]) => {
        const geometry = candidate.geometry;
        if (geometry.type !== "Point" || typeof map.project !== "function")
          return 0;
        const projected = map.project(geometry.coordinates as [number, number]);
        return Math.hypot(projected.x - point.x, projected.y - point.y);
      };
      const nearest = candidates.reduce((best, candidate) =>
        distance(candidate) < distance(best) ? candidate : best,
      );
      const city = nearest.properties?.city;
      if (typeof city === "string") setActiveCity(city);
    };

    const handleMove = (event: MapMouseEvent) => {
      const layers = [CLUSTERS_LAYER, STATION_POINTS_LAYER].filter((id) =>
        map.getLayer(id),
      );
      const interactive = layers.length
        ? map.queryRenderedFeatures(event.point, { layers }).length > 0
        : false;
      map.getCanvas().style.cursor = interactive ? "pointer" : "";

      /* The aircraft tooltip is hover-only and non-blocking: no click, no
         popover, and the map keeps panning underneath it. */
      const aircraftLayers = [AIRCRAFT_LAYER].filter((id) => map.getLayer(id));
      const hovered = aircraftLayers.length
        ? map.queryRenderedFeatures(event.point, { layers: aircraftLayers })[0]
        : undefined;
      if (hovered?.geometry.type === "Point" && hovered.properties) {
        const properties = hovered.properties as unknown as AircraftProperties;
        const projected = map.project(
          hovered.geometry.coordinates as [number, number],
        );
        setAircraftTip((previous) =>
          previous?.properties.icao24 === properties.icao24
            ? previous
            : { x: projected.x, y: projected.y, properties },
        );
      } else {
        setAircraftTip((previous) => (previous ? null : previous));
      }
    };

    /* UI-11: one broken source is an inline row error; the basemap, station
       layer and every other overlay keep rendering. A source that later loads
       clears its own error. */
    const handleLayerError = (event: unknown) => {
      const id = failingLayerId(event, LAYER_CATALOG);
      if (!id) return;
      setLayerErrors((previous) =>
        previous[id]
          ? previous
          : { ...previous, [id]: "No se pudo cargar esta capa." },
      );
    };
    const handleLayerData = (event: unknown) => {
      const id = loadedLayerId(event, LAYER_CATALOG);
      if (!id) return;
      setLayerErrors((previous) => {
        if (!previous[id]) return previous;
        const next = { ...previous };
        delete next[id];
        return next;
      });
    };

    map.on("click", handleClick);
    map.on("mousemove", handleMove);
    map.on("error", handleLayerError);
    map.on("sourcedata", handleLayerData);

    // The container can settle after mount (lazy load, fonts, layout shifts),
    // which leaves the canvas short of its box. Track it explicitly, through
    // the same frame scheduler the sidebar uses.
    const observer = new ResizeObserver(() => scheduleResize());
    observer.observe(containerRef.current);
    map.once("load", () => scheduleResize());

    return () => {
      observer.disconnect();
      phoneChrome.removeEventListener("change", onChromeChange);
      if (resizeFrameRef.current !== null) {
        cancelAnimationFrame(resizeFrameRef.current);
        resizeFrameRef.current = null;
      }
      map.off("click", handleClick);
      map.off("mousemove", handleMove);
      map.off("error", handleLayerError);
      map.off("sourcedata", handleLayerData);
      map.remove();
      mapRef.current = null;
      setMapInstance(null);
    };
    // The map is created once; style swaps are handled below via setStyle.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  /* setStyle wipes every custom source/layer, and calling it while the initial
     style is still loading crashes MapLibre's style-diff. Track what was last
     applied instead of "first run" — StrictMode re-runs effects on the same
     instance, so a first-run flag would be consumed before the remount. */
  const appliedStyleRef = useRef<BasemapId>(basemap);
  useEffect(() => {
    if (appliedStyleRef.current === basemap) return;
    appliedStyleRef.current = basemap;
    mapRef.current?.setStyle(basemapStyle(basemap));
  }, [basemap]);

  /* Re-apply every custom source/layer after a style load or theme/basemap
     swap. Async because the SDF glyphs must exist before the symbol layers. */
  useEffect(() => {
    const map = mapRef.current;
    if (!map) return;
    let cancelled = false;

    const apply = async () => {
      /* StrictMode double-mounts; a stale instance's listener must not touch the live map. */
      if (cancelled || mapRef.current !== map) return;
      const panel = palette.panel;
      const lineStrong = palette.lineStrong;
      const fg = palette.text;
      const accent = palette.accent;
      const hillshadeShadow = isDark
        ? MAP_PAINT.hillshadeShadow.dark
        : MAP_PAINT.hillshadeShadow.light;

      try {
        await ensureMapIcons(map);
        if (cancelled || mapRef.current !== map) return;

        if (!map.getSource(STATIONS_SOURCE)) {
          map.addSource(STATIONS_SOURCE, stationSourceSpec(geoJsonRef.current));
        }

        if (!map.getLayer(CLUSTERS_LAYER)) {
          map.addLayer({
            id: CLUSTERS_LAYER,
            type: "circle",
            source: STATIONS_SOURCE,
            filter: ["has", "point_count"],
            paint: {
              "circle-color": panel,
              "circle-stroke-color": lineStrong,
              "circle-stroke-width": 1,
              "circle-radius": [
                "step",
                ["get", "point_count"],
                13,
                5,
                17,
                15,
                21,
              ],
            },
          });
        }
        if (!map.getLayer(CLUSTER_COUNT_LAYER)) {
          map.addLayer({
            id: CLUSTER_COUNT_LAYER,
            type: "symbol",
            source: STATIONS_SOURCE,
            filter: ["has", "point_count"],
            layout: {
              "text-field": ["get", "point_count_abbreviated"],
              "text-font": ["Open Sans Regular"],
              "text-size": 11,
            },
            paint: { "text-color": fg },
          });
        }

        if (!map.getLayer(STATION_HALO_LAYER)) {
          map.addLayer({
            id: STATION_HALO_LAYER,
            type: "circle",
            source: STATIONS_SOURCE,
            filter: UNCLUSTERED_FILTER,
            paint: {
              /* A ring, not a filled disc: an opaque 28 px circle painted over
                 the basemap sliced city labels in half ("Mad|rid"). The wind
                 canvas already clears a 40 px hole around each station, so the
                 glyph keeps its contrast without hiding the map's own text. */
              "circle-color": "transparent",
              "circle-stroke-color": lineStrong,
              "circle-stroke-width": 1.5,
              "circle-radius": 13,
              "circle-translate": [0, -18],
            },
          });
        }
        if (!map.getLayer(STATION_SELECTED_LAYER)) {
          map.addLayer({
            id: STATION_SELECTED_LAYER,
            type: "circle",
            source: STATIONS_SOURCE,
            filter: ["==", ["get", "city"], selectedCityRef.current ?? ""],
            paint: {
              "circle-color": "transparent",
              "circle-stroke-color": accent,
              "circle-stroke-width": 2,
              "circle-radius": 17,
              "circle-translate": [0, -18],
            },
          });
        }
        if (!map.getLayer(STATION_POINTS_LAYER)) {
          map.addLayer({
            id: STATION_POINTS_LAYER,
            type: "symbol",
            source: STATIONS_SOURCE,
            filter: UNCLUSTERED_FILTER,
            layout: {
              "icon-image": [
                "concat",
                WEATHER_IMAGE_PREFIX,
                ["get", "weather_icon"],
              ],
              "icon-size": 0.42,
              "icon-allow-overlap": true,
              "icon-ignore-placement": true,
            },
            paint: {
              /* Sit above the basemap's anchor dot and its city label; at the
                 point itself the glyph covered the last letters of "Bilbao". */
              "icon-translate": [0, -18],
              "icon-color": rampStepExpression("temp", "temperature"),
              "icon-halo-color": fg,
              "icon-halo-width": 0.7,
            },
          });
        }

        /* UI-11: every overlay comes from the catalogue. They are inserted
           below the station layers so markers stay legible, and re-ordered in
           the stored bottom → top order. A failed source throws here but the
           catch keeps the basemap and the rest of the map alive; MapLibre also
           emits the per-source error the control shows inline. */
        const stationAnchor = map.getLayer(STATION_HALO_LAYER)
          ? STATION_HALO_LAYER
          : undefined;
        for (const { spec, pref } of orderedLayerPrefs(
          layerPrefs.layers,
          LAYER_CATALOG,
        )) {
          try {
            /* Buildings are extruded from the basemap's own vector tiles: no
               source of ours, and unavailable on the raster topo basemap. */
            if (spec.renderer === "buildings") {
              if (basemapRef.current === "topo") continue;
              const buildingLayer = layerSpecFor(spec, pref, hillshadeShadow, {
                color: accent,
                halo: fg,
                building: lineStrong,
              });
              if (!buildingLayer) continue;
              if (!map.getLayer(buildingLayer.id)) {
                map.addLayer(buildingLayer, stationAnchor);
              } else {
                map.setLayoutProperty(
                  buildingLayer.id,
                  "visibility",
                  pref.visible ? "visible" : "none",
                );
                map.setPaintProperty(
                  buildingLayer.id,
                  "fill-extrusion-opacity",
                  (buildingLayer.paint as Record<string, unknown>)[
                    "fill-extrusion-opacity"
                  ],
                );
                map.setLayerZoomRange(
                  buildingLayer.id,
                  spec.minzoom,
                  spec.maxzoom,
                );
              }
              map.moveLayer(buildingLayer.id, stationAnchor);
              continue;
            }
            /* The aircraft overlay is the one GeoJSON catalogue layer: its
               source carries the attribution and its data is pushed by the
               effect below as each poll lands. */
            if (spec.source.type === "geojson") {
              const sourceId = overlaySourceId(spec.id);
              if (!map.getSource(sourceId)) {
                map.addSource(
                  sourceId,
                  geojsonSourceSpec(spec, aircraftGeoJsonRef.current),
                );
              }
              const symbolLayer = layerSpecFor(spec, pref, hillshadeShadow, {
                color: accent,
                halo: fg,
              });
              if (!symbolLayer) continue;
              if (!map.getLayer(symbolLayer.id)) {
                map.addLayer(symbolLayer, stationAnchor);
              } else {
                map.setLayoutProperty(
                  symbolLayer.id,
                  "visibility",
                  pref.visible ? "visible" : "none",
                );
                map.setPaintProperty(
                  symbolLayer.id,
                  "icon-opacity",
                  pref.opacity,
                );
                map.setLayerZoomRange(
                  symbolLayer.id,
                  spec.minzoom,
                  spec.maxzoom,
                );
              }
              map.moveLayer(symbolLayer.id, stationAnchor);
              continue;
            }

            const source = sourceSpecFor(spec, radarUrl);
            if (!source) continue;
            const sourceId = overlaySourceId(spec.id);
            const layerId = overlayLayerId(spec.id);
            const existingSource = map.getSource(sourceId) as
              RasterTileSource | undefined;
            if (!existingSource) {
              map.addSource(sourceId, source);
            } else if (
              spec.source.tiles?.some((template) =>
                template.includes("{radar}"),
              ) &&
              source.tiles
            ) {
              existingSource.setTiles(source.tiles);
            }

            const layer = layerSpecFor(spec, pref, hillshadeShadow);
            if (!layer) continue;
            if (!map.getLayer(layerId)) {
              map.addLayer(layer, stationAnchor);
            } else {
              map.setLayoutProperty(
                layerId,
                "visibility",
                pref.visible ? "visible" : "none",
              );
              if (spec.renderer === "hillshade") {
                map.setPaintProperty(
                  layerId,
                  "hillshade-exaggeration",
                  pref.opacity,
                );
                map.setPaintProperty(
                  layerId,
                  "hillshade-shadow-color",
                  hillshadeShadow,
                );
              } else {
                map.setPaintProperty(
                  layerId,
                  "raster-opacity",
                  opacityExpression(spec, pref.opacity),
                );
              }
              map.setLayerZoomRange(layerId, spec.minzoom, spec.maxzoom);
            }
            map.moveLayer(layerId, stationAnchor);
          } catch {
            /* One malformed overlay is isolated on its own row; later layers
               in the same loop still get applied. */
            setLayerErrors((previous) =>
              previous[spec.id]
                ? previous
                : { ...previous, [spec.id]: "No se pudo cargar esta capa." },
            );
          }
        }
      } catch {
        /* A failed tile source must not take the basemap down. */
      }
    };

    /* style.load (not styledata) is what the minimal repro proved reliable here. */
    if (map.isStyleLoaded()) void apply();
    else map.once("style.load", apply);
    return () => {
      cancelled = true;
      map.off("style.load", apply);
    };
  }, [layerPrefs.layers, radarUrl, basemap, isDark, palette]);

  /* Station data arrives separately from the style, so push it when it changes. */
  useEffect(() => {
    const map = mapRef.current;
    const source = map?.getSource(STATIONS_SOURCE) as GeoJSONSource | undefined;
    if (source) source.setData(geoJson);
  }, [geoJson]);

  /* Each 60 s poll replaces the aircraft features in place; a style swap
     re-creates the source from `aircraftGeoJsonRef` above. */
  useEffect(() => {
    const map = mapRef.current;
    const source = map?.getSource(AIRCRAFT_SOURCE) as GeoJSONSource | undefined;
    if (source) source.setData(aircraftGeoJson);
  }, [aircraftGeoJson]);

  /* Selected-city emphasis layer (re-created on style swaps). */
  useEffect(() => {
    const map = mapRef.current;
    if (map?.getLayer(STATION_SELECTED_LAYER)) {
      map.setFilter(STATION_SELECTED_LAYER, [
        "==",
        ["get", "city"],
        selectedCity ?? "",
      ]);
    }
  }, [selectedCity, layerPrefs.layers, basemap]);

  useEffect(() => {
    const map = mapRef.current;
    if (!map || !selectedCity) return;
    const feature = geoJson.features.find(
      (candidate) => candidate.properties.city === selectedCity,
    );
    if (!feature) return;
    map.easeTo({
      center: feature.geometry.coordinates as [number, number],
      zoom: Math.max(map.getZoom(), 7),
      duration: motionDuration(700, effectiveMotion),
    });
  }, [selectedCity, geoJson, effectiveMotion]);

  /* Keep the popover pinned to its station while the map pans or zooms. The
     layer/preference state is never touched, so zoom and overlays survive. */
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !activeFeature) {
      setAnchor(null);
      return;
    }
    const update = () => {
      const projected = map.project(
        activeFeature.geometry.coordinates as [number, number],
      );
      setAnchor((previous) =>
        previous && previous.x === projected.x && previous.y === projected.y
          ? previous
          : { x: projected.x, y: projected.y },
      );
    };
    update();
    map.on("move", update);
    map.on("resize", update);
    return () => {
      map.off("move", update);
      map.off("resize", update);
    };
  }, [activeFeature]);

  /* A click outside the popover — another control or the page around the map —
     dismisses it. Clicks on the map itself are handled by `handleClick`, so a
     drag or the zoom pair never closes it by accident. */
  useEffect(() => {
    if (!activeCity) return;
    const onPointerDown = (event: PointerEvent) => {
      const target = event.target as Node | null;
      if (!target) return;
      if (popupRef.current?.contains(target)) return;
      if (containerRef.current?.contains(target)) return;
      setActiveCity(null);
    };
    document.addEventListener("pointerdown", onPointerDown);
    return () => document.removeEventListener("pointerdown", onPointerDown);
  }, [activeCity]);

  /* Focus moves into the popover (so its close button is the next Tab stop)
     and returns to whatever had focus when it closes. */
  const closePopup = useCallback(() => setActiveCity(null), []);
  useEffect(() => {
    if (!activeCity) return;
    const returnTo = document.activeElement as HTMLElement | null;
    popupRef.current?.focus();
    return () => returnTo?.focus?.();
  }, [activeCity]);

  /* Measure the popover, keep it inside the map box and flip it below the pin
     when there is no room above. One frame at opacity 0 avoids a jump. */
  const [popupBox, setPopupBox] = useState<{
    left: number;
    top: number;
  } | null>(null);
  useLayoutEffect(() => {
    const container = containerRef.current;
    const popup = popupRef.current;
    if (!activeFeature || !anchor || !container || !popup) {
      setPopupBox(null);
      return;
    }
    const width = popup.offsetWidth;
    const height = popup.offsetHeight;
    if (!width || !height) return;
    const boxWidth = container.clientWidth;
    const boxHeight = container.clientHeight;
    const left = clamp(
      anchor.x - width / 2,
      8,
      Math.max(8, boxWidth - width - 8),
    );
    let top = anchor.y - height - 14;
    if (top < 8) top = anchor.y + 16;
    top = clamp(top, 8, Math.max(8, boxHeight - height - 8));
    setPopupBox((previous) =>
      previous && previous.left === left && previous.top === top
        ? previous
        : { left, top },
    );
  }, [activeFeature, anchor, units]);

  /* Retrying a layer (toggle off/on) clears its stale inline error; MapLibre
     clears it itself as soon as the source reports loaded. */
  const changeLayer = (id: string, visible: boolean) => {
    setLayerErrors((previous) => {
      if (!previous[id]) return previous;
      const next = { ...previous };
      delete next[id];
      return next;
    });
    layerPrefs.setVisible(id, visible);
  };

  /* Re-evaluate the viewport on moveend: refetch at once once it is inside the
     10° budget, and report the out-of-range state as soon as it leaves it. The
     bbox is compared first, so panning inside the same window never re-hits
     OpenSky's budget. */
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !aircraftVisible) return;
    let lastBbox: string | null | undefined;
    const onMoveEnd = () => {
      const bbox = viewportBbox(map.getBounds());
      if (bbox === lastBbox) return;
      lastBbox = bbox;
      setAircraftRefresh((value) => value + 1);
    };
    map.on("moveend", onMoveEnd);
    return () => {
      map.off("moveend", onMoveEnd);
    };
  }, [aircraftVisible]);

  const unavailable: Record<string, string> =
    radar.status === "unavailable"
      ? { radar: "Radar no disponible ahora." }
      : {};

  const layerControlProps = {
    layers: layerPrefs.layers,
    onVisibleChange: changeLayer,
    onOpacityChange: layerPrefs.setOpacity,
    onMove: layerPrefs.move,
    onReorder: layerPrefs.reorder,
    basemap,
    onBasemapChange: setBasemap,
    units,
    unavailable,
    errors: layerErrors,
    aircraftStatus: aircraft.status,
    aircraftCount,
    onZoomToAircraft: zoomToAircraft,
  };

  return (
    <div
      ref={workspaceRef}
      data-layers-open="true"
      className={cn(
        /* v3 §3.1: the sidebar owns a track of its own; below xl the panel
           floats over the map, and below md it leaves the DOM flow entirely.
           The track variable is written by MapLayersPanel from refs. */
        "map-workspace relative grid h-full w-full min-w-0 grid-cols-1",
        "xl:grid-cols-[var(--map-layers-w,256px)_minmax(0,1fr)]",
        className,
      )}
    >
      <MapLayersPanel
        {...layerControlProps}
        workspaceRef={workspaceRef}
        scheduleResize={scheduleResize}
      />

      {/* The canvas column. Every overlay is positioned against it, so the
          sidebar track cannot shift a popup or the radar scrubber. */}
      <div className="map-viewport relative min-w-0 overflow-hidden">
        {/* MapLibre owns the canvas, so the container carries the name. A bare
            `aria-label` on a div is dropped by every screen reader; `region` is
            what makes the label real, and the station data itself lives in the
            table next to it. */}
        <div
          ref={containerRef}
          role="region"
          aria-label="Mapa de estaciones meteorológicas"
          className="relative h-full w-full bg-panel-2"
        />

        {/* UI-10: streamlets over the basemap, under the pins, zoom pair and
            every readout. The canvas never takes pointer events. */}
        <WindFieldCanvas
          map={mapInstance}
          stations={windStations}
          visible={windVisible}
          opacity={windOpacity}
          themeKey={isDark ? "dark" : "light"}
          className="z-0"
        />

        {/* Phone: the same content behind "Capas". */}
        <MobileMapLayers {...layerControlProps} map={mapInstance} />

        {aircraftTip ? (
          <div
            role="tooltip"
            className="pointer-events-none absolute z-10 rounded-[3px] border border-line bg-panel/95 px-2 py-1 text-[11px] leading-tight text-fg shadow-sm"
            style={{ left: aircraftTip.x + 12, top: aircraftTip.y + 12 }}
          >
            <div className="nums font-medium">
              {aircraftTip.properties.callsign ?? aircraftTip.properties.icao24}
            </div>
            {aircraftTip.properties.altitude_m !== null ? (
              <div className="nums text-fg-2">
                {Math.round(aircraftTip.properties.altitude_m)} m
              </div>
            ) : null}
            {aircraftTip.properties.velocity_ms !== null ? (
              <div className="nums text-fg-2">
                {Math.round(aircraftTip.properties.velocity_ms)} m/s
              </div>
            ) : null}
          </div>
        ) : null}

        {activeFeature ? (
          <StationPopup
            station={activeFeature.properties}
            units={units}
            style={popupBox ? { left: popupBox.left, top: popupBox.top } : null}
            containerRef={popupRef}
            onClose={closePopup}
            onOpenStation={onSelect}
          />
        ) : null}

        {radarVisible ? (
          <RadarControls
            frames={radar.frames}
            index={radar.index}
            onIndex={radar.setIndex}
            playing={radar.playing}
            onTogglePlay={radar.togglePlay}
            reducedMotion={radar.reducedMotion}
            className="absolute bottom-2 left-2 z-10 max-w-[calc(100%-1rem)]"
          />
        ) : null}
      </div>
    </div>
  );
}
