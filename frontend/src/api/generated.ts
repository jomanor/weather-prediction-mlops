/**
 * Generated from `backend/openapi.json` — do not edit.
 *
 * Regenerate: `python backend/scripts/dump_openapi.py && npm run gen:api`.
 * The committed snapshot and this file are checked in CI
 * (`.github/workflows/ci.yml` → contract-drift); a backend payload change
 * without both is a failed build.
 */

export interface paths {
    "/api/analytics/diurnal": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /**
         * Analytics Diurnal
         * @deprecated
         * @description All canonical cities x local hour 0..23 mean temperature.
         */
        get: operations["analytics_diurnal_api_analytics_diurnal_get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/analytics/wind-rose": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /**
         * Analytics Wind Rose
         * @deprecated
         * @description 16-sector wind rose, count and mean speed in km/h.
         */
        get: operations["analytics_wind_rose_api_analytics_wind_rose_get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/benchmark": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /**
         * Benchmark Summary
         * @deprecated
         */
        get: operations["benchmark_summary_api_benchmark_get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/benchmark/{city}": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /**
         * Benchmark For City
         * @deprecated
         */
        get: operations["benchmark_for_city_api_benchmark__city__get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/cities": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /**
         * List Cities
         * @deprecated
         */
        get: operations["list_cities_api_cities_get"];
        put?: never;
        /**
         * Create City
         * @deprecated
         */
        post: operations["create_city_api_cities_post"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/cities/{name}": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        post?: never;
        /**
         * Delete City
         * @deprecated
         */
        delete: operations["delete_city_api_cities__name__delete"];
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/geo/search": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /**
         * Geo Search
         * @deprecated
         */
        get: operations["geo_search_api_geo_search_get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/health": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /**
         * Health
         * @deprecated
         * @description Liveness: never touches Mongo, so a transient blip cannot kill the instance.
         */
        get: operations["health_api_health_get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/health/ready": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /**
         * Ready
         * @deprecated
         * @description Readiness: ping Mongo within a tight budget; 503 when it does not answer.
         */
        get: operations["ready_api_health_ready_get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/map/aircraft": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /**
         * Map Aircraft
         * @deprecated
         * @description Live aircraft over the viewport, proxied from OpenSky Network.
         *
         *     OpenSky's anonymous budget is **400 credits/day** with a state-vector
         *     resolution of **10 seconds**; a ``/states/all`` call spends several of those
         *     credits. The bbox is rounded to one decimal and cached for
         *     ``AIR_TRAFFIC_TTL_SECONDS`` (60 s) per process, so repeated polling of the
         *     same view is free. A cache hit never touches the network.
         *
         *     A viewport wider than 10° on either axis is rejected with 400
         *     (``bbox_too_large``) instead of paying for a continental query. Upstream
         *     429/5xx/timeout/invalid payloads become a machine-readable 503
         *     (``air_traffic_unavailable``); the handler never lets an OpenSky exception
         *     escape.
         */
        get: operations["map_aircraft_api_map_aircraft_get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/map/stations": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /**
         * Map Stations
         * @deprecated
         * @description Latest observation per city, joined against station coordinates.
         */
        get: operations["map_stations_api_map_stations_get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/metrics": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /**
         * Metrics
         * @deprecated
         * @description Totals, per-route percentiles and the p95 SLO verdict for this process.
         *
         *     ``routes`` is keyed by ``(method, route template)`` — the template the app
         *     declares, never the served path — with an unmatched request (404 before
         *     routing) in ``<unmatched>``. The method column is normalized to
         *     GET/HEAD/POST/PUT/PATCH/DELETE/OPTIONS; any other token is ``<other>``, and
         *     the table is capped at ``MAX_ROUTES`` entries in total, with everything past
         *     the cap folded into one ``(<other>, <other>)`` row. Query strings, city
         *     names, request ids and client-supplied method text are never recorded, so
         *     the payload is safe to serve publicly. ``error_count`` counts 5xx only.
         *
         *     Percentiles are **bucket upper bounds** (no interpolation): 5/10/25/50/100/
         *     250/500/1000/2500/5000/10000 ms, so a 30 ms request is reported as 50 ms and
         *     the estimate is never below the true value. One above 10 000 ms reports the
         *     largest duration seen on that route.
         *
         *     ``/metrics`` is counted like every other route; the request reading this
         *     payload is counted once its own response is complete, so it shows up from
         *     the next call on. The response is ``Cache-Control: no-store``.
         *
         *     ``database.indexes`` is the one non-counter key: ``app.state.index_status``
         *     (see ``main._prepare_database``) as ``{"ok": bool|null, "error": str|null}``,
         *     ``null`` while the background index task has not run. It is reported here and
         *     not in ``/health/ready`` on purpose: a missing index slows reads down, it does
         *     not make the instance unable to serve, and readiness failure would have Render
         *     restart a working process.
         */
        get: operations["metrics_api_metrics_get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/models": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /**
         * List Models
         * @deprecated
         * @description Registry listing; ``?slim=1`` is the list view's payload.
         *
         *     ``slim`` drops the slice arrays (84 % of the full listing at 75 artefacts)
         *     and keeps ``drift_psi_max``, which is every fact the registry table draws.
         *     The two shapes are cached under separate keys so a slim request can never
         *     serve a document that lost its slices to a caller that asked for them.
         */
        get: operations["list_models_api_models_get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/predictions/latest": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /**
         * Latest Predictions
         * @deprecated
         */
        get: operations["latest_predictions_api_predictions_latest_get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/predictions/{city}": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /**
         * Predictions For City
         * @deprecated
         */
        get: operations["predictions_for_city_api_predictions__city__get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/analytics/diurnal": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /**
         * Analytics Diurnal
         * @description All canonical cities x local hour 0..23 mean temperature.
         */
        get: operations["analytics_diurnal_api_v1_analytics_diurnal_get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/analytics/wind-rose": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /**
         * Analytics Wind Rose
         * @description 16-sector wind rose, count and mean speed in km/h.
         */
        get: operations["analytics_wind_rose_api_v1_analytics_wind_rose_get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/benchmark": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /** Benchmark Summary */
        get: operations["benchmark_summary_api_v1_benchmark_get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/benchmark/{city}": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /** Benchmark For City */
        get: operations["benchmark_for_city_api_v1_benchmark__city__get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/cities": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /** List Cities */
        get: operations["list_cities_api_v1_cities_get"];
        put?: never;
        /** Create City */
        post: operations["create_city_api_v1_cities_post"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/cities/{name}": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        post?: never;
        /** Delete City */
        delete: operations["delete_city_api_v1_cities__name__delete"];
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/geo/search": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /** Geo Search */
        get: operations["geo_search_api_v1_geo_search_get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/health": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /**
         * Health
         * @description Liveness: never touches Mongo, so a transient blip cannot kill the instance.
         */
        get: operations["health_api_v1_health_get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/health/ready": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /**
         * Ready
         * @description Readiness: ping Mongo within a tight budget; 503 when it does not answer.
         */
        get: operations["ready_api_v1_health_ready_get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/map/aircraft": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /**
         * Map Aircraft
         * @description Live aircraft over the viewport, proxied from OpenSky Network.
         *
         *     OpenSky's anonymous budget is **400 credits/day** with a state-vector
         *     resolution of **10 seconds**; a ``/states/all`` call spends several of those
         *     credits. The bbox is rounded to one decimal and cached for
         *     ``AIR_TRAFFIC_TTL_SECONDS`` (60 s) per process, so repeated polling of the
         *     same view is free. A cache hit never touches the network.
         *
         *     A viewport wider than 10° on either axis is rejected with 400
         *     (``bbox_too_large``) instead of paying for a continental query. Upstream
         *     429/5xx/timeout/invalid payloads become a machine-readable 503
         *     (``air_traffic_unavailable``); the handler never lets an OpenSky exception
         *     escape.
         */
        get: operations["map_aircraft_api_v1_map_aircraft_get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/map/stations": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /**
         * Map Stations
         * @description Latest observation per city, joined against station coordinates.
         */
        get: operations["map_stations_api_v1_map_stations_get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/metrics": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /**
         * Metrics
         * @description Totals, per-route percentiles and the p95 SLO verdict for this process.
         *
         *     ``routes`` is keyed by ``(method, route template)`` — the template the app
         *     declares, never the served path — with an unmatched request (404 before
         *     routing) in ``<unmatched>``. The method column is normalized to
         *     GET/HEAD/POST/PUT/PATCH/DELETE/OPTIONS; any other token is ``<other>``, and
         *     the table is capped at ``MAX_ROUTES`` entries in total, with everything past
         *     the cap folded into one ``(<other>, <other>)`` row. Query strings, city
         *     names, request ids and client-supplied method text are never recorded, so
         *     the payload is safe to serve publicly. ``error_count`` counts 5xx only.
         *
         *     Percentiles are **bucket upper bounds** (no interpolation): 5/10/25/50/100/
         *     250/500/1000/2500/5000/10000 ms, so a 30 ms request is reported as 50 ms and
         *     the estimate is never below the true value. One above 10 000 ms reports the
         *     largest duration seen on that route.
         *
         *     ``/metrics`` is counted like every other route; the request reading this
         *     payload is counted once its own response is complete, so it shows up from
         *     the next call on. The response is ``Cache-Control: no-store``.
         *
         *     ``database.indexes`` is the one non-counter key: ``app.state.index_status``
         *     (see ``main._prepare_database``) as ``{"ok": bool|null, "error": str|null}``,
         *     ``null`` while the background index task has not run. It is reported here and
         *     not in ``/health/ready`` on purpose: a missing index slows reads down, it does
         *     not make the instance unable to serve, and readiness failure would have Render
         *     restart a working process.
         */
        get: operations["metrics_api_v1_metrics_get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/models": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /**
         * List Models
         * @description Registry listing; ``?slim=1`` is the list view's payload.
         *
         *     ``slim`` drops the slice arrays (84 % of the full listing at 75 artefacts)
         *     and keeps ``drift_psi_max``, which is every fact the registry table draws.
         *     The two shapes are cached under separate keys so a slim request can never
         *     serve a document that lost its slices to a caller that asked for them.
         */
        get: operations["list_models_api_v1_models_get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/predictions/latest": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /** Latest Predictions */
        get: operations["latest_predictions_api_v1_predictions_latest_get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/predictions/{city}": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /** Predictions For City */
        get: operations["predictions_for_city_api_v1_predictions__city__get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/weather/current": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /** Current Weather */
        get: operations["current_weather_api_v1_weather_current_get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/weather/current/{city}": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /** Current Weather For City */
        get: operations["current_weather_for_city_api_v1_weather_current__city__get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/weather/history/{city}": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /** Weather History */
        get: operations["weather_history_api_v1_weather_history__city__get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/weather/quality": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /**
         * Weather Quality
         * @description Per-city completeness/gap/null/age meter over ``weather_features``.
         *
         *     Cached with the shared helper so it gets an ETag and ``Cache-Control`` like
         *     every other read route; the window is part of the cache key.
         */
        get: operations["weather_quality_api_v1_weather_quality_get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/weather/series": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /**
         * Weather Series
         * @description One bulk query for up to 15 cities; one compact series per city.
         */
        get: operations["weather_series_api_v1_weather_series_get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/weather/current": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /**
         * Current Weather
         * @deprecated
         */
        get: operations["current_weather_api_weather_current_get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/weather/current/{city}": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /**
         * Current Weather For City
         * @deprecated
         */
        get: operations["current_weather_for_city_api_weather_current__city__get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/weather/history/{city}": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /**
         * Weather History
         * @deprecated
         */
        get: operations["weather_history_api_weather_history__city__get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/weather/quality": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /**
         * Weather Quality
         * @deprecated
         * @description Per-city completeness/gap/null/age meter over ``weather_features``.
         *
         *     Cached with the shared helper so it gets an ETag and ``Cache-Control`` like
         *     every other read route; the window is part of the cache key.
         */
        get: operations["weather_quality_api_weather_quality_get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/weather/series": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /**
         * Weather Series
         * @deprecated
         * @description One bulk query for up to 15 cities; one compact series per city.
         */
        get: operations["weather_series_api_weather_series_get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
}
export type webhooks = Record<string, never>;
export interface components {
    schemas: {
        /** AemetStatus */
        AemetStatus: {
            /** Available */
            available: boolean;
            /** Error */
            error?: string | null;
            /** Issued At */
            issued_at?: string | null;
        };
        /**
         * Aircraft
         * @description One OpenSky state vector, reduced to what the overlay draws.
         */
        Aircraft: {
            /** Altitude M */
            altitude_m?: number | null;
            /** Callsign */
            callsign?: string | null;
            /** Heading */
            heading?: number | null;
            /** Icao24 */
            icao24: string;
            /** Lat */
            lat: number;
            /** Lon */
            lon: number;
            /** On Ground */
            on_ground: boolean;
            /** Velocity Ms */
            velocity_ms?: number | null;
        };
        /**
         * AircraftCollection
         * @description ``GET /api/map/aircraft``: a snapshot for one viewport, nearest first.
         */
        AircraftCollection: {
            /** Aircraft */
            aircraft: components["schemas"]["Aircraft"][];
            /**
             * Source
             * @default opensky
             * @constant
             */
            source: "opensky";
            /**
             * Updated At
             * Format: date-time
             */
            updated_at: string;
        };
        /** BenchmarkResponse */
        BenchmarkResponse: {
            aemet: components["schemas"]["AemetStatus"];
            /** City */
            city: string;
            /**
             * Generated At
             * Format: date-time
             */
            generated_at: string;
            /** Hours */
            hours: number;
            metrics: components["schemas"]["MetricsPair"];
            /** Series */
            series: components["schemas"]["SeriesPoint"][];
        };
        /** BenchmarkSummary */
        BenchmarkSummary: {
            /** Aemet Configured */
            aemet_configured: boolean;
            /** Cities */
            cities: components["schemas"]["CityBenchmark"][];
            /**
             * Generated At
             * Format: date-time
             */
            generated_at: string;
        };
        /**
         * City
         * @description A station in the registry; the POST body uses the same shape.
         * @example {
         *       "country": "ES",
         *       "latitude": 40.4168,
         *       "longitude": -3.7038,
         *       "name": "Madrid"
         *     }
         */
        City: {
            /**
             * Country
             * @description ISO 3166-1 alpha-2 code, normalised upper-case
             */
            country: string;
            /** Latitude */
            latitude: number;
            /** Longitude */
            longitude: number;
            /** Name */
            name: string;
        };
        /** CityBenchmark */
        CityBenchmark: {
            aemet: components["schemas"]["Metrics"];
            /** City */
            city: string;
            model: components["schemas"]["Metrics"];
            /** N */
            n: number;
        };
        /**
         * CityQuality
         * @description One city's data-quality meter over the requested window.
         */
        CityQuality: {
            /** Age Hours */
            age_hours?: number | null;
            /** City */
            city: string;
            /** Completeness */
            completeness: number;
            /** Expected Hours */
            expected_hours: number;
            /** Last Observed At */
            last_observed_at?: string | null;
            /** Max Gap Hours */
            max_gap_hours?: number | null;
            /** Null Rate */
            null_rate?: number | null;
            /** Observed Hours */
            observed_hours: number;
            /**
             * Status
             * @enum {string}
             */
            status: "ok" | "warn" | "bad";
        };
        /**
         * CitySeries
         * @description One city's compact series inside a bulk response.
         */
        CitySeries: {
            /** City */
            city: string;
            /** Count */
            count: number;
            /** Latest Timestamp */
            latest_timestamp?: string | null;
            /** Points */
            points: components["schemas"]["CurrentWeather"][];
        };
        /**
         * CurrentWeather
         * @description A single Open-Meteo observation. Nullable fields are always present.
         * @example {
         *       "apparent_temperature": 21,
         *       "city": "Madrid",
         *       "cloud_cover": 40,
         *       "humidity": 61,
         *       "is_day": 1,
         *       "latitude": 40.4168,
         *       "longitude": -3.7038,
         *       "observed_at": "2026-09-23T14:00:00Z",
         *       "precipitation": 0,
         *       "pressure": 1014.2,
         *       "temperature": 21.4,
         *       "weather_code": 2,
         *       "wind_direction": 220,
         *       "wind_speed": 11.3
         *     }
         */
        CurrentWeather: {
            /** Apparent Temperature */
            apparent_temperature?: number | null;
            /** City */
            city: string;
            /** Cloud Cover */
            cloud_cover?: number | null;
            /** Humidity */
            humidity?: number | null;
            /** Is Day */
            is_day?: number | null;
            /** Latitude */
            latitude?: number | null;
            /** Longitude */
            longitude?: number | null;
            /**
             * Observed At
             * Format: date-time
             */
            observed_at: string;
            /** Precipitation */
            precipitation?: number | null;
            /** Pressure */
            pressure?: number | null;
            /** Temperature */
            temperature?: number | null;
            /** Weather Code */
            weather_code?: number | null;
            /** Wind Direction */
            wind_direction?: number | null;
            /** Wind Speed */
            wind_speed?: number | null;
        };
        /** CurrentWeatherList */
        CurrentWeatherList: {
            /** Count */
            count: number;
            /** Stations */
            stations: components["schemas"]["CurrentWeather"][];
        };
        /** DiurnalCell */
        DiurnalCell: {
            /** City */
            city: string;
            /** Hour */
            hour: number;
            /**
             * N
             * @default 0
             */
            n: number;
            /** Tmean */
            tmean?: number | null;
        };
        /** DiurnalResponse */
        DiurnalResponse: {
            /** Cells */
            cells: components["schemas"]["DiurnalCell"][];
            /** Days */
            days: number;
            /**
             * Generated At
             * Format: date-time
             */
            generated_at: string;
        };
        /**
         * GeoResult
         * @description One place returned by the Open-Meteo geocoding proxy.
         */
        GeoResult: {
            /** Admin1 */
            admin1?: string | null;
            /** Country */
            country?: string | null;
            /** Latitude */
            latitude: number;
            /** Longitude */
            longitude: number;
            /** Name */
            name: string;
        };
        /** GeoSearchResponse */
        GeoSearchResponse: {
            /** Results */
            results: components["schemas"]["GeoResult"][];
        };
        /** HTTPValidationError */
        HTTPValidationError: {
            /** Detail */
            detail?: components["schemas"]["ValidationError"][];
        };
        /**
         * HealthResponse
         * @example {
         *       "service": "weather-api",
         *       "status": "ok",
         *       "time": "2026-09-23T14:00:00Z",
         *       "version": "2.0.0"
         *     }
         */
        HealthResponse: {
            /** Service */
            service: string;
            /** Status */
            status: string;
            /**
             * Time
             * Format: date-time
             */
            time: string;
            /** Version */
            version: string;
        };
        /** HistoryResponse */
        HistoryResponse: {
            /** City */
            city: string;
            /** Count */
            count: number;
            /** Hours */
            hours: number;
            /** Points */
            points: components["schemas"]["CurrentWeather"][];
        };
        /** LatestPredictionsResponse */
        LatestPredictionsResponse: {
            /** Count */
            count: number;
            /** Generated At */
            generated_at?: string | null;
            /** Predictions */
            predictions: components["schemas"]["Prediction"][];
        };
        /** Metrics */
        Metrics: {
            /** Bias */
            bias?: number | null;
            /** Mae */
            mae?: number | null;
            /**
             * N
             * @default 0
             */
            n: number;
            /** Rmse */
            rmse?: number | null;
        };
        /** MetricsPair */
        MetricsPair: {
            aemet: components["schemas"]["Metrics"];
            model: components["schemas"]["Metrics"];
        };
        /**
         * ModelDiagnostics
         * @description Temporal-test-split slice diagnostics + train→test drift PSI (Batch 4).
         *
         *     Additive: ``model_registry`` documents written before Batch 4 have no
         *     ``diagnostics`` key, and the mapping keeps them ``None`` rather than
         *     inventing empty slices.
         */
        ModelDiagnostics: {
            /** By City */
            by_city?: components["schemas"]["SliceMetric"][];
            /** By Hour Of Day */
            by_hour_of_day?: components["schemas"]["SliceMetric"][];
            /** By Rain Bucket */
            by_rain_bucket?: components["schemas"]["SliceMetric"][];
            /** Drift Psi */
            drift_psi?: {
                [key: string]: number | null;
            };
        };
        /**
         * ModelInfo
         * @example {
         *       "commit": "GITHUB_SHA or \"unknown\"",
         *       "created_at": "2026-09-23T02:00:00Z",
         *       "horizon_hours": 1,
         *       "interval": {
         *         "level": 0.8,
         *         "lower_offset": -1.9,
         *         "upper_offset": 2.1
         *       },
         *       "metrics": {
         *         "mae": 1.12,
         *         "r2": 0.91,
         *         "rmse": 1.44
         *       },
         *       "name": "temp_prediction_1h_GradientBoostedTrees",
         *       "split": {
         *         "kind": "temporal",
         *         "test_start": "2026-09-19T00:00:00Z",
         *         "train_end": "2026-09-16T00:00:00Z",
         *         "val_end": "2026-09-19T00:00:00Z"
         *       },
         *       "stage": "production",
         *       "target": "temperature",
         *       "version": "20260923_020000"
         *     }
         */
        ModelInfo: {
            /** Commit */
            commit?: string | null;
            /** Created At */
            created_at?: string | null;
            diagnostics?: components["schemas"]["ModelDiagnostics"] | null;
            /** Drift Psi Max */
            drift_psi_max?: number | null;
            /** Horizon Hours */
            horizon_hours?: number | null;
            /** Interval */
            interval?: {
                [key: string]: unknown;
            } | null;
            metrics?: components["schemas"]["ModelMetrics"] | null;
            /** Name */
            name: string;
            /** Split */
            split?: {
                [key: string]: unknown;
            } | null;
            /** Stage */
            stage?: string | null;
            /** Target */
            target?: string | null;
            /** Version */
            version?: string | null;
        };
        /** ModelMetrics */
        ModelMetrics: {
            /** Auc Pr */
            auc_pr?: number | null;
            /** Auc Roc */
            auc_roc?: number | null;
            /** Brier */
            brier?: number | null;
            /** Climatology Rmse */
            climatology_rmse?: number | null;
            /** Coverage */
            coverage?: number | null;
            /** Mae */
            mae?: number | null;
            /** Persistence Brier */
            persistence_brier?: number | null;
            /** Persistence Rmse */
            persistence_rmse?: number | null;
            /** Prevalence */
            prevalence?: number | null;
            /** R2 */
            r2?: number | null;
            /** Rmse */
            rmse?: number | null;
            /** Skill Reference */
            skill_reference?: string | null;
            /** Skill Score */
            skill_score?: number | null;
        };
        /** ModelsResponse */
        ModelsResponse: {
            /** Count */
            count: number;
            /** Models */
            models: components["schemas"]["ModelInfo"][];
        };
        /**
         * Prediction
         * @example {
         *       "city": "Madrid",
         *       "horizon_hours": 1,
         *       "interval_level": 0.8,
         *       "observed_temperature": 24.1,
         *       "predicted_rain": 0,
         *       "predicted_temperature": 23.6,
         *       "prediction_timestamp": "2026-09-23T14:00:00Z",
         *       "rain_model_name": "rain_prediction_1h_GradientBoostedTrees",
         *       "rain_model_version": "20260923_020000",
         *       "source_age_hours": 1,
         *       "source_timestamp": "2026-09-23T13:00:00Z",
         *       "stale": false,
         *       "temp_lower": 21.7,
         *       "temp_model_name": "temp_prediction_1h_GradientBoostedTrees",
         *       "temp_model_version": "20260923_020000",
         *       "temp_upper": 25.7
         *     }
         */
        Prediction: {
            /** City */
            city: string;
            /** Horizon Hours */
            horizon_hours: number;
            /** Interval Level */
            interval_level?: number | null;
            /** Observed Temperature */
            observed_temperature?: number | null;
            /** Predicted Rain */
            predicted_rain?: number | null;
            /** Predicted Temperature */
            predicted_temperature?: number | null;
            /**
             * Prediction Timestamp
             * Format: date-time
             */
            prediction_timestamp: string;
            /** Rain Model Name */
            rain_model_name?: string | null;
            /** Rain Model Version */
            rain_model_version?: string | null;
            /** Source Age Hours */
            source_age_hours?: number | null;
            /**
             * Source Timestamp
             * Format: date-time
             */
            source_timestamp: string;
            /**
             * Stale
             * @default false
             */
            stale: boolean;
            /** Temp Lower */
            temp_lower?: number | null;
            /** Temp Model Name */
            temp_model_name?: string | null;
            /** Temp Model Version */
            temp_model_version?: string | null;
            /** Temp Upper */
            temp_upper?: number | null;
        };
        /** SeriesPoint */
        SeriesPoint: {
            /** Aemet */
            aemet?: number | null;
            /** Model */
            model?: number | null;
            /** Observed */
            observed?: number | null;
            /** Residual Aemet */
            residual_aemet?: number | null;
            /** Residual Model */
            residual_model?: number | null;
            /**
             * Timestamp
             * Format: date-time
             */
            timestamp: string;
        };
        /** SeriesResponse */
        SeriesResponse: {
            /** Cities */
            cities: components["schemas"]["CitySeries"][];
            /** Count */
            count: number;
            /** Hours */
            hours: number;
        };
        /**
         * SliceMetric
         * @description Error metric for one diagnostic slice (Batch 4, Contract 3).
         *
         *     Temperature slices fill ``rmse``/``mae``/``bias``; rain slices fill
         *     ``brier``. A slice with no rows is emitted with ``n: 0`` and nulls.
         */
        SliceMetric: {
            /** Bias */
            bias?: number | null;
            /** Brier */
            brier?: number | null;
            /** Label */
            label: string;
            /** Mae */
            mae?: number | null;
            /**
             * N
             * @default 0
             */
            n: number;
            /** Rmse */
            rmse?: number | null;
        };
        /** StationCollection */
        StationCollection: {
            /** Features */
            features: components["schemas"]["StationFeature"][];
            /**
             * Type
             * @default FeatureCollection
             * @constant
             */
            type: "FeatureCollection";
        };
        /** StationFeature */
        StationFeature: {
            geometry: components["schemas"]["StationPoint"];
            properties: components["schemas"]["StationProperties"];
            /**
             * Type
             * @default Feature
             * @constant
             */
            type: "Feature";
        };
        /**
         * StationPoint
         * @example {
         *       "coordinates": [
         *         -3.7038,
         *         40.4168
         *       ],
         *       "type": "Point"
         *     }
         */
        StationPoint: {
            /** Coordinates */
            coordinates: number[];
            /**
             * Type
             * @default Point
             * @constant
             */
            type: "Point";
        };
        /** StationProperties */
        StationProperties: {
            /** Apparent Temperature */
            apparent_temperature?: number | null;
            /** City */
            city: string;
            /** Is Day */
            is_day?: number | null;
            /**
             * Observed At
             * Format: date-time
             */
            observed_at: string;
            /** Precipitation */
            precipitation?: number | null;
            /** Relative Humidity */
            relative_humidity?: number | null;
            /** Temperature */
            temperature?: number | null;
            /** Weather Code */
            weather_code?: number | null;
            /** Wind Direction */
            wind_direction?: number | null;
            /** Wind Speed */
            wind_speed?: number | null;
        };
        /** ValidationError */
        ValidationError: {
            /** Context */
            ctx?: Record<string, never>;
            /** Input */
            input?: unknown;
            /** Location */
            loc: (string | number)[];
            /** Message */
            msg: string;
            /** Error Type */
            type: string;
        };
        /**
         * WeatherQuality
         * @example {
         *       "cities": [
         *         {
         *           "age_hours": 1,
         *           "city": "Madrid",
         *           "completeness": 0.982,
         *           "expected_hours": 168,
         *           "last_observed_at": "2026-09-25T11:00:00Z",
         *           "max_gap_hours": 3,
         *           "null_rate": 0.012,
         *           "observed_hours": 165,
         *           "status": "ok"
         *         }
         *       ],
         *       "days": 7,
         *       "generated_at": "2026-09-25T12:00:00Z"
         *     }
         */
        WeatherQuality: {
            /** Cities */
            cities: components["schemas"]["CityQuality"][];
            /** Days */
            days: number;
            /**
             * Generated At
             * Format: date-time
             */
            generated_at: string;
        };
        /** WindRoseResponse */
        WindRoseResponse: {
            /** City */
            city: string;
            /** Days */
            days: number;
            /**
             * Generated At
             * Format: date-time
             */
            generated_at: string;
            /** Sectors */
            sectors: components["schemas"]["WindSector"][];
        };
        /** WindSector */
        WindSector: {
            /**
             * Count
             * @default 0
             */
            count: number;
            /** Mean Speed */
            mean_speed?: number | null;
            /** Sector */
            sector: number;
        };
    };
    responses: never;
    parameters: never;
    requestBodies: never;
    headers: never;
    pathItems: never;
}
export type $defs = Record<string, never>;
export interface operations {
    analytics_diurnal_api_analytics_diurnal_get: {
        parameters: {
            query?: {
                /** @description Lookback window in days (7-365) */
                days?: number;
            };
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["DiurnalResponse"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    analytics_wind_rose_api_analytics_wind_rose_get: {
        parameters: {
            query: {
                /** @description City name */
                city: string;
                /** @description Lookback window in days (7-365) */
                days?: number;
            };
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["WindRoseResponse"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    benchmark_summary_api_benchmark_get: {
        parameters: {
            query?: {
                /** @description Hours to compare (max 168) */
                hours?: number;
            };
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["BenchmarkSummary"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    benchmark_for_city_api_benchmark__city__get: {
        parameters: {
            query?: {
                /** @description Hours to compare (max 168) */
                hours?: number;
            };
            header?: never;
            path: {
                city: string;
            };
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["BenchmarkResponse"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    list_cities_api_cities_get: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["City"][];
                };
            };
        };
    };
    create_city_api_cities_post: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody: {
            content: {
                "application/json": components["schemas"]["City"];
            };
        };
        responses: {
            /** @description Successful Response */
            201: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["City"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    delete_city_api_cities__name__delete: {
        parameters: {
            query?: {
                /** @description ISO 3166-1 alpha-2 code; required when the name is shared */
                country?: string | null;
            };
            header?: never;
            path: {
                name: string;
            };
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            204: {
                headers: {
                    [name: string]: unknown;
                };
                content?: never;
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    geo_search_api_geo_search_get: {
        parameters: {
            query?: {
                /** @description Place name to geocode */
                q?: string | null;
            };
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["GeoSearchResponse"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    health_api_health_get: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HealthResponse"];
                };
            };
        };
    };
    ready_api_health_ready_get: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": unknown;
                };
            };
        };
    };
    map_aircraft_api_map_aircraft_get: {
        parameters: {
            query: {
                /** @description Viewport as minLon,minLat,maxLon,maxLat (at most 10° on each axis). */
                bbox: string;
            };
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["AircraftCollection"];
                };
            };
            /** @description Malformed or too-wide bbox */
            400: {
                headers: {
                    [name: string]: unknown;
                };
                content?: never;
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
            /** @description OpenSky unavailable or the overlay is disabled */
            503: {
                headers: {
                    [name: string]: unknown;
                };
                content?: never;
            };
        };
    };
    map_stations_api_map_stations_get: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["StationCollection"];
                };
            };
        };
    };
    metrics_api_metrics_get: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": unknown;
                };
            };
        };
    };
    list_models_api_models_get: {
        parameters: {
            query?: {
                /** @description Omit the per-slice diagnostics block; keep its maximum drift PSI. */
                slim?: boolean;
            };
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ModelsResponse"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    latest_predictions_api_predictions_latest_get: {
        parameters: {
            query?: {
                /** @description Filter by forecast horizon (hours) */
                horizon?: number | null;
            };
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["LatestPredictionsResponse"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    predictions_for_city_api_predictions__city__get: {
        parameters: {
            query?: {
                /** @description Maximum number of records */
                limit?: number;
                /** @description Filter by forecast horizon (hours) */
                horizon?: number | null;
            };
            header?: never;
            path: {
                city: string;
            };
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["Prediction"][];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    analytics_diurnal_api_v1_analytics_diurnal_get: {
        parameters: {
            query?: {
                /** @description Lookback window in days (7-365) */
                days?: number;
            };
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["DiurnalResponse"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    analytics_wind_rose_api_v1_analytics_wind_rose_get: {
        parameters: {
            query: {
                /** @description City name */
                city: string;
                /** @description Lookback window in days (7-365) */
                days?: number;
            };
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["WindRoseResponse"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    benchmark_summary_api_v1_benchmark_get: {
        parameters: {
            query?: {
                /** @description Hours to compare (max 168) */
                hours?: number;
            };
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["BenchmarkSummary"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    benchmark_for_city_api_v1_benchmark__city__get: {
        parameters: {
            query?: {
                /** @description Hours to compare (max 168) */
                hours?: number;
            };
            header?: never;
            path: {
                city: string;
            };
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["BenchmarkResponse"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    list_cities_api_v1_cities_get: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["City"][];
                };
            };
        };
    };
    create_city_api_v1_cities_post: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody: {
            content: {
                "application/json": components["schemas"]["City"];
            };
        };
        responses: {
            /** @description Successful Response */
            201: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["City"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    delete_city_api_v1_cities__name__delete: {
        parameters: {
            query?: {
                /** @description ISO 3166-1 alpha-2 code; required when the name is shared */
                country?: string | null;
            };
            header?: never;
            path: {
                name: string;
            };
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            204: {
                headers: {
                    [name: string]: unknown;
                };
                content?: never;
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    geo_search_api_v1_geo_search_get: {
        parameters: {
            query?: {
                /** @description Place name to geocode */
                q?: string | null;
            };
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["GeoSearchResponse"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    health_api_v1_health_get: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HealthResponse"];
                };
            };
        };
    };
    ready_api_v1_health_ready_get: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": unknown;
                };
            };
        };
    };
    map_aircraft_api_v1_map_aircraft_get: {
        parameters: {
            query: {
                /** @description Viewport as minLon,minLat,maxLon,maxLat (at most 10° on each axis). */
                bbox: string;
            };
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["AircraftCollection"];
                };
            };
            /** @description Malformed or too-wide bbox */
            400: {
                headers: {
                    [name: string]: unknown;
                };
                content?: never;
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
            /** @description OpenSky unavailable or the overlay is disabled */
            503: {
                headers: {
                    [name: string]: unknown;
                };
                content?: never;
            };
        };
    };
    map_stations_api_v1_map_stations_get: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["StationCollection"];
                };
            };
        };
    };
    metrics_api_v1_metrics_get: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": unknown;
                };
            };
        };
    };
    list_models_api_v1_models_get: {
        parameters: {
            query?: {
                /** @description Omit the per-slice diagnostics block; keep its maximum drift PSI. */
                slim?: boolean;
            };
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ModelsResponse"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    latest_predictions_api_v1_predictions_latest_get: {
        parameters: {
            query?: {
                /** @description Filter by forecast horizon (hours) */
                horizon?: number | null;
            };
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["LatestPredictionsResponse"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    predictions_for_city_api_v1_predictions__city__get: {
        parameters: {
            query?: {
                /** @description Maximum number of records */
                limit?: number;
                /** @description Filter by forecast horizon (hours) */
                horizon?: number | null;
            };
            header?: never;
            path: {
                city: string;
            };
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["Prediction"][];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    current_weather_api_v1_weather_current_get: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["CurrentWeatherList"];
                };
            };
        };
    };
    current_weather_for_city_api_v1_weather_current__city__get: {
        parameters: {
            query?: never;
            header?: never;
            path: {
                city: string;
            };
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["CurrentWeather"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    weather_history_api_v1_weather_history__city__get: {
        parameters: {
            query?: {
                /** @description Hours of data (max 168 = 1 week) */
                hours?: number;
                /** @description Maximum number of records */
                limit?: number;
            };
            header?: never;
            path: {
                city: string;
            };
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HistoryResponse"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    weather_quality_api_v1_weather_quality_get: {
        parameters: {
            query?: {
                /** @description Quality lookback window in days (1-30) */
                days?: number;
            };
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["WeatherQuality"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    weather_series_api_v1_weather_series_get: {
        parameters: {
            query: {
                /** @description Comma-separated city names (1-15) */
                cities: string;
                /** @description Hours of data (max 168 = 1 week) */
                hours?: number;
                /** @description Comma-separated weather fields to project (defaults to all) */
                fields?: string | null;
                /** @description Downsample to at most one point per N hours (1-24) */
                step_hours?: number;
            };
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["SeriesResponse"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    current_weather_api_weather_current_get: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["CurrentWeatherList"];
                };
            };
        };
    };
    current_weather_for_city_api_weather_current__city__get: {
        parameters: {
            query?: never;
            header?: never;
            path: {
                city: string;
            };
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["CurrentWeather"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    weather_history_api_weather_history__city__get: {
        parameters: {
            query?: {
                /** @description Hours of data (max 168 = 1 week) */
                hours?: number;
                /** @description Maximum number of records */
                limit?: number;
            };
            header?: never;
            path: {
                city: string;
            };
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HistoryResponse"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    weather_quality_api_weather_quality_get: {
        parameters: {
            query?: {
                /** @description Quality lookback window in days (1-30) */
                days?: number;
            };
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["WeatherQuality"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    weather_series_api_weather_series_get: {
        parameters: {
            query: {
                /** @description Comma-separated city names (1-15) */
                cities: string;
                /** @description Hours of data (max 168 = 1 week) */
                hours?: number;
                /** @description Comma-separated weather fields to project (defaults to all) */
                fields?: string | null;
                /** @description Downsample to at most one point per N hours (1-24) */
                step_hours?: number;
            };
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["SeriesResponse"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
}
