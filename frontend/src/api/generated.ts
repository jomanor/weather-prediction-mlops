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
         * @description Active registry cities (optionally filtered) x local hour 0..23 mean temperature.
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
         * @description 16-sector wind rose: count, mean/max speed (km/h), and Beaufort speed bands.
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
    "/api/map/spain-live": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /**
         * Map Spain Live
         * @deprecated
         * @description Zero-storage 120-city real-time Spain weather mesh via 1 batched Open-Meteo call.
         */
        get: operations["map_spain_live_api_map_spain_live_get"];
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
         * @description Latest observation per registered city joined against latest ML forecast.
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
         * @description Totals, per-route percentiles, cache stats, upstreams, and the p95 SLO verdict.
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
         * @description Registry listing prioritized ``production -> staging -> superseded``.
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
    "/api/models/drift": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /**
         * Models Drift
         * @deprecated
         * @description Feature drift telemetry combining ``drift_reports`` and active production PSI.
         */
        get: operations["models_drift_api_models_drift_get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/models/shadow": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /**
         * Models Shadow
         * @deprecated
         * @description Live Champion vs Challenger shadow A/B comparisons from ``model_shadow``.
         */
        get: operations["models_shadow_api_models_shadow_get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/models/verification": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /**
         * Models Verification
         * @deprecated
         * @description Closed-loop production forecast verification from ``prediction_errors``.
         */
        get: operations["models_verification_api_models_verification_get"];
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
         * @description Active registry cities (optionally filtered) x local hour 0..23 mean temperature.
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
         * @description 16-sector wind rose: count, mean/max speed (km/h), and Beaufort speed bands.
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
    "/api/v1/map/spain-live": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /**
         * Map Spain Live
         * @description Zero-storage 120-city real-time Spain weather mesh via 1 batched Open-Meteo call.
         */
        get: operations["map_spain_live_api_v1_map_spain_live_get"];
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
         * @description Latest observation per registered city joined against latest ML forecast.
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
         * @description Totals, per-route percentiles, cache stats, upstreams, and the p95 SLO verdict.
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
         * @description Registry listing prioritized ``production -> staging -> superseded``.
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
    "/api/v1/models/drift": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /**
         * Models Drift
         * @description Feature drift telemetry combining ``drift_reports`` and active production PSI.
         */
        get: operations["models_drift_api_v1_models_drift_get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/models/shadow": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /**
         * Models Shadow
         * @description Live Champion vs Challenger shadow A/B comparisons from ``model_shadow``.
         */
        get: operations["models_shadow_api_v1_models_shadow_get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/models/verification": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /**
         * Models Verification
         * @description Closed-loop production forecast verification from ``prediction_errors``.
         */
        get: operations["models_verification_api_v1_models_verification_get"];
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
         * @description One bulk query for up to 60 cities; one compact series per city.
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
         * @description One bulk query for up to 60 cities; one compact series per city.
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
         * @description ``GET /api/v1/map/aircraft``: a snapshot for one viewport, nearest first.
         */
        AircraftCollection: {
            /** Aircraft */
            aircraft: components["schemas"]["Aircraft"][];
            /**
             * Source
             * @default opensky
             * @enum {string}
             */
            source: "opensky" | "adsblol" | "adsbfi";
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
            rain?: components["schemas"]["RainBenchmarkMetrics"] | null;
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
            rain?: components["schemas"]["RainBenchmarkMetrics"] | null;
        };
        /** CacheMetrics */
        CacheMetrics: {
            core: components["schemas"]["CachePoolMetrics"];
            /** Hit Rate */
            hit_rate?: number | null;
            proxy: components["schemas"]["CachePoolMetrics"];
            /** Total Hits */
            total_hits: number;
            /** Total Misses */
            total_misses: number;
        };
        /** CachePoolMetrics */
        CachePoolMetrics: {
            /** Entries */
            entries: number;
            /** Evictions */
            evictions: number;
            /** Hits */
            hits: number;
            /** Max Entries */
            max_entries: number;
            /** Misses */
            misses: number;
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
            rain?: components["schemas"]["RainBenchmarkMetrics"] | null;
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
        /** CityVerification */
        CityVerification: {
            /** Bias */
            bias?: number | null;
            /** City */
            city: string;
            /** Interval Coverage */
            interval_coverage?: number | null;
            /** Interval Level */
            interval_level?: number | null;
            /**
             * Interval N
             * @default 0
             */
            interval_n: number;
            /** Latest Target At */
            latest_target_at?: string | null;
            /** Mae */
            mae?: number | null;
            /** Mean Interval Width */
            mean_interval_width?: number | null;
            /**
             * N Samples
             * @default 0
             */
            n_samples: number;
            /** Persistence Mae */
            persistence_mae?: number | null;
            /** Rain Brier */
            rain_brier?: number | null;
            /**
             * Rain N
             * @default 0
             */
            rain_n: number;
            /** Rmse */
            rmse?: number | null;
            /** Skill Score */
            skill_score?: number | null;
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
        /** DailyVerificationPoint */
        DailyVerificationPoint: {
            /** Bias */
            bias?: number | null;
            /** Date */
            date: string;
            /** Interval Coverage */
            interval_coverage?: number | null;
            /** Mae */
            mae?: number | null;
            /**
             * N Samples
             * @default 0
             */
            n_samples: number;
            /** Rmse */
            rmse?: number | null;
        };
        /** DatabaseIndexStatus */
        DatabaseIndexStatus: {
            /** Error */
            error?: string | null;
            /** Ok */
            ok?: boolean | null;
        };
        /** DatabaseStatus */
        DatabaseStatus: {
            indexes: components["schemas"]["DatabaseIndexStatus"];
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
        /** DriftReportSummary */
        DriftReportSummary: {
            /** Features */
            features?: components["schemas"]["FeatureDrift"][];
            /** Generated At */
            generated_at?: string | null;
            /**
             * Status
             * @default unknown
             * @enum {string}
             */
            status: "ok" | "warn" | "drift" | "unknown";
            /** Window Days */
            window_days?: number | null;
        };
        /** DriftResponse */
        DriftResponse: {
            /** Features */
            features?: components["schemas"]["FeatureDrift"][];
            /**
             * Generated At
             * Format: date-time
             */
            generated_at: string;
            /**
             * Has Live Report
             * @default false
             */
            has_live_report: boolean;
            live_report?: components["schemas"]["DriftReportSummary"] | null;
            /** Max Psi */
            max_psi?: number | null;
            /** Production Models */
            production_models?: components["schemas"]["ModelDriftEntry"][];
            /**
             * Status
             * @default unknown
             * @enum {string}
             */
            status: "ok" | "warn" | "drift" | "unknown";
        };
        /**
         * ErrorDetail
         * @description Canonical error object returned for every 4xx/5xx API failure.
         */
        ErrorDetail: {
            /** Code */
            code: string;
            /**
             * Fields
             * @default null
             */
            fields: components["schemas"]["ValidationFieldError"][] | null;
            /** Message */
            message: string;
            /** Request Id */
            request_id: string;
        };
        /**
         * ErrorEnvelope
         * @description Canonical error envelope: ``{"error": {"code", "message", "request_id"}}``.
         */
        ErrorEnvelope: {
            error: components["schemas"]["ErrorDetail"];
        };
        /** FeatureDrift */
        FeatureDrift: {
            /** Feature */
            feature: string;
            /** Ks Pvalue */
            ks_pvalue?: number | null;
            /** Ks Stat */
            ks_stat?: number | null;
            /** Psi */
            psi?: number | null;
            /**
             * Source
             * @default production_registry
             * @enum {string}
             */
            source: "live_report" | "production_registry";
            /**
             * Status
             * @default unknown
             * @enum {string}
             */
            status: "ok" | "warn" | "drift" | "unknown";
            /** Wasserstein */
            wasserstein?: number | null;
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
        /** HorizonVerification */
        HorizonVerification: {
            /** Bias */
            bias?: number | null;
            /** Horizon Hours */
            horizon_hours: number;
            /** Interval Coverage */
            interval_coverage?: number | null;
            /** Interval Level */
            interval_level?: number | null;
            /**
             * Interval N
             * @default 0
             */
            interval_n: number;
            /** Latest Target At */
            latest_target_at?: string | null;
            /** Mae */
            mae?: number | null;
            /** Mean Interval Width */
            mean_interval_width?: number | null;
            /**
             * N Samples
             * @default 0
             */
            n_samples: number;
            /** Persistence Mae */
            persistence_mae?: number | null;
            /** Rain Brier */
            rain_brier?: number | null;
            /**
             * Rain N
             * @default 0
             */
            rain_n: number;
            /** Rmse */
            rmse?: number | null;
            /** Skill Score */
            skill_score?: number | null;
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
        /** MetricsResponse */
        MetricsResponse: {
            cache: components["schemas"]["CacheMetrics"];
            database: components["schemas"]["DatabaseStatus"];
            requests: components["schemas"]["RequestTotals"];
            /** Routes */
            routes: components["schemas"]["RouteMetric"][];
            slo: components["schemas"]["SloStatus"];
            /** Started At */
            started_at: string;
            /** Upstreams */
            upstreams?: {
                [key: string]: components["schemas"]["UpstreamCircuitStatus"];
            };
            /** Uptime Seconds */
            uptime_seconds: number;
        };
        /**
         * ModelCalibration
         * @description Out-of-sample conformal interval or probability calibration diagnostics.
         */
        ModelCalibration: {
            /** Avg Width */
            avg_width?: number | null;
            /** Coverage */
            coverage?: number | null;
            /** Ece */
            ece?: number | null;
            /** Level */
            level?: number | null;
            /** Mean Width */
            mean_width?: number | null;
            /** Method */
            method?: string | null;
            /** Reliability Bins */
            reliability_bins?: {
                [key: string]: unknown;
            }[] | null;
        } & {
            [key: string]: unknown;
        };
        /**
         * ModelDataSnapshot
         * @description Training frame snapshot metadata.
         */
        ModelDataSnapshot: {
            /** Cities */
            cities?: string[] | null;
            /** City Count */
            city_count?: number | null;
            /** Feature Count */
            feature_count?: number | null;
            /** Features */
            features?: string[] | null;
            /** From Ts */
            from_ts?: string | null;
            /** Rows */
            rows?: number | null;
            /** To Ts */
            to_ts?: string | null;
        } & {
            [key: string]: unknown;
        };
        /**
         * ModelDiagnostics
         * @description Temporal-test-split slice diagnostics + train->test drift PSI (Batch 4).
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
        /** ModelDriftEntry */
        ModelDriftEntry: {
            /** Drift Psi */
            drift_psi?: {
                [key: string]: number | null;
            };
            /** Drift Psi Max */
            drift_psi_max?: number | null;
            /** Horizon Hours */
            horizon_hours?: number | null;
            /** Model Name */
            model_name: string;
            /**
             * Status
             * @default unknown
             * @enum {string}
             */
            status: "ok" | "warn" | "drift" | "unknown";
            /** Target */
            target?: string | null;
            /** Version */
            version?: string | null;
        };
        /**
         * ModelInfo
         * @example {
         *       "artifact_format": "joblib-v1",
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
         *         "n_test": 11680,
         *         "r2": 0.91,
         *         "rmse": 1.44
         *       },
         *       "model_type": "HistGradientBoostingRegressor",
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
            /** Artifact Format */
            artifact_format?: string | null;
            calibration?: components["schemas"]["ModelCalibration"] | null;
            /** Commit */
            commit?: string | null;
            /** Created At */
            created_at?: string | null;
            data_snapshot?: components["schemas"]["ModelDataSnapshot"] | null;
            diagnostics?: components["schemas"]["ModelDiagnostics"] | null;
            /** Drift Psi Max */
            drift_psi_max?: number | null;
            /** Feature Importance */
            feature_importance?: {
                [key: string]: number;
            } | null;
            /** Horizon Hours */
            horizon_hours?: number | null;
            /** Interval */
            interval?: {
                [key: string]: unknown;
            } | null;
            lineage?: components["schemas"]["ModelLineage"] | null;
            metrics?: components["schemas"]["ModelMetrics"] | null;
            /** Model Type */
            model_type?: string | null;
            /** Name */
            name: string;
            /** Params */
            params?: {
                [key: string]: unknown;
            } | null;
            promotion?: components["schemas"]["ModelPromotion"] | null;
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
        /**
         * ModelLineage
         * @description Artifact integrity and reproducibility lineage metadata.
         */
        ModelLineage: {
            /** Artifact Bytes */
            artifact_bytes?: number | null;
            /** Artifact Sha256 */
            artifact_sha256?: string | null;
            /** Commit */
            commit?: string | null;
            /** Feature Schema Hash */
            feature_schema_hash?: string | null;
            /** Git Sha */
            git_sha?: string | null;
            /** Runtime */
            runtime?: {
                [key: string]: unknown;
            } | null;
            /** Seed */
            seed?: number | null;
            /** Train Window Days */
            train_window_days?: number | null;
            /** Training Duration Seconds */
            training_duration_seconds?: number | null;
        } & {
            [key: string]: unknown;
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
            /** N Test */
            n_test?: number | null;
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
        /**
         * ModelPromotion
         * @description Promotion/supersession audit metadata written by ``scripts/promote_model.py``.
         */
        ModelPromotion: {
            /** Promoted At */
            promoted_at?: string | null;
            /** Promoted By */
            promoted_by?: string | null;
            /** Reason */
            reason?: string | null;
            /** Superseded At */
            superseded_at?: string | null;
            /** Superseded Via */
            superseded_via?: string | null;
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
        /**
         * RainBenchmarkMetrics
         * @description Probabilistic & binary rain verification metrics over aligned valid times.
         */
        RainBenchmarkMetrics: {
            /** Auc Roc */
            auc_roc?: number | null;
            /** Brier Skill */
            brier_skill?: number | null;
            /** Climatology Brier */
            climatology_brier?: number | null;
            /** False Alarm Rate */
            false_alarm_rate?: number | null;
            /** Hit Rate */
            hit_rate?: number | null;
            /** Mean Predicted Prob */
            mean_predicted_prob?: number | null;
            /** Model Brier */
            model_brier?: number | null;
            /**
             * N Samples
             * @default 0
             */
            n_samples: number;
            /** Persistence Brier */
            persistence_brier?: number | null;
            /** Prevalence */
            prevalence?: number | null;
            /**
             * Rain Events
             * @default 0
             */
            rain_events: number;
            /** Recall */
            recall?: number | null;
        };
        /**
         * ReadyResponse
         * @description Operational readiness probe payload (200 ok / 503 unavailable).
         */
        ReadyResponse: {
            /** Database */
            database: string;
            /**
             * Status
             * @enum {string}
             */
            status: "ok" | "unavailable";
        };
        /** RequestTotals */
        RequestTotals: {
            /** By Status Class */
            by_status_class?: {
                [key: string]: number;
            };
            /** Cache Hit Rate */
            cache_hit_rate?: number | null;
            /** Cache Hits */
            cache_hits: number;
            /** Cache Misses */
            cache_misses: number;
            /** Errors 5Xx */
            errors_5xx: number;
            /** Total */
            total: number;
        };
        /** RouteMetric */
        RouteMetric: {
            /** Cache Hit Rate */
            cache_hit_rate?: number | null;
            /** Count */
            count: number;
            /** Error Count */
            error_count: number;
            /** Max Ms */
            max_ms: number;
            /** Method */
            method: string;
            /** P50 Ms */
            p50_ms?: number | null;
            /** P95 Ms */
            p95_ms?: number | null;
            /** P99 Ms */
            p99_ms?: number | null;
            /** Route */
            route: string;
        };
        /** SeriesPoint */
        SeriesPoint: {
            /** Aemet */
            aemet?: number | null;
            /** Model */
            model?: number | null;
            /** Model Rain Prob */
            model_rain_prob?: number | null;
            /** Observed */
            observed?: number | null;
            /** Observed Rain Mm */
            observed_rain_mm?: number | null;
            /** Observed Will Rain */
            observed_will_rain?: boolean | null;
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
        /** ShadowComparison */
        ShadowComparison: {
            /** Horizon Hours */
            horizon_hours: number;
            /** Last Source Timestamp */
            last_source_timestamp?: string | null;
            /**
             * N Samples
             * @default 0
             */
            n_samples: number;
            /** Production Model Name */
            production_model_name?: string | null;
            /** Production Model Version */
            production_model_version?: string | null;
            /** Rain Disagreement Rate */
            rain_disagreement_rate?: number | null;
            /** Rain Prob Delta Mean */
            rain_prob_delta_mean?: number | null;
            /** Shadow Model Name */
            shadow_model_name?: string | null;
            /** Shadow Model Version */
            shadow_model_version?: string | null;
            /** Target */
            target: string;
            /** Temp Abs Delta Max */
            temp_abs_delta_max?: number | null;
            /** Temp Abs Delta Mean */
            temp_abs_delta_mean?: number | null;
            /** Updated At */
            updated_at?: string | null;
        };
        /** ShadowResponse */
        ShadowResponse: {
            /** Comparisons */
            comparisons?: components["schemas"]["ShadowComparison"][];
            /** Count */
            count: number;
            /**
             * Generated At
             * Format: date-time
             */
            generated_at: string;
            summary: components["schemas"]["ShadowSummary"];
        };
        /** ShadowSummary */
        ShadowSummary: {
            /** Max Temp Abs Delta */
            max_temp_abs_delta?: number | null;
            /** Mean Rain Disagreement Rate */
            mean_rain_disagreement_rate?: number | null;
            /** Mean Rain Prob Delta */
            mean_rain_prob_delta?: number | null;
            /** Mean Temp Abs Delta */
            mean_temp_abs_delta?: number | null;
            /**
             * Rain Pairs
             * @default 0
             */
            rain_pairs: number;
            /**
             * Temperature Pairs
             * @default 0
             */
            temperature_pairs: number;
            /**
             * Total Pairs
             * @default 0
             */
            total_pairs: number;
            /**
             * Total Samples
             * @default 0
             */
            total_samples: number;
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
        /** SloStatus */
        SloStatus: {
            /** Latency P95 Ms Target */
            latency_p95_ms_target: number;
            /** Met */
            met: boolean;
            /** P95 Ms */
            p95_ms?: number | null;
        };
        /** SpainLiveFeature */
        SpainLiveFeature: {
            geometry: components["schemas"]["StationPoint"];
            properties: components["schemas"]["SpainLiveProperties"];
            /**
             * Type
             * @default Feature
             * @constant
             */
            type: "Feature";
        };
        /**
         * SpainLiveFeatureCollection
         * @description ``GET /api/v1/map/spain-live``: zero-storage 120-city Spain GeoJSON mesh.
         */
        SpainLiveFeatureCollection: {
            /** Count */
            count: number;
            /**
             * Degraded
             * @default false
             */
            degraded: boolean;
            /** Features */
            features: components["schemas"]["SpainLiveFeature"][];
            /**
             * Fetched At
             * Format: date-time
             */
            fetched_at: string;
            /**
             * Source
             * @default open-meteo
             * @enum {string}
             */
            source: "open-meteo" | "stale-cache" | "persisted-stations" | "unavailable";
            /**
             * Type
             * @default FeatureCollection
             * @constant
             */
            type: "FeatureCollection";
        };
        /**
         * SpainLiveProperties
         * @description Real-time weather properties for one station in the 120-city Spain mesh.
         */
        SpainLiveProperties: {
            /** Apparent Temperature */
            apparent_temperature?: number | null;
            /** Cloud Cover */
            cloud_cover?: number | null;
            /** Community */
            community: string;
            /** Elevation */
            elevation?: number | null;
            /** Humidity */
            humidity?: number | null;
            /** Name */
            name: string;
            /**
             * Observed At
             * Format: date-time
             */
            observed_at: string;
            /** Precipitation */
            precipitation?: number | null;
            /** Pressure */
            pressure?: number | null;
            /** Province */
            province: string;
            /** Rain */
            rain?: number | null;
            /** Temperature */
            temperature?: number | null;
            /** Weather Code */
            weather_code?: number | null;
            /** Wind Direction */
            wind_direction?: number | null;
            /** Wind Gusts */
            wind_gusts?: number | null;
            /** Wind Speed */
            wind_speed?: number | null;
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
            coordinates: [
                number,
                number
            ];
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
            /** Cloud Cover */
            cloud_cover?: number | null;
            /** Is Day */
            is_day?: number | null;
            /** Model Name */
            model_name?: string | null;
            /** Model Version */
            model_version?: string | null;
            /**
             * Observed At
             * Format: date-time
             */
            observed_at: string;
            /** Precipitation */
            precipitation?: number | null;
            /** Predicted Rain */
            predicted_rain?: number | null;
            /** Predicted Temperature */
            predicted_temperature?: number | null;
            /** Prediction Delta */
            prediction_delta?: number | null;
            /** Prediction Horizon */
            prediction_horizon?: number | null;
            /** Prediction Stale */
            prediction_stale?: boolean | null;
            /** Pressure */
            pressure?: number | null;
            /** Relative Humidity */
            relative_humidity?: number | null;
            /** Temp Lower */
            temp_lower?: number | null;
            /** Temp Upper */
            temp_upper?: number | null;
            /** Temperature */
            temperature?: number | null;
            /** Weather Code */
            weather_code?: number | null;
            /** Wind Direction */
            wind_direction?: number | null;
            /** Wind Speed */
            wind_speed?: number | null;
        };
        /** UpstreamCircuitStatus */
        UpstreamCircuitStatus: {
            /** Consecutive Failures */
            consecutive_failures: number;
            /** Retry After Seconds */
            retry_after_seconds: number;
            /**
             * State
             * @enum {string}
             */
            state: "closed" | "open" | "half_open";
        };
        /**
         * ValidationFieldError
         * @description Reduced Pydantic validation detail (no submitted input or ctx echo).
         */
        ValidationFieldError: {
            /** Loc */
            loc: string[];
            /** Msg */
            msg: string;
            /** Type */
            type: string;
        };
        /** VerificationMetrics */
        VerificationMetrics: {
            /** Bias */
            bias?: number | null;
            /** Interval Coverage */
            interval_coverage?: number | null;
            /** Interval Level */
            interval_level?: number | null;
            /**
             * Interval N
             * @default 0
             */
            interval_n: number;
            /** Mae */
            mae?: number | null;
            /** Mean Interval Width */
            mean_interval_width?: number | null;
            /**
             * N Samples
             * @default 0
             */
            n_samples: number;
            /** Persistence Mae */
            persistence_mae?: number | null;
            /** Rain Brier */
            rain_brier?: number | null;
            /**
             * Rain N
             * @default 0
             */
            rain_n: number;
            /** Rmse */
            rmse?: number | null;
            /** Skill Score */
            skill_score?: number | null;
        };
        /** VerificationResponse */
        VerificationResponse: {
            /** By City */
            by_city?: components["schemas"]["CityVerification"][];
            /** By Horizon */
            by_horizon?: components["schemas"]["HorizonVerification"][];
            /** City */
            city?: string | null;
            /** Days */
            days: number;
            /**
             * Generated At
             * Format: date-time
             */
            generated_at: string;
            /** Horizon Hours */
            horizon_hours?: number | null;
            overall: components["schemas"]["VerificationMetrics"];
            /** Recent Trend */
            recent_trend?: components["schemas"]["DailyVerificationPoint"][];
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
            /** Avg Speed */
            avg_speed?: number | null;
            bands?: components["schemas"]["WindSpeedBands"] | null;
            /**
             * Count
             * @default 0
             */
            count: number;
            /** Max Speed */
            max_speed?: number | null;
            /** Mean Speed */
            mean_speed?: number | null;
            /** Sector */
            sector: number;
        };
        /**
         * WindSpeedBands
         * @description Per-sector sample counts by km/h speed band (Beaufort-aligned).
         *
         *     - ``calm``: ``< 5 km/h``
         *     - ``light``: ``5 <= speed < 15 km/h``
         *     - ``moderate``: ``15 <= speed < 30 km/h``
         *     - ``strong``: ``30 <= speed < 50 km/h``
         *     - ``gale``: ``>= 50 km/h``
         */
        WindSpeedBands: {
            /**
             * Calm
             * @default 0
             */
            calm: number;
            /**
             * Gale
             * @default 0
             */
            gale: number;
            /**
             * Light
             * @default 0
             */
            light: number;
            /**
             * Moderate
             * @default 0
             */
            moderate: number;
            /**
             * Strong
             * @default 0
             */
            strong: number;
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
                /** @description Lookback window in days (1-365) */
                days?: number;
                /** @description Optional comma-separated city names filtered against the active station registry */
                cities?: string | null;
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
                    "application/json": components["schemas"]["ErrorEnvelope"];
                };
            };
        };
    };
    analytics_wind_rose_api_analytics_wind_rose_get: {
        parameters: {
            query: {
                /** @description City name */
                city: string;
                /** @description Lookback window in days (1-365) */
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
                    "application/json": components["schemas"]["ErrorEnvelope"];
                };
            };
        };
    };
    benchmark_summary_api_benchmark_get: {
        parameters: {
            query?: {
                /** @description Hours to compare (max 168) */
                hours?: number;
                /** @description Forecast horizon to benchmark (hours, 1-24) */
                horizon?: number;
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
                    "application/json": components["schemas"]["ErrorEnvelope"];
                };
            };
        };
    };
    benchmark_for_city_api_benchmark__city__get: {
        parameters: {
            query?: {
                /** @description Hours to compare (max 168) */
                hours?: number;
                /** @description Forecast horizon to benchmark (hours, 1-24) */
                horizon?: number;
            };
            header?: never;
            path: {
                /** @description City name */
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
                    "application/json": components["schemas"]["ErrorEnvelope"];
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
                    "application/json": components["schemas"]["ErrorEnvelope"];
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
                /** @description City name */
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
                    "application/json": components["schemas"]["ErrorEnvelope"];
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
                    "application/json": components["schemas"]["ErrorEnvelope"];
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
                    "application/json": components["schemas"]["ReadyResponse"];
                };
            };
            /** @description MongoDB is not reachable */
            503: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ReadyResponse"];
                };
            };
        };
    };
    map_aircraft_api_map_aircraft_get: {
        parameters: {
            query: {
                /** @description Viewport as minLon,minLat,maxLon,maxLat (at most 10 deg on each axis). */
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
                    "application/json": components["schemas"]["ErrorEnvelope"];
                };
            };
            /** @description Caller rate limit exceeded */
            429: {
                headers: {
                    [name: string]: unknown;
                };
                content?: never;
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
    map_spain_live_api_map_spain_live_get: {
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
                    "application/json": components["schemas"]["SpainLiveFeatureCollection"];
                };
            };
            /** @description Caller rate limit exceeded */
            429: {
                headers: {
                    [name: string]: unknown;
                };
                content?: never;
            };
            /** @description The Spain live weather mesh is disabled */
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
            query?: {
                /** @description Forecast horizon (hours) joined onto each station feature */
                horizon?: number;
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
                    "application/json": components["schemas"]["StationCollection"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorEnvelope"];
                };
            };
        };
    };
    metrics_api_metrics_get: {
        parameters: {
            query?: {
                /** @description Response format override (defaults to Accept header negotiation). */
                format?: ("json" | "prometheus") | null;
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
                    "application/json": components["schemas"]["MetricsResponse"];
                    "text/plain": string;
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorEnvelope"];
                };
            };
        };
    };
    list_models_api_models_get: {
        parameters: {
            query?: {
                /** @description Omit the per-slice diagnostics block; keep its maximum drift PSI. */
                slim?: boolean;
                /** @description Optional lifecycle stage filter (production, staging, superseded). */
                stage?: ("production" | "staging" | "superseded") | null;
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
                    "application/json": components["schemas"]["ErrorEnvelope"];
                };
            };
        };
    };
    models_drift_api_models_drift_get: {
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
                    "application/json": components["schemas"]["DriftResponse"];
                };
            };
        };
    };
    models_shadow_api_models_shadow_get: {
        parameters: {
            query?: {
                /** @description Maximum shadow comparison records (1-200) */
                limit?: number;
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
                    "application/json": components["schemas"]["ShadowResponse"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorEnvelope"];
                };
            };
        };
    };
    models_verification_api_models_verification_get: {
        parameters: {
            query?: {
                /** @description Lookback window in days (1-365) */
                days?: number;
                /** @description Optional forecast horizon filter (hours) */
                horizon?: number | null;
                /** @description Optional station name filter */
                city?: string | null;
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
                    "application/json": components["schemas"]["VerificationResponse"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorEnvelope"];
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
                    "application/json": components["schemas"]["ErrorEnvelope"];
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
                /** @description City name */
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
                    "application/json": components["schemas"]["ErrorEnvelope"];
                };
            };
        };
    };
    analytics_diurnal_api_v1_analytics_diurnal_get: {
        parameters: {
            query?: {
                /** @description Lookback window in days (1-365) */
                days?: number;
                /** @description Optional comma-separated city names filtered against the active station registry */
                cities?: string | null;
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
                    "application/json": components["schemas"]["ErrorEnvelope"];
                };
            };
        };
    };
    analytics_wind_rose_api_v1_analytics_wind_rose_get: {
        parameters: {
            query: {
                /** @description City name */
                city: string;
                /** @description Lookback window in days (1-365) */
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
                    "application/json": components["schemas"]["ErrorEnvelope"];
                };
            };
        };
    };
    benchmark_summary_api_v1_benchmark_get: {
        parameters: {
            query?: {
                /** @description Hours to compare (max 168) */
                hours?: number;
                /** @description Forecast horizon to benchmark (hours, 1-24) */
                horizon?: number;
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
                    "application/json": components["schemas"]["ErrorEnvelope"];
                };
            };
        };
    };
    benchmark_for_city_api_v1_benchmark__city__get: {
        parameters: {
            query?: {
                /** @description Hours to compare (max 168) */
                hours?: number;
                /** @description Forecast horizon to benchmark (hours, 1-24) */
                horizon?: number;
            };
            header?: never;
            path: {
                /** @description City name */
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
                    "application/json": components["schemas"]["ErrorEnvelope"];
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
                    "application/json": components["schemas"]["ErrorEnvelope"];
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
                /** @description City name */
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
                    "application/json": components["schemas"]["ErrorEnvelope"];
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
                    "application/json": components["schemas"]["ErrorEnvelope"];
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
                    "application/json": components["schemas"]["ReadyResponse"];
                };
            };
            /** @description MongoDB is not reachable */
            503: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ReadyResponse"];
                };
            };
        };
    };
    map_aircraft_api_v1_map_aircraft_get: {
        parameters: {
            query: {
                /** @description Viewport as minLon,minLat,maxLon,maxLat (at most 10 deg on each axis). */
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
                    "application/json": components["schemas"]["ErrorEnvelope"];
                };
            };
            /** @description Caller rate limit exceeded */
            429: {
                headers: {
                    [name: string]: unknown;
                };
                content?: never;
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
    map_spain_live_api_v1_map_spain_live_get: {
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
                    "application/json": components["schemas"]["SpainLiveFeatureCollection"];
                };
            };
            /** @description Caller rate limit exceeded */
            429: {
                headers: {
                    [name: string]: unknown;
                };
                content?: never;
            };
            /** @description The Spain live weather mesh is disabled */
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
            query?: {
                /** @description Forecast horizon (hours) joined onto each station feature */
                horizon?: number;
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
                    "application/json": components["schemas"]["StationCollection"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorEnvelope"];
                };
            };
        };
    };
    metrics_api_v1_metrics_get: {
        parameters: {
            query?: {
                /** @description Response format override (defaults to Accept header negotiation). */
                format?: ("json" | "prometheus") | null;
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
                    "application/json": components["schemas"]["MetricsResponse"];
                    "text/plain": string;
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorEnvelope"];
                };
            };
        };
    };
    list_models_api_v1_models_get: {
        parameters: {
            query?: {
                /** @description Omit the per-slice diagnostics block; keep its maximum drift PSI. */
                slim?: boolean;
                /** @description Optional lifecycle stage filter (production, staging, superseded). */
                stage?: ("production" | "staging" | "superseded") | null;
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
                    "application/json": components["schemas"]["ErrorEnvelope"];
                };
            };
        };
    };
    models_drift_api_v1_models_drift_get: {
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
                    "application/json": components["schemas"]["DriftResponse"];
                };
            };
        };
    };
    models_shadow_api_v1_models_shadow_get: {
        parameters: {
            query?: {
                /** @description Maximum shadow comparison records (1-200) */
                limit?: number;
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
                    "application/json": components["schemas"]["ShadowResponse"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorEnvelope"];
                };
            };
        };
    };
    models_verification_api_v1_models_verification_get: {
        parameters: {
            query?: {
                /** @description Lookback window in days (1-365) */
                days?: number;
                /** @description Optional forecast horizon filter (hours) */
                horizon?: number | null;
                /** @description Optional station name filter */
                city?: string | null;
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
                    "application/json": components["schemas"]["VerificationResponse"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorEnvelope"];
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
                    "application/json": components["schemas"]["ErrorEnvelope"];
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
                /** @description City name */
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
                    "application/json": components["schemas"]["ErrorEnvelope"];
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
                /** @description City name */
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
                    "application/json": components["schemas"]["ErrorEnvelope"];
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
                /** @description City name */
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
                    "application/json": components["schemas"]["ErrorEnvelope"];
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
                    "application/json": components["schemas"]["ErrorEnvelope"];
                };
            };
        };
    };
    weather_series_api_v1_weather_series_get: {
        parameters: {
            query: {
                /** @description Comma-separated city names (1-60) */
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
                    "application/json": components["schemas"]["ErrorEnvelope"];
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
                /** @description City name */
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
                    "application/json": components["schemas"]["ErrorEnvelope"];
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
                /** @description City name */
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
                    "application/json": components["schemas"]["ErrorEnvelope"];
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
                    "application/json": components["schemas"]["ErrorEnvelope"];
                };
            };
        };
    };
    weather_series_api_weather_series_get: {
        parameters: {
            query: {
                /** @description Comma-separated city names (1-60) */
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
                    "application/json": components["schemas"]["ErrorEnvelope"];
                };
            };
        };
    };
}
