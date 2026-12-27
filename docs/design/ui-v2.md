# MeteoML UI v2

**Estado:** implementada y sincronizada con Fase 2 (2026-12-17), `DESIGN.md`, `frontend/src/styles/index.css` y `docs/design/map-v3.md`. **Ámbito:** frontend React 19 + TypeScript + Tailwind v4, español `es-ES`, WCAG 2.2 AA (`>= 4,5:1` verificado), soporte móvil y sistema de ventanas flotantes.

Interfaz meteorológica con tipografía compacta, tres distribuciones de escritorio y manipulación directa (ventanas flotantes, diálogos arrastrables, tablas con drag de columnas y tarjetas reordenables en `/panel`). Usa superficies graphite, rampas de datos, radios `<= 6 px`, bordes de 1 px y reglas verificadas en `frontend/src/test/design-system.test.ts`.

## 1. Tipografía y escala compacta

Tres familias autoalojadas bajo SIL OFL 1.1 en `frontend/public/fonts/` con `font-display: swap` y cero peticiones a terceros:

- **Bricolage Grotesque Variable** (`opsz`, `wght`): marca `.brand-mark`, `display`, `h1` y `h2`.
- **Source Sans 3 Variable** (`wght`): UI, lectura, ejes de gráfica y cifras tabulares `.nums` (única fuente precargada en `frontend/index.html`).
- **IBM Plex Mono** (400/500/600): solo identificadores técnicos, códigos ICAO, hashes de linaje y coordenadas (`40,42° N · 3,70° O`).

| Rol | Token CSS | Tamaño / Alto | Tracking | Uso |
|---|---|---:|---:|---|
| `display` | `--text-display` | 32 / 36 px | −0,028 em | Una única temperatura o cifra protagonista por vista |
| `h1` | `--text-h1` | 22 / 28 px | −0,022 em | Título de ruta (`PageHeader`) y cifras co-iguales en `LatestPrediction` |
| `numeric` | `--text-numeric` | 20 / 24 px | −0,018 em | Readouts KPI secundarios (`<Readout>`) |
| `h2` | `--text-h2` | 16 / 22 px | −0,012 em | Títulos de `PanelHeader`, modales y grupos de Ajustes |
| `body` | `--text-body` | 14 / 20 px | 0 | Texto, celdas, controles y descripciones (inputs coarse: 16 px) |
| `label` | `--text-label` | 13 / 18 px | +0,005 em | Navegación, controles compactos, celdas densas MLOps y ejes |
| `caption` | `--text-caption` | 12 / 16 px | +0,010 em | Ayudas, badges, `.label` y metadatos |

Todas las cifras cambiantes usan `.nums` (`Source Sans 3`, `tabular-nums`, `'tnum' 1`) y formato centralizado en `lib/format.ts` (`PRECISION`).

## 2. Sistema de movimiento y sombras

Tokens vigentes en `frontend/src/styles/index.css`:

- **Duraciones**: `--motion-fast` (`120ms`), `--motion-base` (`180ms`), `--motion-slow` (`240ms`), `--motion-chart` (`320ms`), `--motion-map` (`480ms`), `--motion-field` (`12000ms`).
- **Curvas**: tanto `--ease-ui` como `--ease-exit` usan `ease-out` `cubic-bezier(0.22, 1, 0.36, 1)`; `--ease-linear` para flujos continuos.
- **Sombras (tríada cerrada)**: `--shadow` (`shadow-ui`), `--shadow-sheet` (`shadow-sheet`) y `--shadow-window` (`shadow-window`).
- **Propiedades permitidas**: solo `transform` (o CSS `translate`) y `opacity` en UI; prohibidos `transition: all`, `scale(0)`, salidas `ease-in`, rebotes y count-ups.
- **Containment seguro en rutas**: `.route-enter` usa relleno `backwards` (no `both`) para no dejar un containing block `transform` persistente sobre `<main>`, y `DraggableDialog` renderiza mediante `createPortal(..., document.body)`.
- **FLIP limpio**: las reordenaciones de tarjetas (`/panel`), columnas (`useDraggableColumns`) y capas (`MapLayersControl`) vacían el transform invertido (`void offsetWidth`), limpian `transition`/`transform` al finalizar (`transitionend` + temporizador de respaldo) y cancelan cualquier `requestAnimationFrame` pendiente al desmontar.
- **Movimiento reducido (`system` / `subtle` / `off`)**: `data-motion` en `<html>` unifica preferencias del usuario y del SO; en `subtle` desaparecen desplazamientos, escalas y muelles; en `off` cesan transiciones y bucles rAF de campos WebGL2.

## 3. Arquitectura de navegación y paleta de comandos

Cinco destinos primarios en `AppShell.tsx` (en este orden): **Resumen `/`, Estación `/estaciones`, Sistema `/sistema`, Mi panel `/panel`, Ajustes `/ajustes`**.

- **Escritorio (`>= 1280 px`)**: tres distribuciones conmutables desde el botón de distribución del shell, la paleta `Cmd/Ctrl+K` o `/ajustes` (`meteoml.navLayout`):
  - `Barra lateral` (`xl:w-60`, contenido `xl:pl-60`): rail vertical clásico con marca, búsqueda, cinco destinos, distribución y tema.
  - `Barra superior` (`xl:h-14`, ancho completo): navegación horizontal superior sin rail lateral.
  - `Barra compacta` (`xl:w-16`, contenido `xl:pl-16`): rail estrecho de iconos; el `<kbd>` de `StationSearch` se oculta (`xl:hidden`) para evitar solapamientos con `<Search />` y el campo se expande a `xl:w-64` al enfocarse.
- **Tableta (`768–1279 px`)**: cabecera sticky de dos filas (`64 px` + `44 px`).
- **Móvil (`< 768 px`)**: cabecera sticky (`56 px` + `pt-safe`), búsqueda (`48 px`) y bottom nav fijo de 5 columnas (`64 px` + `safe-area-inset-bottom`).
- **Unidades exclusivamente en Ajustes**: el shell no muestra selector de unidades; la selección `Métrico (°C)` / `Imperial (°F)` reside únicamente en `/ajustes` (`meteoml.units`).
- **Paleta global de comandos (`StationSearch.tsx`)**: instancia única activable con `Cmd/Ctrl+K` o `/` (apertura instantánea sin lag de entrada), temperaturas en caché sin peticiones extra (suscripción `QueryCache` filtrada a `event.type === 'updated'` y diferida vía `queueMicrotask`), búsqueda de 54 estaciones, saltos directos a `/sistema` (incluyendo Arena Diff y Observabilidad) y `/panel`, toggle en vivo de capas del mapa respetando `exclusiveGroup: 'surface'` (`meteoml.layers.v1` + `MAP_LAYER_TOGGLE_EVENT`), cambio de tema, atajos `?`, restauración de ventanas flotantes y cambio de distribución. Expone `data-command-palette-open="true"` para coordinar `Escape`.

## 4. Superficies de producto

- **Resumen (`/`)**: cabecera compacta con extremos nacionales, mapa 3D full-bleed con 54 estaciones + 120 ciudades en vivo (`docs/design/map-v3.md`) y `StationTable` (5 columnas arrastrables/redimensionables con hover a nivel de celda `tr.row-hover > td`).
- **Estación (`/estaciones`)**: condiciones actuales con flecha direccional de viento y coordenadas `es-ES`, gráfica unificada `HistoryChart` (temperatura observada + predicción ML + banda IC 80 % + lluvia observada mm + probabilidad de lluvia ML %, sin selector manual de variable), tarjeta `LatestPrediction` con bloques co-iguales de temperatura y lluvia ML (modelo campeón humanizado, barra de umbral 50 %, linaje colapsable y respaldo `referenceTemp` en `Observado origen`) y botón `Clima` abriendo el modal arrastrable `ClimateViewsDialog` de 8 vistas con navegación completa por teclado (`ArrowLeft`/`ArrowRight`/`Home`/`End`) en `role="tablist"`.
- **Sistema (`/sistema`)**: banco de trabajo MLOps en 3 pestañas (`Modelos`, `Observabilidad`, `Benchmark`):
  - `Modelos`: matriz 2×5 `ChampionMatrix`, registro ordenable/redimensionable y `ModelDiffArena` (Campeón vs Candidato, 6 gates de promoción, acoplable o ventana flotante).
  - `Observabilidad`: `PipelineDag` interactivo de 7 nodos, calibración de lluvia en 10 bins (`CalibrationReliabilityChart`), cobertura conformal 80 % (`ConformalCoverageCard`), deriva por variable `FeatureDriftChart` con etiquetas en español (incluyendo `surface_pressure`, `wind_speed_10m`, `relative_humidity_2m`, `temperature_2m`, `wind_direction_10m`), calidad de datos de 54 estaciones (`DataQualityMeter`) y rendimiento del servicio (`ServiceSloPanel`).
  - `Benchmark`: comparativa unificada `Ambos` / `Temperatura` / `Lluvia` frente a AEMET (residuos firmados divergentes + `RainBenchmarkSection` con Brier, Skill y acierto).
- **Mi panel (`/panel`)**: escritorio personalizable con 10 vistas meteorológicas y ML, galería visual arrastrable `AddWidgetDialog`, 4 plantillas iniciales de un clic, reordenación directa por puntero (con cancelación segura en `pointercancel` y limpieza al desmontar) + botones accesibles `Subir`/`Bajar`, y conmutador de ancho `1×`/`2×`.
- **Ajustes (`/ajustes`)**: preferencias locales (`localStorage`, sin cuentas ni backend de preferencias): Apariencia (tema, 3 acentos WCAG AA `cielo`/`oceano`/`teja`, densidad, distribución de navegación, restauración de ventanas flotantes y escala de color), Unidades, Movimiento, Mapa, Gráficas, Tablas (`estaciones`, `modelos`, `benchmark`, `rain-benchmark`, `calidad`) y Panel personal.

## 5. Reglas permanentes de calidad

- Cero usos de `tr::before`, `transition: all`, `backdrop-blur`, gradientes, glows, emojis decorativos, `.toFixed()` o `new Intl.*` en componentes.
- Contraste WCAG 2.2 AA `>= 4,5:1` en claro/oscuro × tres acentos, objetivos `>= 44 × 44 px` en puntero coarse y cero overflow horizontal en `390 px` y `1440 px`.
- Límites de capas verificados por `frontend/src/test/architecture.test.ts` y contrato visual por `frontend/src/test/design-system.test.ts`.
