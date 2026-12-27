---
name: MeteoML
description: Interfaz meteorológica 3D WebGL2 y panel MLOps para observar estaciones, campos atmosféricos y evaluar modelos ML.
colors:
  background: "#f3f5f7"
  surface: "#fcfcfd"
  surface-muted: "#e8ecf1"
  foreground: "#0f141a"
  muted: "#4b5665"
  subtle: "#586270"
  border: "#cfd6df"
  border-strong: "#8d97a6"
  accent: "#0866a3"
  accent-foreground: "#ffffff"
  scrim: "rgb(15 20 26 / 0.36)"
  observed: "#0f141a"
  model: "#5b3fd6"
  aemet: "#9a6100"
  success: "#0c7a54"
  warning: "#925c00"
  danger: "#c0392b"
typography:
  display:
    fontFamily: "'Bricolage Grotesque', 'Source Sans 3', ui-sans-serif, system-ui, sans-serif"
    fontSize: "2rem"
    fontWeight: 650
    lineHeight: "2.25rem"
    letterSpacing: "-0.028em"
  h1:
    fontFamily: "'Bricolage Grotesque', 'Source Sans 3', ui-sans-serif, system-ui, sans-serif"
    fontSize: "1.375rem"
    fontWeight: 650
    lineHeight: "1.75rem"
    letterSpacing: "-0.022em"
  h2:
    fontFamily: "'Bricolage Grotesque', 'Source Sans 3', ui-sans-serif, system-ui, sans-serif"
    fontSize: "1rem"
    fontWeight: 600
    lineHeight: "1.375rem"
    letterSpacing: "-0.012em"
  body:
    fontFamily: "'Source Sans 3', ui-sans-serif, system-ui, -apple-system, 'Segoe UI', sans-serif"
    fontSize: "0.875rem"
    fontWeight: 400
    lineHeight: "1.25rem"
    letterSpacing: "0"
  label:
    fontFamily: "'Source Sans 3', ui-sans-serif, system-ui, -apple-system, 'Segoe UI', sans-serif"
    fontSize: "0.8125rem"
    fontWeight: 600
    lineHeight: "1.125rem"
    letterSpacing: "0.005em"
  numeric:
    fontFamily: "'Source Sans 3', ui-sans-serif, system-ui, -apple-system, 'Segoe UI', sans-serif"
    fontSize: "1.25rem"
    fontWeight: 600
    lineHeight: "1.5rem"
    letterSpacing: "-0.018em"
    fontFeature: "'tnum' 1"
  caption:
    fontFamily: "'Source Sans 3', ui-sans-serif, system-ui, -apple-system, 'Segoe UI', sans-serif"
    fontSize: "0.75rem"
    fontWeight: 400
    lineHeight: "1rem"
    letterSpacing: "0.01em"
  mono:
    fontFamily: "'IBM Plex Mono', ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"
rounded:
  chip: "2px"
  control: "3px"
  panel: "4px"
spacing:
  unit: "4px"
  panel: "16px"
  panel-compact: "12px"
  section-gap: "16px"
  page-inline: "16px"
  page-inline-sm: "24px"
components:
  button-primary:
    backgroundColor: "{colors.accent}"
    textColor: "{colors.accent-foreground}"
    rounded: "{rounded.control}"
    padding: "0 14px"
    height: "36px"
  button-secondary:
    backgroundColor: "{colors.surface}"
    textColor: "{colors.foreground}"
    rounded: "{rounded.control}"
    padding: "0 14px"
    height: "36px"
  input:
    backgroundColor: "{colors.surface}"
    textColor: "{colors.foreground}"
    rounded: "{rounded.control}"
    padding: "0 12px"
    height: "44px"
  navigation-active:
    backgroundColor: "color-mix(in oklab, #0866a3 12%, transparent)"
    textColor: "{colors.foreground}"
    rounded: "{rounded.control}"
    height: "40px"
  panel:
    backgroundColor: "{colors.surface}"
    textColor: "{colors.foreground}"
    rounded: "{rounded.panel}"
    padding: "{spacing.panel}"
---

# Design System: MeteoML

## Overview

MeteoML muestra observaciones de 54 estaciones oficiales y 120 ciudades en vivo, campos atmosféricos WebGL2 3D, predicciones conformales y evaluación de modelos con navegación configurable en tres distribuciones de escritorio y ventanas flotantes arrastrables.

El sistema usa superficies graphite, bordes de 1 px, radios `<= 6 px`, tres tokens de sombra (`--shadow`, `--shadow-sheet`, `--shadow-window`) y un único color de acento para interacción. El color de los datos tiene significado reservado y no se usa como decoración. No se emplean gradientes, glows, `backdrop-blur`, emojis decorativos ni librerías paralelas de componentes o movimiento. Estas reglas se verifican en `frontend/src/test/design-system.test.ts` sobre `components/{ui,spatial,charts,shell,benchmark,map}` y `features/`.

**Key Characteristics:**
- **Bricolage Grotesque Variable** para marca, `display`, `h1` y `h2`; **Source Sans 3 Variable** para UI, lectura y cifras tabulares; **IBM Plex Mono** (400/500/600) solo para identificadores técnicos, códigos ICAO y coordenadas (`40,42° N · 3,70° O`).
- Cinco destinos primarios (`Resumen`, `Estación`, `Sistema`, `Mi panel`, `Ajustes`) con tres distribuciones de escritorio en `AppShell` (`Barra lateral` `w-60`, `Barra superior` y `Barra compacta` `w-16`). Las unidades (`°C / °F`) se configuran exclusivamente en `/ajustes`.
- Contenedores planos con borde completo, ritmo de 4 px, densidad configurable (16 / 12 px) y contraste WCAG 2.2 AA `>= 4,5:1` verificado por pruebas en ambos temas y los tres acentos.
- Ergonomía mobile-native (`100dvh`, `viewport-fit=cover`, safe-area insets, hover acotado a puntero fino y objetivos táctiles de 44 px).
- Español claro `es-ES` en toda la interfaz, sin jerga opaca y con formato centralizado en `lib/format.ts` (`PRECISION`).

## Colors

La paleta neutral deja que las observaciones y los avisos lleven el significado; el acento identifica únicamente acciones, foco y selección. Cada par texto/superficie y cada acento cumple `>= 4,5:1` contra `--accent-fg` y sobre `--bg`, `--panel` y `--panel-2` en ambos temas (verificado en `design-system.test.ts`).

### Primary
- **Cielo** (`#0866a3` / `#ffffff` en claro; `#48b7f3` / `#04222f` en oscuro): acento predeterminado.
- **Océano** (`#066c78` / `#ffffff` en claro; `#55d6e6` / `#062b30` en oscuro): alternativa persistente.
- **Teja** (`#a43d27` / `#ffffff` en claro; `#ff9a7a` / `#38140b` en oscuro): alternativa cálida.

`--accent-soft` mezcla el acento al 12 % en claro y al 16 % en oscuro. El atributo `data-accent` en `<html>` limita la elección a estos tres pares.

### Neutral
- **Fondo (`--bg`)**: `#f3f5f7` en claro, `#0b0d11` en oscuro (sincronizado con `<meta name="theme-color">` antes del primer paint y al cambiar tema).
- **Panel (`--panel`)**: `#fcfcfd` en claro, `#13161c` en oscuro. Tablas, formularios, ventanas flotantes, diálogos y contenido agrupado.
- **Panel secundario (`--panel-2`)**: `#e8ecf1` en claro, `#1f242d` en oscuro. Filtros, píldoras activas, estados hover y controles seleccionados.
- **Scrim (`--scrim`)**: `rgb(15 20 26 / 0.36)` en claro, `rgb(0 0 0 / 0.68)` en oscuro. Telón opaco para diálogos modales (sin `backdrop-blur`).
- **Texto**: `--fg` (`#0f141a` / `#e9ecf0`), `--fg-2` (`#4b5665` / `#9da7b4`) y `--fg-3` (`#586270` / `#8894a3`): tres niveles que mantienen al menos `4,5:1` sobre todas las superficies neutrales.
- **Hairline (`--line`)** (`#cfd6df` / `#282f3a`) y **borde fuerte (`--line-strong`)** (`#8d97a6` / `#4d5869`): separación estructural y límites interactivos. `@media (prefers-contrast: more)` promueve `--line` a `--line-strong` y `--fg-3` a `--fg-2`.

### Data y estados
- **Observado (`--obs`)** (`#0f141a` / `#f1f3f6`), **modelo (`--model`)** (`#5b3fd6` / `#ab90fb`) y **AEMET (`--aemet`)** (`#9a6100` / `#f0a92b`) pertenecen a series, nunca al chrome.
- **Correcto (`--ok`)**, **aviso (`--warn`)** y **error (`--bad`)** (`#0c7a54` / `#3ecf8e`, `#925c00` / `#e0a11a`, `#c0392b` / `#f2604f`) van siempre acompañados por texto o icono.
- Las rampas `--temp-1…7` (Plasma), `--rain-1…5` (Blues) y `--wind-1…4` (steel) codifican magnitud cuantitativa. Los residuos firmados (`Predicción − observado`) usan escala divergente (`--bad` cálido para sobreestimación, `--rain-4` azul oceánico independiente del acento para subestimación).

**Color reservado a datos.** Ningún cambio de acento, densidad o tema puede alterar los colores reservados para series, iconos meteorológicos (`lib/weather.ts`), semáforos o rampas.

## Typography

**Display / Body / Technical Mono Fonts:**
- **Bricolage Grotesque Variable** (`opsz`, `wght`, `font-optical-sizing: auto`, `bricolage-grotesque-latin-var.woff2`): marca `.brand-mark`, `display`, `h1` y `h2`.
- **Source Sans 3 Variable** (`wght`, `source-sans-3-latin-var.woff2`): UI, lectura, ejes de gráficas (12 px tabulares) y cifras `.nums`. Es la única fuente precargada en `frontend/index.html`.
- **IBM Plex Mono** (400/500/600, `ibm-plex-mono-latin-*.woff2`): exclusivamente identificadores técnicos, códigos ICAO, hashes de linaje y coordenadas (`40,42° N · 3,70° O`).

Todas las familias son SIL OFL 1.1 autoalojadas en `frontend/public/fonts/` con `font-display: swap` y cero peticiones a orígenes externos. `design-system.test.ts` prohíbe regresar a `Instrument Sans`, `IBM Plex Sans`, `Inter` o `JetBrains Mono`.

### Hierarchy (escala operativa compacta, techo 32 px)
- **Display** (`--text-display`, 32/36 px, −0,028 em): una sola cifra protagonista por vista (p. ej. temperatura actual en el masthead de estación).
- **H1** (`--text-h1`, 22/28 px, −0,022 em): título de ruta (`PageHeader`) y valores co-iguales de temperatura/lluvia prevista en `LatestPrediction`.
- **Numeric** (`--text-numeric`, 20/24 px, −0,018 em): readouts KPI secundarios (`<Readout>`).
- **H2** (`--text-h2`, 16/22 px, −0,012 em): títulos de `PanelHeader`, diálogos modales y grupos de Ajustes.
- **Body** (`--text-body`, 14/20 px, 0): texto, controles, celdas y descripciones; en `(pointer: coarse)` todo `input`/`select`/`textarea` conserva `16px` para evitar zoom involuntario en iOS.
- **Label** (`--text-label`, 13/18 px, +0,005 em): navegación, controles compactos, celdas densas de MLOps y ejes.
- **Caption** (`--text-caption`, 12/16 px, +0,010 em): ayudas, etiquetas de campo (`.label`), ticks y metadatos, nunca la única señal esencial.

La clase `.nums` aplica Source Sans 3, `tabular-nums` y `'tnum' 1` en todas las cifras cambiantes. Los titulares usan `text-wrap: balance` y los párrafos `text-wrap: pretty`.

## Layout

El ritmo base es de 4 px; la separación entre secciones es de 16 px y el contenido interior tiene un máximo de 1440 px (`max-w-[90rem]`). Las páginas usan 16 px de margen lateral, elevado a 24 px desde `sm` (640 px), con `min-h-dvh` y utilidades de safe area (`pt-safe`, `pb-safe`, `px-safe`).

- **Desde 1024 px (`lg`):** tres distribuciones configurables y persistentes (`meteoml.navLayout`):
  - `Barra lateral` (default): rail fijo de **240 px** (`lg:w-60`), contenido desplazado `lg:pl-60`.
  - `Barra superior`: cabecera sticky horizontal de 56 px (`lg:h-14`) con navegación a todo el ancho (`100 %` para el contenido) e indicador inferior de 2 px.
  - `Barra compacta`: rail estrecho de iconos de **64 px** (`lg:w-16`, contenido `lg:pl-16`) con `ThemeToggle` vertical (`lg:flex-col`) y `StationSearch` que oculta `<kbd>` en `lg` y se expande a `lg:w-64` al recibir foco.
- **768–1023 px (`md`–`lg`):** cabecera sticky de 64 px en 3 columnas (marca, búsqueda y tema en `md:col-start-3`) más una fila de navegación de 44 px.
- **Menos de 768 px:** cabecera de 56 px (`pt-safe`), búsqueda de 48 px y bottom nav fijo de 5 columnas (`64 px` + `safe-area-inset-bottom`).
- **Densidad cómoda / compacta:** `.density-panel` aplica 16 / 12 px de padding y `.density-row` aplica filas desktop compactas. Los objetivos coarse conservan 44 × 44 px en cualquier breakpoint.
- **Base mobile-native:** `-webkit-tap-highlight-color: transparent`, `touch-action: manipulation`, `overscroll-behavior-y: none` en `html`/`body` y `overscroll-contain` en tablas, diálogos y sheets.

## Elevation & Depth

La profundidad es principalmente tonal: fondo, panel y panel secundario separan niveles sin tarjetas flotantes innecesarias ni sombras de color. Todo contenedor estructural conserva una hairline completa.

**Tokens de sombra (verificados por `design-system.test.ts`)**
- `shadow-ui` (`--shadow`): `0 1px 2px`, para popovers, píldoras activas de `Segmented` y controles compactos del mapa.
- `shadow-sheet` (`--shadow-sheet`): `0 -8px 24px`, para bottom sheets móviles.
- `shadow-window` (`--shadow-window`): `0 14px 36px, 0 2px 6px`, para ventanas flotantes (`FloatingWindow`), diálogos modales (`DraggableDialog`), paleta de comandos y `MapStudioDock`.

**Superficie plana antes que elevada.** Si un borde y un cambio tonal bastan, no se añade sombra.

## Shapes

Las formas son funcionales y discretas: chips de 2 px (`rounded-chip`), controles de 3 px (`rounded-control`) y paneles, ventanas, popovers o sheets de 4 px (`rounded-panel`). Los radios no superan 6 px; las formas circulares se reservan para thumbs, muestras de acento, anillos de incertidumbre del mapa y pulsos puntuales.

Los estados activos combinan fondo, texto e indicador de forma: 3 px vertical en rail, 2 px horizontal en barras de navegación y barra inset en filas seleccionadas. Nunca dependen solo del color.

## Components

### Buttons & Controls
Botones de 36 px en desktop fino y 44 px con puntero coarse; variantes primaria, outline, ghost y danger con feedback táctil `.press-tactile` (`active:scale-[0.97]`, desactivado bajo `data-motion="subtle|off"`). `Segmented` destaca la opción activa con superficie elevada y navegación por flechas sin animar cambios de alto ciclo. Los switches colocan el icono de verificación en la pista revelada (`left-1.5`) para evitar solapamiento sobre el thumb.

### Spatial Desktop OS (`components/spatial/`)
- **`SpatialWorkspaceProvider` + `useFloatingWindow`**: apilamiento determinista de z-index, arrastre GPU sin re-renderizados (`transform: translate3d` o CSS `translate`), imán de bordes y ventanas hermanas (`Alt` lo desactiva), física de muelle `1/240 s`, redimensionado por borde/esquina (eliminando `max-width` y re-acotando tamaño si el viewport encoge) y fallback automático en móvil/táctil.
- **`DraggableDialog`**: modal centrado, arrastrable y redimensionable portaleado directamente a `document.body` (`createPortal`), con barra y asa enfocables (`tabIndex={0}`), trampa de foco completa (incluyendo foco único o perdido) y cierre `Escape` coordinado con la pila superior (`StationSearch` > modal superior > `KeyboardShortcutsWindow` / `StationPopup`).
- **`KeyboardShortcutsWindow`**: ventana flotante no bloqueante (`?`), arrastrable y con cierre cooperativo por `Escape`.

### Navigation & Global Command Palette (`StationSearch`)
Cinco enlaces primarios derivados del feature registry (`Resumen`, `Estación`, `Sistema`, `Mi panel`, `Ajustes`) con precarga en hover/focus. La única instancia de `StationSearch` ofrece `Cmd/Ctrl+K` y `/` (apertura instantánea sin retardo), temperaturas en vivo desde caché (suscripción diferida por microtask solo en `updated`), saltos directos a vistas MLOps, alternancia de capas respetando `exclusiveGroup: 'surface'`, cambio de tema, guía `?`, restauración de ventanas flotantes y cambio de distribución de navegación.

### Tablas (Cell-Level Hover Rule & Direct Column Manipulation)
**Regla vinculante de hover de fila:** el hover, el foco y la selección de tabla se estilizan **directamente sobre `tr.row-hover > td`** (`background-color: var(--accent-soft)` y `box-shadow: inset 3px 0 0 var(--accent)` en `td:first-child`), con `:hover` acotado a `@media (hover: hover) and (pointer: fine)`. **`tr.row-hover::before` está prohibido** (Blink genera una celda anónima en columna 0). `useDraggableColumns` y `DraggableTableHeader` aportan reordenación directa por arrastre de encabezado (`Alt + ←/→` en teclado), redimensionado directo de `<col>` con autoajuste en doble clic y limpieza garantizada al desmontar.

### Atlas 3D Map & Charts
- **Atlas 3D (`components/map/`)**: lienzo `.map-workspace` a ancho completo (`display: block`, `100 %`) con 4 capas WebGL2 nativas (`WindGlLayer` 3D con desvío urbano, `CloudsGlLayer` volumétrica, `WeatherFxGlLayer` con lluvia/tormenta/niebla/nieve/sol, `ScalarGlLayer` Barnes), `MapStudioDock` flotante de 3 pestañas (`Capas`, `Escena`, `Orden`), `MapScaleBar` flotante con indicador de cursor GPU sin reflows y sonda atmosférica en vivo (`AtmosphericProbe`).
- **Gráficas, `/estaciones`, `/panel` y `/sistema`**: ejes Source Sans 3 de 12 px tabulares, Recharts sin animación interna (`isAnimationActive={false}`), vista unificada de temperatura + IC 80 % + lluvia en `/estaciones`, hub modal arrastrable de 8 vistas (`ClimateViewsDialog`: meteograma, rosa de vientos, ciclo diurno, confort, barómetro, reloj solar, rangos comparativos y acierto ML), galería visual arrastrable de 10 vistas y 4 plantillas en `/panel`, y banco de trabajo `/sistema` con `ChampionMatrix`, `ModelDiffArena` (Campeón vs Candidato, 6 gates), `PipelineDag` de 7 nodos, calibración de lluvia, cobertura conformal, deriva PSI en español y benchmark conjunto de temperatura y lluvia.

### Feedback & Motion
`Skeleton`, `EmptyState`, `ErrorState` y `Toast` usan los mismos tokens de superficie y tipografía. La escala de movimiento usa 120 / 180 / 240 ms (+ 320 ms gráficas, 480 ms cámara de mapa, 12 s referencia de campo), con `--ease-ui` y `--ease-exit` ambos `ease-out` (`cubic-bezier(0.22, 1, 0.36, 1)`). `.route-enter` usa relleno `backwards` para no dejar un containing block `transform` persistente tras asentarse. En modo `subtle` se eliminan desplazamientos, escalas y muelles; en `off` se eliminan transiciones y los campos WebGL2 quedan estáticos sin bucles `requestAnimationFrame`.

## Do's and Don'ts

### Do:
- **Do** usar los siete roles tipográficos compactos (techo 32 px) y `.nums` para toda cifra cambiante, formateada siempre mediante `lib/format.ts` y `PRECISION`.
- **Do** mantener 4 px como unidad espacial, 44 × 44 px para objetivos coarse y `>= 4,5:1` de contraste en ambos temas y los tres acentos.
- **Do** estilizar filas de tabla a nivel de celda (`tr.row-hover > td`) y acotar `:hover` a `@media (hover: hover) and (pointer: fine)`.
- **Do** portalar modales (`DraggableDialog`) a `document.body` y coordinar `Escape` para cerrar únicamente la superficie superior.
- **Do** animar solo `transform` y `opacity` con curvas `ease-out` y respetar `data-motion` / `prefers-reduced-motion`.

### Don't:
- **Don't** introducir gradientes, glows, `backdrop-blur`, sombras fuera de la tríada `--shadow`/`--shadow-sheet`/`--shadow-window`, emojis decorativos ni radios > 6 px.
- **Don't** usar `tr::before` en tablas, `.toFixed()`, `new Intl.*` en componentes ni literales de precisión locales fuera de `PRECISION`.
- **Don't** sustituir Bricolage Grotesque / Source Sans 3 / IBM Plex Mono ni usar IBM Plex Mono como sustituto general de `.nums`.
- **Don't** cambiar colores de series o rampas al personalizar el acento.
- **Don't** usar `transition: all`, salidas `ease-in`, `scale(0)`, count-ups, rebotes o animación de layout.
