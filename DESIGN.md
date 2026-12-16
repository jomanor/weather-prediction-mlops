---
name: MeteoML
description: Atlas meteorológico editorial para observar estaciones y evaluar modelos.
colors:
  background: "#f6f7f8"
  surface: "#ffffff"
  surface-muted: "#f0f2f4"
  foreground: "#0f141a"
  muted: "#55606f"
  subtle: "#626c7a"
  border: "#d9dde2"
  border-strong: "#b9c1cb"
  accent: "#0b76b8"
  accent-foreground: "#ffffff"
  observed: "#0f141a"
  model: "#5b3fd6"
  aemet: "#9a6100"
  success: "#0c7a54"
  warning: "#925c00"
  danger: "#c0392b"
typography:
  display:
    fontFamily: "'Bricolage Grotesque', 'Source Sans 3', ui-sans-serif, system-ui, sans-serif"
    fontSize: "2.5rem"
    fontWeight: 650
    lineHeight: "2.75rem"
    letterSpacing: "-0.025em"
  headline:
    fontFamily: "'Bricolage Grotesque', 'Source Sans 3', ui-sans-serif, system-ui, sans-serif"
    fontSize: "1.875rem"
    fontWeight: 650
    lineHeight: "2.25rem"
    letterSpacing: "-0.02em"
  title:
    fontFamily: "'Bricolage Grotesque', 'Source Sans 3', ui-sans-serif, system-ui, sans-serif"
    fontSize: "1.375rem"
    fontWeight: 600
    lineHeight: "1.75rem"
    letterSpacing: "-0.01em"
  body:
    fontFamily: "'Source Sans 3', ui-sans-serif, system-ui, -apple-system, 'Segoe UI', sans-serif"
    fontSize: "1rem"
    fontWeight: 400
    lineHeight: "1.5rem"
    letterSpacing: "0"
  label:
    fontFamily: "'Source Sans 3', ui-sans-serif, system-ui, -apple-system, 'Segoe UI', sans-serif"
    fontSize: "0.8125rem"
    fontWeight: 600
    lineHeight: "1rem"
    letterSpacing: "0.01em"
  numeric:
    fontFamily: "'Source Sans 3', ui-sans-serif, system-ui, -apple-system, 'Segoe UI', sans-serif"
    fontSize: "1.75rem"
    fontWeight: 600
    lineHeight: "2rem"
    letterSpacing: "-0.015em"
    fontFeature: "'tnum' 1"
  caption:
    fontFamily: "'Source Sans 3', ui-sans-serif, system-ui, -apple-system, 'Segoe UI', sans-serif"
    fontSize: "0.75rem"
    fontWeight: 400
    lineHeight: "1rem"
    letterSpacing: "0.01em"
rounded:
  chip: "2px"
  control: "3px"
  panel: "4px"
spacing:
  unit: "4px"
  panel: "20px"
  panel-compact: "16px"
  section-gap: "16px"
  page-inline: "16px"
  page-inline-sm: "24px"
components:
  button-primary:
    backgroundColor: "{colors.accent}"
    textColor: "{colors.accent-foreground}"
    rounded: "{rounded.control}"
    padding: "0 16px"
    height: "36px"
  button-secondary:
    backgroundColor: "{colors.surface}"
    textColor: "{colors.foreground}"
    rounded: "{rounded.control}"
    padding: "0 16px"
    height: "36px"
  input:
    backgroundColor: "{colors.surface}"
    textColor: "{colors.foreground}"
    rounded: "{rounded.control}"
    padding: "0 12px"
    height: "44px"
  navigation-active:
    backgroundColor: "color-mix(in oklab, #0b76b8 12%, transparent)"
    textColor: "{colors.foreground}"
    rounded: "{rounded.control}"
    height: "44px"
  panel:
    backgroundColor: "{colors.surface}"
    textColor: "{colors.foreground}"
    rounded: "{rounded.panel}"
    padding: "{spacing.panel}"
---

# Design System: MeteoML

## Overview

**Creative North Star: "Atlas meteorológico editorial"**

MeteoML organiza observaciones, predicciones y calidad del modelo como un atlas de trabajo: una voz tipográfica reconocible, navegación estable y datos densos con jerarquía. La interfaz pertenece a la lectura y la operación, no a la promoción; cada superficie prioriza la tarea y el estado de los datos.

El sistema conserva superficies graphite, hairlines, radios pequeños y una sola señal cromática para la interacción. El color de los datos tiene un significado reservado y nunca se reutiliza como decoración. No se emplean gradientes, glows, glassmorphism, ilustraciones de relleno ni una librería de componentes o movimiento paralela.

**Key Characteristics:**
- Bricolage Grotesque para identidad y titulares; Source Sans 3 para lectura y cifras.
- Navegación responsive con cuatro destinos y Mi panel como destino secundario.
- Contenedores planos con borde completo, ritmo de 4 px y densidad configurable.
- Movimiento breve que explica navegación, estados y frescura; nunca decora cifras.
- Texto y controles en español `es-ES`, con sentence case y objetivos táctiles de 44 px.

## Colors

La paleta neutral deja que las observaciones y los avisos lleven el significado; el acento identifica únicamente acciones, foco y selección.

### Primary
- **Cielo** (`#0b76b8`, oscuro `#48b7f3`): acento predeterminado. Su contraste de texto asociado es `#ffffff` en claro y `#04222f` en oscuro.
- **Océano** (`#087f8c`, oscuro `#55d6e6`): alternativa persistente con texto `#ffffff` / `#062b30`.
- **Teja** (`#a43d27`, oscuro `#ff9a7a`): alternativa cálida con texto `#ffffff` / `#38140b`.

`--accent-soft` mezcla el acento al 12 % en claro y al 16 % en oscuro. El atributo `data-accent` en `<html>` limita la elección a estos tres pares.

### Neutral
- **Fondo** (`#f6f7f8`, oscuro `#0d0f12`): página y zonas de descanso.
- **Panel** (`#ffffff`, oscuro `#131519`): tablas, formularios, diálogos y contenido agrupado.
- **Panel secundario** (`#f0f2f4`, oscuro `#181b20`): filtros, estados hover y controles seleccionados.
- **Texto** (`#0f141a` / `#e9ecf0`), **secundario** (`#55606f` / `#97a1ad`) y **terciario** (`#626c7a` / `#7c8795`): tres niveles que mantienen al menos 4,5:1 sobre las superficies neutrales.
- **Hairline** (`#d9dde2` / `#262b33`) y **borde fuerte** (`#b9c1cb` / `#3a424e`): separación estructural y límites interactivos.

### Data y estados
- **Observado** (`#0f141a` / `#f1f3f6`), **modelo** (`#5b3fd6` / `#ab90fb`) y **AEMET** (`#9a6100` / `#f0a92b`) pertenecen a series, no al chrome.
- **Correcto**, **aviso** y **error** usan `--ok`, `--warn` y `--bad`, siempre acompañados por texto o icono.
- Las rampas `--temp-1…7`, `--rain-1…5` y `--wind-1…4` codifican magnitud; no representan selección ni estado de navegación.

**The Colour Is Data Rule.** Ningún cambio de acento, densidad o tema puede alterar los colores reservados para series, semáforos o rampas meteorológicas.

## Typography

**Display / Body / Label-Mono Fonts:** Bricolage Grotesque Variable para marca, `h1` y `h2`; Source Sans 3 Variable para UI y lectura; IBM Plex Mono 400/500/600 solo para identificadores, coordenadas técnicas y código. Las familias se autoalojan con `font-display: swap`; solo Source Sans 3 se precarga.

### Hierarchy
- **Display** (650, 40/44 px, −0,025 em): una sola temperatura o cifra protagonista por vista.
- **Headline** (650, 30/36 px, −0,020 em): título de ruta en `PageHeader`.
- **Title** (600, 22/28 px, −0,010 em): títulos de `PanelHeader` y grupos de Ajustes.
- **Body** (400, 16/24 px): texto, controles, celdas y descripciones; no se reduce en móvil.
- **Label** (600, 13/16 px, +0,010 em): navegación compacta, ejes, leyendas y etiquetas.
- **Numeric** (600, 28/32 px, −0,015 em): readouts secundarios.
- **Caption** (400, 12/16 px, +0,010 em): ayudas y metadatos, nunca la única señal esencial.

La clase `.nums` fuerza Source Sans 3, `tabular-nums` y `'tnum' 1` en temperaturas, fechas, edades, deltas, métricas, coordenadas, ejes y resultados. Los titulares usan `text-wrap: balance` y los párrafos `text-wrap: pretty`.

## Layout

El ritmo base es de 4 px; la separación entre secciones es de 16 px y el contenido interior tiene un máximo de 1440 px. Las páginas usan 16 px de margen lateral, elevado a 24 px desde `sm` (640 px).

- **Desde 1280 px (`xl`):** rail fijo de 224 px, contenido desplazado 224 px, búsqueda y preferencias dentro del rail.
- **768–1279 px (`md`–`xl`):** cabecera sticky de 64 px más una fila de navegación de 44 px.
- **Menos de 768 px:** cabecera de 56 px, búsqueda de 48 px y bottom nav fijo de 64 px más `safe-area-inset-bottom`.
- **Densidad cómoda / compacta:** Panel con 20 / 16 px de padding y filas desktop de 44 / 36 px. Los objetivos coarse conservan 44 × 44 px en cualquier breakpoint.

Las tablas anchas se desplazan dentro de una región etiquetada y enfocable; la página no adquiere overflow horizontal. Ajustes agrupa Apariencia frente a Unidades/Movimiento, Mapa a todo el ancho y Gráficas frente a Tablas/Panel personal en escritorio.

## Elevation & Depth

La profundidad es principalmente tonal: fondo, panel y panel secundario separan niveles sin tarjetas flotantes ni sombras de color. Todo contenedor estructural conserva una hairline completa.

**Shadow Vocabulary**
- `shadow-ui`: `0 1px 2px rgb(15 20 26 / 0.05)` en claro y `0 1px 2px rgb(0 0 0 / 0.4)` en oscuro; elevación mínima de popovers y controles flotantes.
- `shadow-sheet`: `0 -8px 24px rgb(15 20 26 / 0.12)` en claro y `0 -8px 24px rgb(0 0 0 / 0.45)` en oscuro; reservada para bottom sheets.

**The Flat Before Lifted Rule.** Si un borde y un cambio tonal bastan, no se añade una sombra.

## Shapes

Las formas son funcionales y discretas: chips de 2 px, controles de 3 px y paneles, popovers o sheets de 4 px. Los radios no superan 6 px; las formas circulares se reservan para thumbs, muestras de acento y pulsos puntuales.

Los estados activos combinan fondo, texto e indicador de forma: 3 px vertical en rail y 2 px horizontal en las demás navegaciones. Nunca dependen solo del color.

## Components

### Buttons
Botones de 36 px en desktop fino y 44 px con puntero coarse; variantes primaria, outline, ghost y danger. Usan iconos Lucide alineados, foco visible de 2 px y estados disabled con opacidad sin eliminar el nombre accesible.

### Panels
`Panel` aporta fondo, hairline y radio de 4 px; `PanelHeader` separa título, subtítulo y acciones con una fila flexible. `flush` elimina el padding solo cuando una tabla, mapa o gráfica ocupa el borde interior.

### Navigation
Cuatro enlaces primarios derivados del feature registry. El activo lleva `aria-current="page"`, icono, texto, fondo suave e indicador animado durante 180 ms. La marca usa tres isobaras SVG que se desplazan 2 px una sola vez al hover/focus.

### Search y selectores
La única instancia de `StationSearch` conserva `/` y Ctrl/Cmd+K, anuncia resultados y devuelve foco con Escape. Inputs y selects tienen borde completo, 16 px de texto y 44 px de alto en touch. `Segmented` usa teclado por flechas sin animar el highlight de alto ciclo.

### Tablas
Encabezados y filtros usan cifras tabulares, orden accesible y edición de columnas con botones Subir/Bajar. La fila completa puede actuar como enlace mediante un pseudoelemento; el foco permanece visible y las regiones anchas tienen nombre accesible.

### Feedback
`Skeleton`, `EmptyState`, `ErrorState` y `Toast` comparten el lenguaje de observación del producto. Los skeletons reservan espacio; los vacíos ofrecen una acción real cuando existe; los toasts son no bloqueantes, `aria-live="polite"` y pausan su temporizador al hover/focus.

### Motion
El sistema usa 120/180/240 ms, más 320 ms para gráficas, 480 ms para cámara de mapa y 12 s para el campo de viento. Las curvas compartidas son `--ease-ui`, `--ease-exit` y `--ease-linear`. En modo Sutil se eliminan desplazamientos y escalas; en Ninguna se eliminan transiciones y animaciones. El SO siempre puede imponer reducción.

## Do's and Don'ts

### Do:
- **Do** usar los siete roles tipográficos existentes y `.nums` para toda cifra cambiante.
- **Do** mantener 4 px como unidad espacial y 44 × 44 px para objetivos coarse.
- **Do** reservar el acento para foco, enlaces, activo y acciones.
- **Do** combinar color con texto, icono o forma en estados activos, errores y avisos.
- **Do** mantener las cuatro rutas primarias y Mi panel como destino secundario.
- **Do** animar solo `transform` y `opacity` con la escala de movimiento existente.

### Don't:
- **Don't** introducir gradientes, glows, glassmorphism, ilustraciones ornamentales o cards redondeadas.
- **Don't** crear aliases de la escala tipográfica ni reducir Body por debajo de 16 px.
- **Don't** usar IBM Plex Mono como sustituto general de cifras tabulares.
- **Don't** cambiar colores de series o rampas al personalizar el acento.
- **Don't** usar `transition: all`, `scale(0)`, count-ups, rebotes o animación de layout.
- **Don't** añadir una librería de componentes o movimiento para reproducir estas primitivas.
