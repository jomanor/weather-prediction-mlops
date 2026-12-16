# MeteoML UI v2 — especificación vinculante

**Estado:** aceptada para implementación local. **Ámbito:** frontend React existente, español `es-ES`, WCAG 2.2 AA y movimiento reducido. No se despliega ni se publica nada: la cuota de Netlify está agotada.

La dirección es un **atlas meteorológico editorial**: tipografía con carácter, navegación estable y datos densos pero jerarquizados. Se conservan la paleta graphite, las rampas de datos, los radios, las hairlines y las primitivas actuales. Se rechaza tanto seguir puliendo el aspecto de panel administrativo genérico como introducir un sistema visual o una librería de componentes paralelos.

## 1. Diagnóstico

- `frontend/index.html:9-16` precarga IBM Plex Sans y `frontend/src/styles/index.css:25-33` la declara: la fuente sí carga, pero sus formas neutras se confunden con una sans del sistema.
- `frontend.config.json:15` anuncia Inter Variable/JetBrains Mono, de modo que configuración y render ya no describen el mismo producto.
- `frontend/src/styles/index.css:220-273` limita toda la escala a 10–22 px; `PageHeader.tsx:20-29` da solo 18 px al `h1`, sin una voz editorial diferenciada.
- `Readout.tsx:14-21` aplica el mismo techo de 22 px a cifras y títulos; temperatura, encabezados y metadatos compiten en una banda visual estrecha.
- `AppShell.tsx:19-56` mezcla marca, cuatro enlaces y preferencias en una fila de 48 px; la alineación izquierda de las pestañas es consecuencia del espacio sobrante, no de la jerarquía.
- `AppShell.tsx:28-54` y `AppShell.tsx:86-101` duplican la navegación con geometrías distintas, pero sin un indicador activo propio más allá de una línea estática.
- `index.css:274-281` define 120/180/240 ms, pero `index.css:337-437` solo ofrece unas pocas animaciones; casi ninguna transición de producto comunica causa y efecto.
- `weather-icons.ts:19-20,63-67` rasteriza una flecha por estación: flechas aisladas no explican un campo de viento y producen ruido repetitivo.
- `preferences.tsx:21-27` documenta la eliminación deliberada de edificios 3D; recuperar edificios exige cambiar esa decisión y su prueba, no reintroducir claves muertas.
- `aircraft.ts:23,148-155` evita la petición fuera del presupuesto de viewport, pero activar la capa en la vista nacional no ofrece una acción comprensible para resolverlo.
- El resultado no carece de tokens: carece de jerarquía tipográfica, navegación intencional y respuestas de movimiento conectadas a acciones reales.

## 2. Tipografía

### Decisión y adquisición

Usar **Bricolage Grotesque Variable** para marca, `display`, `h1` y `h2`, y **Source Sans 3 Variable** para UI, lectura y cifras. Bricolage tiene proporciones y terminales reconocibles incluso en un `h1`; Source Sans 3 aporta una sans humanista más cálida que una UI sans de sistema sin sacrificar tablas ni formularios. Se conserva **IBM Plex Mono 400/500/600** únicamente para identificadores, coordenadas técnicas y código. Se rechaza Inter: repetiría el problema de neutralidad. Se rechaza una serif decorativa para datos: distraería en lecturas y ejes.

Descargar únicamente estos dos archivos nuevos, ambos SIL OFL y autoalojados:

| Archivo destino | Origen y subconjunto | Ejes que deben conservarse |
|---|---|---|
| `frontend/public/fonts/bricolage-grotesque-latin-var.woff2` | Google Fonts, bloque `/* latin */` de `Bricolage Grotesque:opsz,wght@12..96,200..800`; WOFF2 | `opsz`, `wght`; `font-optical-sizing: auto` |
| `frontend/public/fonts/source-sans-3-latin-var.woff2` | Google Fonts, bloque `/* latin */` de `Source Sans 3:wght@200..900`; WOFF2 | `wght` |

Guardar sus licencias como `OFL-BricolageGrotesque.txt` y `OFL-SourceSans3.txt` junto a las fuentes. El subconjunto latin debe cubrir `á é í ó ú ñ ü`, `°`, `±`, `·`, flechas y signo menos tipográfico. Declarar ambos con `font-display: swap`, `format('woff2-variations')` y el mismo `unicode-range` latin que ya usan las fuentes actuales. En `frontend/index.html`, precargar **solo** `/fonts/source-sans-3-latin-var.woff2`; Bricolage y Plex Mono cargan bajo demanda. Eliminar el `@font-face`, la precarga y el archivo de IBM Plex Sans cuando no queden referencias. No pedir fuentes a un origen externo en runtime. Actualizar `frontend.config.json` para que nombre las familias reales.

### Escala y pesos

| Rol | Familia/peso | Tamaño | Interlineado | Tracking | Aplicación |
|---|---|---:|---:|---:|---|
| `display` | Bricolage 650 | 40 px | 44 px | −0,025 em | Una sola temperatura o cifra protagonista por vista |
| `h1` | Bricolage 650 | 30 px | 36 px | −0,020 em | Título de ruta en `PageHeader` |
| `h2` | Bricolage 600 | 22 px | 28 px | −0,010 em | Título de `PanelHeader` y grupos de Ajustes |
| `body` | Source Sans 3 400 | 16 px | 24 px | 0 | Texto, celdas, controles, descripciones |
| `label` | Source Sans 3 600 | 13 px | 16 px | +0,010 em | Etiquetas, ejes, leyendas, navegación compacta |
| `numeric/tabular` | Source Sans 3 600 | 28 px | 32 px | −0,015 em | Readout principal secundario; `.nums` en cualquier tamaño |
| `caption` | Source Sans 3 400 | 12 px | 16 px | +0,010 em | Ayudas y metadatos, nunca información esencial sola |

Una temperatura protagonista combina `text-display nums font-semibold`: tamaño `display`, Source Sans 3 y cifras tabulares. Los readouts normales usan `text-numeric nums`; celdas, ejes y tooltips usan `text-body nums` o `text-label nums`. No crear tamaños intermedios. En móvil no se reduce el cuerpo por debajo de 16 px.

**Cifras tabulares obligatorias:** temperaturas, sensación térmica, viento, humedad, presión, precipitación, coordenadas, fechas/horas y edades, deltas, métricas/MAE/skill, intervalos, unidades pegadas a una cifra, todas las celdas numéricas, ejes, leyendas, tooltips, pins y resultados de búsqueda. `.nums` debe usar Source Sans 3 con `tabular-nums`; Plex Mono no es un sustituto general.

### Contrato CSS para copiar literalmente

Sustituir las familias y los antiguos tokens `text-badge/text-title/text-value/text-lead/text-page/text-hero` por este bloque dentro de `@theme inline`; mantener el resto de colores, radios y sombras existentes:

```css
@theme inline {
  --font-sans: 'Source Sans 3', ui-sans-serif, system-ui, -apple-system, 'Segoe UI', sans-serif;
  --font-display: 'Bricolage Grotesque', 'Source Sans 3', ui-sans-serif, system-ui, sans-serif;
  --font-mono: 'IBM Plex Mono', ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;

  --text-display: 2.5rem;
  --text-display--line-height: 2.75rem;
  --text-display--letter-spacing: -0.025em;
  --text-h1: 1.875rem;
  --text-h1--line-height: 2.25rem;
  --text-h1--letter-spacing: -0.02em;
  --text-h2: 1.375rem;
  --text-h2--line-height: 1.75rem;
  --text-h2--letter-spacing: -0.01em;
  --text-body: 1rem;
  --text-body--line-height: 1.5rem;
  --text-body--letter-spacing: 0;
  --text-label: 0.8125rem;
  --text-label--line-height: 1rem;
  --text-label--letter-spacing: 0.01em;
  --text-numeric: 1.75rem;
  --text-numeric--line-height: 2rem;
  --text-numeric--letter-spacing: -0.015em;
  --text-caption: 0.75rem;
  --text-caption--line-height: 1rem;
  --text-caption--letter-spacing: 0.01em;
}
```

En `@layer base`, `body` usa `font-family: var(--font-sans); font-size: var(--text-body); line-height: 1.5rem;`. Sustituir las utilidades `.nums` y `.label` por:

```css
.nums {
  font-family: var(--font-sans);
  font-variant-numeric: tabular-nums;
  font-feature-settings: 'tnum' 1;
}

.label {
  font-size: var(--text-label);
  line-height: 1rem;
  letter-spacing: 0.01em;
  font-weight: 600;
  color: var(--fg-3);
}
```

Migrar los usos en `PageHeader.tsx`, `Panel.tsx`, `Readout.tsx`, `CurrentConditions.tsx`, `ChartTooltip.tsx`, `SeriesLegend.tsx`, `StationPopup.tsx`, `StationTable.tsx` y los paneles de `features/system/components/`; no dejar aliases de la escala anterior.

## 3. Sistema de movimiento

Se **extienden** `--motion-fast`, `--motion-base`, `--motion-slow` y `--ease-ui`; no se crea un segundo sistema. Añadir literalmente estos valores en `@theme inline` y conservar los cuatro tokens anteriores con sus valores actuales:

```css
--motion-fast: 120ms;
--motion-base: 180ms;
--motion-slow: 240ms;
--motion-chart: 320ms;
--motion-map: 480ms;
--motion-field: 12000ms;
--ease-ui: cubic-bezier(0.22, 1, 0.36, 1);
--ease-exit: cubic-bezier(0.4, 0, 1, 1);
--ease-linear: linear;
--default-transition-duration: 120ms;
--default-transition-timing-function: var(--ease-ui);
```

Reglas comunes: solo `transform` y `opacity` en UI; entradas con `--ease-ui`, salidas con `--ease-exit`; nada de `transition: all`, animación de `width/height/top/left`, `scale(0)`, rebotes ni count-up numérico. Cambios de color son inmediatos o se expresan mediante la opacidad de un pseudoelemento. `motion-ui` pasa a tener `transition-property: transform, opacity`. Los cambios por teclado de alto ciclo —resaltado del combobox, segmented/radio, orden de columnas, sliders y foco— no animan. Las rutas solo animan cambios de `pathname`, nunca de query string.

| Elemento | Propiedad y comportamiento | Curva | Duración | Herramienta mínima | Movimiento reducido |
|---|---|---|---|---|---|
| Indicador de pestaña/nav | `opacity` + `scaleX(.5→1)` horizontal o `scaleY(.5→1)` en rail; texto e `aria-current` cambian sin esperar | `--ease-ui` | `--motion-base` | CSS transition en `::after` | Solo opacidad, 120 ms; sin escala |
| Cambio de ruta | Contenido entra `opacity 0→1`, `translateY(4px→0)`; shell fijo | `--ease-ui` | `--motion-base` | CSS keyframe en wrapper del `Outlet` | Opacidad 120 ms, sin desplazamiento |
| Panel/sheet/dialog | Sheet `translateY(16px→0)` + opacidad; dialog `scale(.98→1)` + opacidad; salida solo opacidad | Entrada `--ease-ui`; salida `--ease-exit` | Entrada `--motion-slow`; salida `--motion-fast` | `@starting-style` + CSS transition | Opacidad 120 ms; sin translate/scale |
| Popover/combobox/tooltip | `translateY(4px→0)` + opacidad; la posición no persigue al puntero | `--ease-ui` | `--motion-fast` | `@starting-style` | Opacidad 120 ms, sin desplazamiento |
| Feedback de toggle de capa | Thumb con `translateX`; check/halo con opacidad; estado disponible inmediato | `--ease-ui` | `--motion-fast` | CSS transition | Cambio instantáneo |
| Hover de fila/lista | Opacidad de `::before` con `background: var(--accent-soft)`; sin mover texto | `--ease-ui` | `--motion-fast` | CSS transition | Sin transición; hover estático |
| Entrada/actualización de chart | Wrapper entra opacidad + `translateY(4px)`; cambio de datos crossfade de opacidad, nunca morph de paths | Entrada `--ease-ui`; update `--ease-ui` | Entrada `--motion-chart`; update `--motion-fast` | CSS transition/keyframe; Recharts `isAnimationActive={false}` | Opacidad 120 ms; update instantáneo |
| Cámara del mapa | `easeTo` de centro/zoom, sin `flyTo` ni giro; duración común para cluster y ciudad | `--ease-ui` | `--motion-map` | MapLibre `easeTo` | `duration: 0` |
| Toast | Entra `translateY(8px→0)` + opacidad; sale solo con opacidad | Entrada `--ease-ui`; salida `--ease-exit` | Entrada `--motion-base`; salida `--motion-fast` | `@starting-style`; WAAPI solo para salida | Opacidad 120 ms, sin desplazamiento |
| Skeleton → contenido | Shimmer existente por transform; crossfade final sin animar layout | `--ease-ui` | Crossfade `--motion-base`; shimmer actual 1400 ms | CSS keyframe/transition | Shimmer detenido; crossfade 120 ms |
| Marca (touch 1 de «Soul») | Tres trazos de isobaras `translateX(0→2px→0)` una vez en hover/focus | `--ease-ui` | `--motion-slow` | CSS keyframe | Sin animación |
| Frescura de datos | Un halo con `opacity .45→0` y `scale(.8→1.15)` solo al completar refetch; jamás bucle | `--ease-ui` | `--motion-slow` | CSS keyframe | Sin halo; cambia solo el texto |
| Campo de viento | Posiciones Canvas y opacidad de streamlets; máximo 24 fps, pausa en pestaña oculta | `--ease-linear` | Ciclo `--motion-field` | Canvas 2D + `requestAnimationFrame` | Campo estático, sin `requestAnimationFrame` |

**No se justifica una librería de movimiento.** CSS cubre nueve superficies, WAAPI una salida y MapLibre/Canvas ya proporcionan sus motores. No instalar `motion.dev`, Framer Motion ni GSAP. Recharts mantiene desactivada su animación interna.

La preferencia de animación se resuelve así: `system` sigue al SO; `subtle` equivale a la columna de movimiento reducido; `off` elimina todas las transiciones y deja viento/mapas estáticos. Si el SO pide reducción, ninguna opción puede reactivar desplazamientos. `PreferencesProvider` expone el modo efectivo y pone `data-motion="full|subtle|off"` en `<html>`; las reglas de `@media (prefers-reduced-motion: reduce)` y los atributos comparten las mismas clases, no dos implementaciones.

## 4. IA de navegación

### Estructura elegida

Cuatro destinos primarios, en este orden: **Resumen `/`, Estación `/estaciones`, Sistema `/sistema`, Ajustes `/ajustes`**. El actual **Panel** deja de ser pestaña primaria y se convierte en destino secundario **Mi panel `/panel`**, enlazado desde la cabecera de Resumen y desde Ajustes → Panel personal. Su ruta, widgets y `meteoml.dashboard.v1` se conservan. Se rechaza mantener las pestañas junto a la marca: vuelve a mezclar identidad, navegación y utilidades. No se usa menú hamburguesa para destinos primarios.

- **≥1280 px:** rail fijo de 224 px a la izquierda. Marca y búsqueda arriba; cuatro enlaces verticales; unidades y tema en la parte inferior. Contenido con `margin-left: 224px`, ancho mínimo cero y `max-width: 1440px` interno.
- **768–1279 px:** cabecera sticky de dos filas: 64 px para marca/búsqueda/unidades/tema y 44 px para los cuatro enlaces centrados. Ambas filas permanecen visibles; no hay cabecera que desaparece ni cambios de altura al hacer scroll.
- **<768 px:** cabecera sticky de 56 px con marca, unidades y tema, más una segunda fila de 48 px con búsqueda a todo el ancho. Bottom nav fijo de 64 px + safe area, cuatro celdas iguales. Footer y contenido reservan `calc(var(--nav-h) + var(--safe-bottom))`.
- El activo tiene icono + texto `--fg`, fondo `--accent-soft`, indicador de 3 px en rail o 2 px horizontal, y `aria-current="page"`. Nunca se comunica solo por color. Los enlaces mantienen precarga en hover/focus.
- Búsqueda es siempre la única instancia de `StationSearch`; `/` y Ctrl/Cmd+K la enfocan y hacen `scrollIntoView`. Unidades y tema usan los controles existentes y también aparecen en Ajustes. No se duplican estados.
- Al cambiar de ruta, scroll arriba solo en navegación `PUSH`; `POP` restaura posición. Mover foco al `h1` (`tabIndex={-1}`) tras navegación, sin robar foco por cambios de filtros o ciudad.

Actualizar el token existente, no añadir otro offset:

```css
:root {
  --nav-h: 4rem;
  --safe-bottom: env(safe-area-inset-bottom, 0px);
}
```

### 1440 px — rail

```text
┌──────────────224──────────────┬──────────────────────────1216──────────────────────────┐
│  ≋ meteoml                    │ Resumen                                      Mi panel ↗ │
│                              ├───────────────────────────────────────────────────────────┤
│  ┌──────────────────────────┐│                                                           │
│  │ Buscar estación      / ⌘K││                                                           │
│  └──────────────────────────┘│                                                           │
│  ┃ Resumen                  │                                                           │
│    Estación                  │                    CONTENIDO DE RUTA                     │
│    Sistema                   │                                                           │
│    Ajustes                   │                                                           │
│                              │                                                           │
│  ─────────────────────────── │                                                           │
│  Unidades   [°C | °F]        │                                                           │
│  Tema       [☀ | ☾ | ▣]      │                                                           │
└──────────────────────────────┴───────────────────────────────────────────────────────────┘
```

### 768 px — cabecera de dos filas

```text
┌────────────────────────────────────────768────────────────────────────────────────┐
│ ≋ meteoml   [ Buscar estación…                 ]   [°C|°F]   [☀|☾|▣]          │ 64
├───────────────────────────────────────────────────────────────────────────────────┤
│                Resumen          Estación          Sistema          Ajustes        │ 44
│                ━━━━━━━                                                              │
├───────────────────────────────────────────────────────────────────────────────────┤
│                                                                                   │
│                              CONTENIDO DE RUTA                                    │
│                                                                                   │
└───────────────────────────────────────────────────────────────────────────────────┘
```

### 390 px — cabecera compacta + bottom nav

```text
┌──────────────────────────────390──────────────────────────────┐
│ ≋ meteoml                         [°C|°F]       [☀|☾|▣]      │ 56, sticky
├───────────────────────────────────────────────────────────────┤
│ [ Buscar estación…                                        / ] │ 48, sticky
├───────────────────────────────────────────────────────────────┤
│                                                               │
│                     CONTENIDO DE RUTA                         │
│                                                               │
│                 padding-bottom: nav + safe area               │
├───────────────────────────────────────────────────────────────┤
│    Resumen        Estación        Sistema        Ajustes      │ 64 + safe
│    ━━━━━━━                                                    │
└───────────────────────────────────────────────────────────────┘
```

### Archivos y contrato de implementación

`AppShell.tsx` contiene rail, cabeceras y bottom nav responsive; no crear otro shell. `app/registry.ts` añade `settingsFeature` antes del dashboard en orden de navegación; `features/dashboard/index.ts` elimina su `navItem` pero conserva la ruta. Añadir `features/settings/index.ts` y `features/settings/SettingsPage.tsx` como cuarta superficie. `OverviewPage.tsx` y Ajustes enlazan `Mi panel`. Actualizar `AppShell.test.tsx`, `registry.test.ts` y `DashboardPage.test.tsx` a la nueva IA; no se borran las pruebas de persistencia del panel.

## 5. Centro de personalización: Ajustes

Ajustes es la **última pestaña** y concentra toda preferencia persistente. Los controles rápidos de shell, mapa, gráficas y tablas siguen existiendo, pero escriben exactamente las mismas claves. Cada cambio se guarda de inmediato y muestra estado textual junto al grupo; no hay botón Guardar global. «Restablecer grupo» y «Restablecer todo» requieren confirmación inline y terminan en un solo toast. No se muestra un toast por cada pulsación.

**Todas son por dispositivo (`localStorage`).** No existe cuenta ni sincronización: ninguna preferencia es por cuenta y no se inventan endpoints. Las claves existentes no cambian de versión salvo que cambie su formato; las entradas nuevas de capas se añaden al JSON v1 conservando preferencias válidas.

| Grupo | Ajuste | Control | Valor por defecto | Dónde se aplica | Ámbito y clave |
|---|---|---|---|---|---|
| Apariencia | Tema | Segmented Claro/Oscuro/Sistema | `system` | Shell, charts, mapa, diálogos | Dispositivo · `meteoml.theme` |
| Apariencia | Acento | Tres muestras con nombre y check | `cielo` | Foco, activo, enlaces; nunca series ni rampas | Dispositivo · `meteoml.accent` |
| Apariencia | Densidad | Segmented Cómoda/Compacta | `comfortable` | Padding de Panel 20/16 px; filas desktop 44/36 px | Dispositivo · `meteoml.density` |
| Unidades | Sistema | Segmented Métrico/Imperial | `metric` | Toda cifra, eje, pin, tooltip y exportación visible | Dispositivo · `meteoml.units` |
| Movimiento | Intensidad | Segmented Sistema/Sutil/Ninguna | `system` | Todas las filas de movimiento | Dispositivo · `meteoml.motion` |
| Mapa | Mapa base | Cards Positron/Oscuro/Topográfico | `positron` si tema claro, `dark` si oscuro | `StationMap` | Dispositivo · `meteoml.basemap` |
| Mapa | Visibilidad y orden de capas | Switches + Subir/Bajar | Estaciones y viento visibles; relieve, radar, edificios y vuelos apagados | Panel de capas y Ajustes | Dispositivo · `meteoml.layers.v1` |
| Mapa | Opacidad por capa | Slider 0–100 %, paso 5 % + cifra | La `defaultOpacity` del catálogo; viento 60 % (ajustado tras verlo sobre el mapa oscuro), edificios 65 % | Capa correspondiente | Dispositivo · `meteoml.layers.v1` |
| Gráficas | Variable inicial | Segmented Temperatura/Lluvia/Viento | `temperature` | Estación sin `var` en URL; nuevos widgets | Dispositivo · `meteoml.charts.v1` |
| Gráficas | Ventana inicial | Select 24/48/72/168 h | `48` | Estación sin `hours`; nuevos widgets | Dispositivo · `meteoml.charts.v1` |
| Gráficas | Horizonte inicial | Segmented +1/+6/+24 h | `1` | Estación sin `horizon` | Dispositivo · `meteoml.charts.v1` |
| Gráficas | Intervalo del modelo | Switch | `true` | Serie de predicción cuando haya bounds | Dispositivo · `meteoml.charts.v1` |
| Tablas | Visibilidad, orden y ancho | Selector de tabla + `TableColumnsMenu` | Configuración actual; Estaciones muestra Estación, Temperatura, Tiempo, Viento y Edad | Tabla elegida | Dispositivo · claves inferiores |
| Panel personal | Widgets y orden | Añadir vista, Subir/Bajar, eliminar | Sin widgets | `/panel` | Dispositivo · `meteoml.dashboard.v1` |

`meteoml.charts.v1` contiene exactamente `{ "version": 1, "variable": "temperature", "hours": 48, "horizon": 1, "interval": true }` tras escribir sus valores. Un parámetro URL explícito siempre gana al default; modificar un control de Estación continúa escribiendo la URL, no el default global. Los widgets ya guardados conservan su configuración.

Claves de tablas ya derivadas por `tableStorageKey`: `meteoml.table.estaciones.v1`, `meteoml.table.modelos.v1`, `meteoml.table.benchmark.v1`, `meteoml.table.whatif-ciudad-temp.v1`, `meteoml.table.whatif-ciudad-rain.v1`, `meteoml.table.whatif-candidatos-temp.v1` y `meteoml.table.whatif-candidatos-rain.v1`. Reutilizar `useTableColumns`; no duplicar su editor. `meteoml.map` queda solo como entrada legacy de `use-layer-prefs.ts`, nunca como destino de escritura.

### Acentos permitidos

No hay color picker libre: estos tres pares garantizan una elección acotada. Aplicar `data-accent="cielo|oceano|teja"` en `<html>` y definir los tres pares tanto en `:root` como en `.dark`:

| Acento | Claro: `--accent` / `--accent-fg` | Oscuro: `--accent` / `--accent-fg` |
|---|---|---|
| `cielo` | `#0b76b8` / `#ffffff` | `#48b7f3` / `#04222f` |
| `oceano` | `#087f8c` / `#ffffff` | `#55d6e6` / `#062b30` |
| `teja` | `#a43d27` / `#ffffff` | `#ff9a7a` / `#38140b` |

`--accent-soft` sigue siendo `color-mix(in oklab, var(--accent) 12%, transparent)` en claro y 16 % en oscuro. La densidad y el acento no modifican colores de datos, `--obs`, `--model`, `--aemet`, semáforos ni rampas. En móvil, incluso en densidad compacta, todo objetivo interactivo conserva 44 × 44 px.

### Contratos de mapa que Ajustes debe reflejar

- Añadir `wind` y `buildings` a `LAYER_CATALOG`, `LayerRenderer` y `layer-engine.ts`; no revivir `terrain3d`. `wind` es visible por defecto, `buildings` no.
- Edificios usa el source/source-layer vectorial del basemap CARTO, `fill-extrusion`, aparición gradual entre zoom 14 y 16, altura desde los atributos del propio tile y opacidad 65 %. Con Topográfico el switch queda deshabilitado con «Disponible con Positron u Oscuro». Actualizar la prueba de `preferences.test.tsx` que antes prohibía edificios; no restaurar terreno 3D.
- Viento sustituye las flechas por un campo Canvas de streamlets interpolados de las estaciones visibles. La leyenda dice «Viento interpolado» y codifica velocidad, no tamaño de flecha. Eliminar `STATION_WIND_LAYER`, `WIND_ARROW_IMAGE` y el import `ArrowUp` cuando el campo esté activo.
- Tráfico aéreo sigue apagado y sin petición si zoom <10 o bbox >10°. Al activarlo fuera de rango, el panel muestra «Acerca el mapa para ver vuelos» y un botón «Acercar el mapa» que lleva a zoom 10 conservando el centro. Si `/api/map/aircraft` no está desplegado, muestra «Tráfico aéreo no disponible» sin ocultar el resto de capas ni reintentar en bucle.

## 6. «Soul»: once mejoras entregables por separado

Ninguna altera valores, inventa observaciones ni compite con la lectura. Toda copia usa sentence case y ninguna termina en signo de exclamación.

| # | Detalle concreto | Archivo propietario | Fila de movimiento |
|---:|---|---|---|
| 1 | Marca `≋ meteoml`: tres isobaras SVG inline responden una vez a hover/focus; en reposo son estáticas y el enlace conserva nombre accesible «MeteoML, inicio». | `frontend/src/app/AppShell.tsx` | Marca |
| 2 | El glyph de estación se eleva 2 px y muestra halo al hover/focus; selección añade check visual en el popup, no solo color. El hit area sigue siendo 44 px. | `frontend/src/styles/index.css`, `components/map/StationMap.tsx`, `StationPopup.tsx` | Hover de fila/lista |
| 3 | Skeletons con forma de isobaras y texto específico «Cargando observaciones…», «Cargando predicción…» o «Cargando capas…»; reservan las dimensiones finales. | `components/ui/Feedback.tsx` y sus llamadores existentes | Skeleton → contenido |
| 4 | Vacíos con lenguaje de observación: «Todavía no hay observaciones en esta ventana» + acción real para ampliar rango; nunca una ilustración ornamental sin salida. | `components/ui/Feedback.tsx`, `features/station/StationPage.tsx`, `features/overview/StationTable.tsx` | Skeleton → contenido |
| 5 | Tras un refetch correcto, un único pulso junto a «Actualizado a las HH:mm»; el texto de edad permanece y no hay dot infinito. | `features/overview/OverviewPage.tsx`, `hooks/useFreshness.ts`, `features/station/CurrentConditions.tsx` | Frescura de datos |
| 6 | Elegir ciudad en búsqueda o popup centra el mapa con un ease corto de 480 ms; no sobrevuela España ni cambia capas. | `components/map/StationMap.tsx`, `components/shell/StationSearch.tsx` | Cámara del mapa |
| 7 | La búsqueda muestra `<kbd>/</kbd>` y «Ctrl K»/«⌘ K» según plataforma, desaparecen al escribir y el combobox anuncia resultados; Escape devuelve foco. | `components/shell/StationSearch.tsx` | Popover/combobox/tooltip |
| 8 | Tooltip de chart con hora, serie y unidad alineados por tabulares; aparece en el punto, sin animación de persecución ni interpolación de valores. | `components/charts/ChartTooltip.tsx`, `TimeSeriesChart.tsx` | Popover/combobox/tooltip |
| 9 | Restablecer preferencias o copiar un enlace produce un toast no bloqueante «Preferencias restablecidas» / «Enlace copiado», región `aria-live="polite"` y pausa al hover/focus. | `components/ui/Feedback.tsx`, `features/settings/SettingsPage.tsx` | Toast |
| 10 | Campo de viento continuo de streamlets finos sobre el viewport, velocidad con `--wind-1…4`, opacidad 60 %, estaciones y lecturas siempre por encima. Etiqueta honesta «Viento interpolado». | Nuevo `components/map/WindFieldCanvas.tsx`; integrar en `StationMap.tsx`, `layer-catalog.ts`, `weather-icons.ts` | Campo de viento |
| 11 | Edificios 3D opcionales aportan escala urbana solo a zoom ≥14, sin sombras nuevas ni extrusión de terreno; activarlos produce feedback inmediato en la capa. | `components/map/layer-catalog.ts`, `layer-engine.ts`, `MapLayersControl.tsx` | Feedback de toggle de capa |

## 7. No objetivos y aceptación

### No objetivos

- No añadir cuentas, sincronización, backend de preferencias, SaaS, proveedores de mapas con clave ni dependencias de animación/componentes.
- No cambiar endpoints, esquemas, React Query, Recharts, MapLibre, React Router, Tailwind v4 ni la arquitectura por feature registry.
- No restaurar terreno 3D, crear un dashboard nuevo, borrar `/panel`, ni alterar `meteoml.dashboard.v1`.
- No introducir gradientes decorativos, glows, glassmorphism, cards redondeadas, ilustraciones stock, splines en series ni partículas sobre cifras.
- No animar cada control, hacer count-ups, convertir leyendas en toggles ni usar movimiento/color como único estado.
- No desplegar, empujar cambios ni consumir cuota de Netlify; todo el trabajo y validación permanece local.

### Checklist verificable en navegador

- [ ] **Fuentes:** DevTools muestra Bricolage Grotesque en marca/`h1`/`h2` y Source Sans 3 en `body`; no se renderiza Inter ni IBM Plex Sans. Solo Source Sans 3 tiene preload y no hay peticiones de fuentes a terceros.
- [ ] **Escala:** los estilos computados coinciden con 40/44, 30/36, 22/28, 16/24, 13/16, 28/32 y 12/16 px según rol; no queda ningún token de la escala anterior.
- [ ] **Cifras:** todos los contextos numéricos enumerados tienen `font-variant-numeric: tabular-nums`; al cambiar una cifra no se desplaza la columna. Fechas y decimales usan formato `es-ES`.
- [ ] **Contraste:** texto normal ≥4,5:1, texto grande ≥3:1, foco/iconos/límites interactivos ≥3:1 en claro/oscuro × tres acentos. El estado activo también se distingue por forma/texto.
- [ ] **Objetivos:** con `(pointer: coarse)`, nav, búsqueda, segmented, mapa, popup, diálogo y controles de Ajustes miden al menos 44 × 44 CSS px; foco visible nunca queda recortado.
- [ ] **Overflow:** a 360, 390, 768 y 1440 px `document.documentElement.scrollWidth <= innerWidth`; una tabla ancha desplaza solo su región etiquetada. Repetir al 200 % de zoom sin solapar nav, búsqueda ni acciones.
- [ ] **Navegación:** cada breakpoint reproduce la geometría de §4; hay exactamente cuatro destinos primarios, `aria-current="page"` correcto y `/panel` sigue abriendo los widgets guardados. El bottom nav no tapa el último elemento ni el badge.
- [ ] **Teclado:** Tab recorre todos los controles; `/` y Ctrl/Cmd+K abren/enfocan búsqueda; flechas operan segmented y combobox; Escape cierra y devuelve foco. No hay animación en highlight, reorder o slider por teclado.
- [ ] **Movimiento:** los tiempos computados son 120/180/240/320/480 ms según la tabla; no existe `transition: all`, `scale(0)`, animación de layout ni animación interna de Recharts.
- [ ] **Reducción:** con SO reducido, modo Sutil y modo Ninguna, comprobar cada fila de §3: sin translate/scale, mapa inmediato, shimmer detenido, viento estático y sin RAF decorativo.
- [ ] **Persistencia:** cambiar cada fila de §5 y recargar restaura el valor con la clave exacta; abrir otra ruta no lo duplica ni reinicia. Los defaults de chart ceden ante query params y Restablecer grupo solo borra ese grupo.
- [ ] **Viento:** el campo cubre el viewport disponible, las estaciones quedan por encima, no existe `meteoml-wind-arrow`, la leyenda indica interpolación y con movimiento reducido el campo sigue siendo legible estático.
- [ ] **Edificios/vuelos:** edificios están apagados al inicio, aparecen solo desde zoom 14 en CARTO y explican su indisponibilidad en Topográfico. Vuelos no hace request fuera de rango y ofrece «Acercar el mapa»; un backend ausente produce un estado no bloqueante.
- [ ] **Estados:** cada superficie muestra loading, empty, error y success con las primitivas de `Feedback.tsx`; skeleton y contenido no producen salto de layout y no hay spinner nuevo.
- [ ] **Consola/red:** navegar y personalizar no produce errores React/MapLibre, solicitudes de cuenta, fuentes remotas, bucles de vuelos ni dependencias nuevas. Las pruebas existentes afectadas se actualizan al nuevo comportamiento, no se relajan.
