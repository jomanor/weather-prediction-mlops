# MeteoML Mapa v3 — especificación vinculante

**Estado:** aceptada para implementación local. **Ámbito:** Resumen, `StationMap`, controles de capas, campo de viento y tipografía display. Español `es-ES`, WCAG 2.2 AA, sin dependencias nuevas y sin despliegue.

Esta especificación sustituye los contratos de mapa de `ui-v2.md` §5–§6 y su elección de Bricolage Grotesque. Conserva la navegación, los tokens de superficie, las rampas de temperatura/lluvia, `meteoml.layers.v1`, MapLibre, Canvas 2D y el sistema de movimiento de `ui-v2.md` §3. La referencia de interacción es **macOS por manipulación directa**, no por translucidos: el objeto sigue al puntero, los límites tienen resistencia y el asentamiento es corto. Quedan prohibidos glassmorphism, `backdrop-blur`, gradientes, glows, sombras decorativas y animación ornamental.

## 1. Decisión y diagnóstico

El mapa deja de compartir su fila principal con una tabla y deja de contener una columna fija de controles. La primera superficie es un **mapa a todo el ancho útil**, con un sidebar de capas acoplado y redimensionable a la izquierda en pantallas grandes. La lista de estaciones pasa a una segunda fila a todo el ancho. En pantallas medianas el sidebar es un panel flotante que respeta las zonas de controles; en teléfono es una bottom sheet no modal de tres posiciones.

La decisión se apoya en el código existente:

- `OverviewPage.tsx` usa `xl:grid-cols-[minmax(0,1.6fr)_minmax(0,1fr)]`: la tabla resta al mapa entre 37 % y 40 % del ancho antes de descontar capas.
- `StationMap.tsx` monta `MapLayersPanel` como hermano del canvas; `MapLayersControl.tsx` fija esa columna y presenta todas las entradas de `LAYER_CATALOG`.
- Cada fila actual expone checkbox, Subir, Bajar y opacidad; `RampLegends` añade un bloque global desconectado de la fila que explica.
- `WindFieldCanvas.tsx` ya ofrece Canvas 2D, arrays tipados, límite de 24 fps y modo estático, pero su proyección Mercator manual no contempla bearing/pitch y el 35 % de opacidad multiplica otras transparencias.
- `StationMap.tsx` ya tiene `ResizeObserver`, `NavigationControl`, clustering y capas de estación por encima de overlays. Se conservan esos propietarios, no se crea otro mapa.

| Decisión | Alternativa rechazada | Consecuencia |
|---|---|---|
| Mapa en primera fila y estaciones debajo | Mantener mapa/tabla en dos columnas | El mapa conserva al menos 74 % del ancho útil incluso con el sidebar abierto; la tabla gana columnas útiles y scroll propio. |
| Sidebar externo al viewport, 240–420 px | Columna interna fija de 270 px o popover permanente sobre datos | Redimensionar cambia el viewport de forma deliberada; contraer deja solo 48 px. |
| Activas y catálogo | Seis checkboxes con todos sus ajustes siempre visibles | La vista inicial muestra viento y estaciones; añadir es una acción explícita y reversible. |
| Drag propio con Pointer Events y un spring pequeño | Instalar una librería DnD o de movimiento | No cambia `package.json`; las únicas animaciones son transform/opacity y hay una ruta de teclado equivalente. |
| Instrument Sans para display | Mantener Bricolage Grotesque o volver a Inter | Display más sobrio a 22–30 px; Source Sans 3 conserva UI y cifras. |

## 2. Geometría map-first

### 2.1 Contrato de página

En `OverviewPage.tsx`, la cuadrícula actual se sustituye por una sola columna: mapa primero, `StationTable` debajo, separación de 16 px. Se mantienen `PageHeader`, la línea de frescura y los dos `Panel`, pero el `PanelHeader` del mapa usa el subtítulo honesto **«Observaciones y capas meteorológicas»**. Se elimina la afirmación de que el tamaño del icono codifica viento.

Clases de contrato:

```text
Contenido:       grid grid-cols-1 items-start gap-4 px-4 sm:px-6
Panel de mapa:   overflow-hidden
Viewport:        h-[clamp(400px,58svh,520px)] sm:h-[520px]
                 xl:h-[clamp(560px,calc(100svh-260px),680px)]
Panel estaciones: min-w-0 overflow-hidden
Región de tabla: overflow-auto sm:max-h-[360px] xl:h-72
```

`MapSkeleton`, el fallback de `Suspense`, el error y el mapa ocupan exactamente el mismo viewport. La región de la tabla, no el documento, tiene scroll horizontal y vertical. En teléfono la tabla usa su altura natural para no crear dos scrolls anidados.

### 2.2 Proporciones obligatorias

Los anchos siguientes son CSS px del **viewport del mapa**, sin contar cabecera del `Panel`. Con almacenamiento vacío, el sidebar está abierto a ≥1280 px y cerrado a 768–1279 px. La anchura inicial abierta es 256 px; el rail contraído es 48 px. No hay gap entre sidebar y mapa: los separa una hairline de 1 px.

| Viewport | Cálculo del ancho útil | Controles de capas | Mapa abierto / contraído | Lista de estaciones |
|---:|---|---|---|---|
| **1440** | 1440 − 224 rail − 48 padding = **1168** | Sidebar **256 × alto del mapa**, redimensionable 240–420 | **912 / 1120**; 78,1 % / 95,9 % del ancho útil | Debajo: **1168 × 288**, scroll interno |
| **1280** | 1280 − 224 rail − 48 padding = **1008** | Sidebar **256 × alto del mapa**, redimensionable 240–420 | **752 / 960**; 74,6 % / 95,2 % | Debajo: **1008 × 288**, scroll interno |
| **768** | 768 − 48 padding = **720** | Botón 44 × 44 en `(12,12)`; panel flotante **288**, alto máximo **444** | **720 × 520** siempre; el panel no reduce el canvas | Debajo: **720**, alto máximo 360 |
| **390** | 390 − 32 padding = **358** | Botón 44 × 44; sheet de **390** de ancho y tres detentes | **358 × clamp(400, 58svh, 520)**; ≈490 con viewport de 844 | Debajo: **358**, altura natural |
| **360** | 360 − 32 padding = **328** | Igual que 390; sheet de **360** | **328 × clamp(400, 58svh, 520)** | Debajo: **328**, altura natural |

A 900 px de alto, el viewport grande mide 640 px. Con el sidebar a su máximo de 420 px, el mapa todavía mide 748 px a 1440 y 588 px a 1280: nunca vuelve al mapa de ~480 px que motiva v3.

### 2.3 Zonas que ningún panel puede tapar

- En ≥768 px, `NavigationControl` con zoom **y brújula** está abajo a la derecha, a 12 px; `ScaleControl` está abajo a la izquierda, a 12 px. La brújula restaura bearing 0 y pitch 0 al activarla.
- A 768–1279 px, el panel expandido ocupa `left:12px; top:12px; width:288px; max-height:calc(100% - 76px)`: quedan 64 px libres abajo para la escala y nunca llega a la columna de zoom.
- En <768 px, zoom/brújula van **arriba a la derecha** a 12 px; el botón Capas va arriba a la izquierda y la escala a 64 px desde arriba. El detente completo empieza como pronto 144 px por debajo del borde superior **del mapa**, por lo que tampoco tapa estos controles.
- En coarse pointer, cada botón MapLibre mide 44 × 44. La escala usa unidades métricas/imperiales de `usePreferences`, no una segunda preferencia.
- `RadarControls` se ancla abajo al centro, `left:50%; transform:translateX(-50%)`, con 12 px de margen y sin ocupar las zonas de escala/zoom. A 768–1279 px con panel abierto se limita al espacio libre a la derecha del panel; en teléfono queda por encima del detente peek.

## 3. Sidebar contraíble y redimensionable

### 3.1 Estructura y clases

`StationMap.tsx` conserva la propiedad del estado y renderiza una sola vez `MapLayersPanel` y `MobileMapLayers`. En ≥1280 px su raíz usa:

```css
.map-workspace {
  --map-layers-w: 256px;
  --map-layers-rail-w: 48px;
  display: grid;
  grid-template-columns: var(--map-layers-w) minmax(0, 1fr);
  min-width: 0;
  height: 100%;
}
.map-workspace[data-layers-open='false'] { --map-layers-w: 48px; }
.map-viewport { position: relative; min-width: 0; overflow: hidden; }
.map-layers-panel { min-width: 0; height: 100%; background: var(--panel); border-right: 1px solid var(--line); }
.map-layers-resize { position: absolute; right: -6px; top: 0; width: 12px; height: 100%; cursor: col-resize; touch-action: none; }
.map-layers-resize::after { content: ''; position: absolute; left: 5px; width: 1px; height: 100%; background: var(--line-strong); }
```

El viewport nunca tiene `min-width` implícito. No se añade otra card alrededor del sidebar. En 768–1279 px `.map-workspace` es un solo bloque y `.map-layers-panel` es el panel flotante descrito arriba. En <768 px el sidebar desktop usa `display:none`, lo que también lo saca del tab order.

### 3.2 Expandido, contraído y persistencia

- **Expandido:** track de 256 px por defecto; cabecera de 48 px con título `Capas`, botón `Añadir capa` y botón `Contraer panel de capas`. El contenido tiene 12 px de padding lateral y scroll vertical propio. El separador es visible en el borde derecho y tiene 12 px de hit area.
- **Contraído:** track de **48 px** a toda la altura. Un único botón de **44 × 44 px**, centrado a 2 px del borde superior, con icono `Layers`, `aria-label="Expandir panel de capas"`, `aria-expanded="false"` y el número textual de overlays activos debajo si hay más de uno. No quedan controles del panel expandido en el DOM accesible: se aplica `inert` además de ocultar el contenido.
- Clave exacta: **`meteoml.map.layers-ui.v1`**. Valor tras escribir: `{"version":1,"open":true,"width":256}`. Se valida versión, booleano y número finito; width se limita a 240–420. JSON corrupto usa defaults sin bloquear el mapa.
- La lectura es lazy antes del primer paint. El default `open` es `matchMedia('(min-width:1280px)').matches`; width 256. La posición de la sheet móvil no se guarda y al recargar empieza cerrada.
- La escritura de width/open ocurre en `pointerup`, doble clic o pulsación de teclado, nunca en cada `pointermove`. Un fallo de `localStorage` conserva el estado en memoria, igual que `use-layer-prefs.ts`.

### 3.3 Resize directo

1. El gesto empieza solo en `.map-layers-resize`, botón primario e `isPrimary`. El handler hace `preventDefault()`, `stopPropagation()` y `setPointerCapture(pointerId)`; el `pointerdown` no puede llegar al canvas ni panear el mapa.
2. `pointermove` calcula `startWidth + clientX - startX`. Entre 240 y 420 el borde sigue al puntero 1:1. Fuera de rango solo el exceso se multiplica por 0,35 y se limita a 16 px de rubber-band; el valor lógico permanece limitado.
3. Cada movimiento escribe únicamente `--map-layers-w` en la raíz y programa un `requestAnimationFrame` compartido. Dentro de ese frame se ejecuta **una sola llamada** `map.resize()` y se actualiza `aria-valuenow`; los eventos adicionales del mismo frame no programan otro. El `ResizeObserver` existente usa el mismo scheduler para no duplicar llamadas.
4. No hay transición de width/grid durante el arrastre. En `pointerup` se quita rubber-band, se fija el valor limitado, se persiste una vez y se libera captura. `pointercancel` restaura la anchura inicial del gesto; no escribe preferencias.
5. **Doble clic** en el separador restaura 256 px. Teclado: `←/→` −/+16 px, `Shift+←/→` −/+32 px, `Home` 240, `End` 420, `Enter` o `Space` contrae. El separador es `role="separator"`, `aria-orientation="vertical"`, `aria-label="Anchura del panel de capas"`, `aria-valuemin={240}`, `aria-valuemax={420}` y `aria-valuenow` actual.
6. Hover y foco muestran `cursor:col-resize` y la hairline en `--accent`; durante el gesto `document.body` conserva ese cursor. Se restaura al terminar o cancelar.

Contraer/expandir cambia el track una sola vez y llama `map.resize()` en el siguiente RAF. **No se anima width ni grid**: el contenido saliente hace `translateX(0→-16px)` + opacidad en 120 ms con `--ease-exit`; el entrante hace `translateX(-16px→0)` + opacidad en 240 ms con `--ease-ui`. El rail usa solo opacidad + `translateX(-4px→0)` en 180 ms. Este es un cambio de tamaño iniciado por el usuario, no CLS involuntario.

### 3.4 Camino de teclado

Con el panel abierto, el orden DOM es: botón Contraer → tabs Activas/Catálogo → filas activas → `Añadir capa` → selector Mapa base → separador → canvas MapLibre → zoom/brújula. `Escape` desde el panel lo contrae y devuelve foco al botón del rail. `Enter` en el rail expande y devuelve foco a Contraer. El canvas mantiene flechas de pan y `+/-` de zoom; la tabla ofrece una alternativa de teclado equivalente para abrir cualquier estación.

## 4. Catálogo, capas activas y ajustes

### 4.1 Componentes y datos

Se reorganiza `MapLayersControl.tsx` sin duplicar la lógica entre desktop y móvil:

| Nombre | Propietario y responsabilidad |
|---|---|
| `MapLayersPanel` | Sidebar/rail, tabs, resize y persistencia de `meteoml.map.layers-ui.v1`. |
| `MobileMapLayers` | Botón y sheet no modal, detentes, foco y cierre. |
| `LayerSettings` | Composición compartida de `ActiveLayerList`, `LayerCatalogue` y selector de base; recibe `idPrefix`. |
| `ActiveLayerList` | Solo `LayerPref.visible === true`, orden visual de arriba abajo y estaciones fijadas. |
| `LayerRow` | Fila arrastrable, disclosure de ajustes, estados inline y leyenda propia. |
| `LayerCatalogue` | Solo capas disponibles (`visible === false`), acción Añadir y disponibilidad. |
| `LayerLegend` | Rampa y descripción de una sola capa; sustituye `RampLegends` global. |

`MapLayersControlProps` añade `onReorder(id: string, beforeId: string | null): void`. `use-layer-prefs.ts` añade `reorder`, que realiza **una** actualización del array bottom→top y una escritura de `meteoml.layers.v1`; `onMove` se conserva para Alt+↑/↓. Estaciones permanece `userToggle:false`, siempre arriba y fuera del orden de overlays. No se crea otro store ni otro formato de preferencias de capa.

### 4.2 Vista por defecto y primeros diez segundos

La cabecera contiene tabs reales **«Activas»** y **«Catálogo»** con patrón APG: flechas cambian tab, Home/End van a extremos y Tab entra en su panel. El botón primario **«Añadir capa»** selecciona Catálogo y enfoca el primer botón Añadir disponible.

Con preferencias limpias, Activas muestra únicamente:

1. **Viento interpolado**, fila de 40 px desktop/48 px touch, cerrada.
2. **Estaciones**, con texto `Siempre visibles`, sin drag, eye ni opacidad; su leyenda sigue disponible bajo demanda.
3. Botón **Añadir capa** y selector **Mapa base**.

En diez segundos la persona ve el mapa, reconoce el campo como interpolado y entiende dónde añadir. No ve cinco capas apagadas, doce flechas, seis sliders ni una leyenda global. Catálogo muestra Relieve, Relieve topográfico, Radar de lluvia, Edificios 3D y Tráfico aéreo, cada uno con nombre, una frase de 12/16 px y botón **«Añadir»** de 32 px desktop/44 px touch. No hay buscador para cinco elementos.

Al añadir: `onVisibleChange(id,true)` una vez, la capa aparece en el mapa, la fila de catálogo sale de disponibles y el foco pasa al siguiente Añadir. Una región `aria-live="polite"` anuncia `«Radar de lluvia añadida»`; la sheet no se cierra. El botón **«Ver capas activas»** vuelve a Activas y enfoca la nueva fila, inicialmente expandida si necesita explicar zoom/indisponibilidad. Si no quedan disponibles: **«Todas las capas están activas»**.

En una fila activa, el chevron **«Ajustes de [capa]»** revela en este orden: opacidad, leyenda, nota/estado y **«Ocultar capa»**. Ocultar devuelve la capa al catálogo sin borrar su opacidad ni orden relativo; el foco pasa a Añadir capa y se anuncia la acción. No hay confirmación para una acción reversible. Los cambios de capa no cierran el panel ni cambian el basemap.

### 4.3 Opacidad y orden

- Opacidad: slider 0–100 %, paso 5 %, con salida tabular `60 %`; nombre `Opacidad de [capa]`, altura 24 px desktop/44 px touch. Los cambios visuales son inmediatos y no animados. Viento parte de 60 % en preferencias nuevas; una preferencia guardada por el usuario conserva su valor.
- El orden visual es superior→inferior; `meteoml.layers.v1` sigue siendo inferior→superior. Estaciones queda fijada encima. El drag solo cambia overlays activos y no reordena entradas ocultas de forma visible.
- Se puede arrastrar desde el asa de 32 × 40 px (44 × 48 touch) o desde la superficie no interactiva del nombre. Nunca desde switch, chevron, slider, leyenda, nota o botón. El asa usa `GripVertical`, `cursor:grab`, `touch-action:none`; al arrastrar, `cursor:grabbing`.
- **Alt+↑/↓** sobre el asa o la fila mueve una posición, evita el scroll y anuncia `«[Capa], posición N de M»`. Home/End no se secuestran. No hay animación para este reorder de alto ciclo.

### 4.4 Drag de filas, indicador y FLIP acotado

1. `pointerdown` válido guarda `pointerId`, `clientY`, índice y geometrías en refs. Tras superar 4 px, hace `preventDefault()`, `stopPropagation()`, captura el puntero y aplica `data-dragging="true"` mediante una sola actualización React de inicio.
2. La fila conserva su hueco, se eleva visualmente con `z-index`, fondo `--panel`, borde de 1 px `--line-strong` y `shadow-ui` (0 1 px 2 px), nunca glow. Solo ella recibe `transform:translate3d(0,dy,0)` en cada `pointermove`; sin easing mientras sigue al dedo.
3. Una línea independiente `.map-layer-drop-indicator` de **2 px**, `--accent`, se posiciona también por `translate3d` en el hueco destino. No se reordenan nodos ni se miden todos los rects en cada evento. El exceso sobre primero/último usa factor 0,35 y máximo 24 px.
4. Durante el gesto no hay `setState` por frame: posición e indicador viven en refs/estilos DOM. En `pointerup` se calcula el destino desde la última posición en ref y se llama `onReorder` **una vez**. Escape y `pointercancel` restauran sin commit.
5. Al soltar, la fila arrastrada asienta de su transform actual a 0 en **180 ms `--ease-ui`**. Para las demás filas solo se permite FLIP después del commit: medir `getBoundingClientRect()` antes/después una vez, aplicar la inversa `translateY(oldY-newY)`, forzar un único RAF y transicionar a `translateY(0)` en 180 ms. Nada de animar height/top ni FLIP en cada `pointermove`.
6. En `data-motion="subtle"`, `off` o SO reducido, el arrastre 1:1 sigue siendo funcional pero indicador y fila cambian sin transición; el commit es inmediato.

## 5. Bottom sheet móvil draggable

`MobileMapLayers` conserva `SHEET_ID="map-layers-sheet"`, el botón Capas, Escape y retorno de foco. La sheet es **no modal** (`role="dialog"`, `aria-label="Capas del mapa"`, sin `aria-modal`): el mapa y sus controles visibles siguen siendo accesibles, no hay backdrop que los bloquee. Escape o Cerrar devuelven foco al botón Capas.

### 5.1 Detentes y geometría

La sheet tiene ancho 100 %, borde superior de 1 px `--line`, `border-radius:4px 4px 0 0`, fondo opaco `--panel` y `shadow-sheet` existente. Su borde inferior queda en `calc(var(--nav-h) + var(--safe-bottom))`. La posición se calcula respecto al mapa real, no se presupone que el mapa empiece en el píxel cero de la ventana:

```css
/* Se actualiza al abrir y en scroll/resize, coalescido a un RAF. */
--map-sheet-top: max(144px, calc(var(--map-viewport-top) + 144px));
```

`--map-viewport-top` es `map.getContainer().getBoundingClientRect().top` en px. Así el detente completo comienza bajo la fila de controles del mapa aunque `PageHeader` o el shell ocupen la parte superior. Las alturas visibles son:

| Detente | Altura visible | Contenido |
|---|---:|---|
| **Peek** | **144 px**, limitado a la altura full | Handle 24 px, cabecera 44 px y resumen Activas/Añadir de 76 px. |
| **Half** | **`min(clamp(320px, 50svh, 480px), altura full)`** | Lista activa o catálogo con scroll interno. Valor inicial al abrir. |
| **Full** | **`calc(100svh - var(--nav-h) - var(--safe-bottom) - var(--map-sheet-top))`** | Todo el contenido; deja visibles Capas, escala y zoom/brújula. |

La caja tiene la altura full reservada y los detentes se obtienen únicamente cambiando `transform:translateY(...)`; no se transiciona height. `overflow:hidden` recorta el contenido bajo peek y el contenido de half/full usa `overflow-y:auto; overscroll-behavior:contain; -webkit-overflow-scrolling:touch`. El momentum nativo se permite solo en ese scroll.

El handle tiene 44 px de hit area, una marca visual de 36 × 4 px `--line-strong`, `cursor:ns-resize` y `touch-action:none`. Es `role="slider"`, `aria-label="Altura del panel de capas"`, `aria-orientation="vertical"`, `aria-valuemin={0}`, `aria-valuemax={2}`, `aria-valuenow` 0/1/2 y `aria-valuetext="Reducida|Media|Completa"`. `↑/↓` cambia un detente, Home peek, End full. Escape y el botón Cerrar son el equivalente de dismissal por teclado.

### 5.2 Gesto, velocidad y snap

- Solo el handle inicia resize/dismiss; el contenido conserva `touch-action:pan-y`. En `pointerdown`: botón primario, `preventDefault`, `stopPropagation`, captura. El mapa no recibe el gesto.
- Durante el movimiento, translate sigue al puntero sin curva. El rubber-band por encima de full es 0,35 del exceso, máximo 32 px; por debajo de peek, máximo 48 px. Se guardan muestras de los últimos 120 ms en un ring buffer para velocidad en px/ms.
- Al soltar, velocidad >0,65 px/ms baja un detente y <−0,65 sube uno; si la velocidad es menor se elige el detente más cercano. Desde peek, desplazamiento >64 px **o** velocidad descendente >0,70 px/ms cierra. Un gesto lento que no cruza umbral vuelve a peek.
- El snap y el cierre usan el spring de §7, con asentamiento típico de 240 ms y tope 320 ms. La posición final/detente se guarda en React una vez en `pointerup`; durante el spring solo se escribe transform. No hay inercia libre después del snap.
- Con movimiento reducido, el gesto sigue siendo directo y el snap es instantáneo. No se ejecuta spring ni RAF de asentamiento.

## 6. Leyenda por capa

Cada `LayerRow` contiene su propia leyenda bajo un botón **«Leyenda»** con `aria-expanded` y `aria-controls`; cerrada por defecto en todos los breakpoints. No existe `RampLegends` global y la leyenda nunca funciona como toggle de visibilidad.

Peso visual:

```text
Contenedor: border-top border-line/60, margin-top 8, padding-top 8; sin fondo/card.
Título:     Source Sans 3 600, text-label 13/16, color --fg-3.
Rampa:      4 px de alto, rounded-chip, cuatro/siete segmentos según catálogo.
Valores:    Source Sans 3 tabular, text-caption 12/16, --fg-3; sin bold.
Ayuda:      text-caption 12/16, --fg-3, máximo dos líneas; nunca solo color.
```

La fila y el título dicen **«Viento interpolado»**. Su leyenda muestra `0`, `5`, `10`, `15`, `20+ km/h` y la frase **«Estimación a partir de observaciones de estaciones; no mide el viento en cada punto»**. La rampa y el canvas comparten `MAP_WIND_DOMAIN=[0,20]`; no se promete precisión puntual. Estaciones conserva su leyenda de temperatura con el mismo tratamiento.

## 7. Movimiento directo y helper sin dependencias

Se añade un único helper en **`frontend/src/lib/spring.ts`**, sin framework ni loop cuando no hay animación:

```ts
interface SpringOptions {
  from: number
  to: number
  velocity?: number       // unidades/ms; sheet: px/ms
  stiffness?: number      // default 500
  damping?: number        // default 45, prácticamente crítico con mass 1
  mass?: number           // default 1
  onUpdate: (value: number) => void
  onSettled?: () => void
}
interface SpringAnimation { cancel(): void }
function animateSpring(options: SpringOptions): SpringAnimation
```

Integración con RAF, paso fijo de 1/120 s, delta real limitado a 32 ms y condición de reposo `abs(value-to)<0,1 && abs(velocity)<0,01`. El destino se escribe exactamente al terminar; `cancel()` detiene RAF. El snap termina normalmente en ~240 ms y se fuerza al destino a 320 ms como máximo. Se usa **solo** para sheet. Filas y entradas de sidebar usan CSS `--ease-ui`, 180/240 ms; el seguimiento de puntero jamás usa spring.

Presupuesto por gesto:

| Fase | Permitido | Prohibido/deferido |
|---|---|---|
| `pointermove` de fila o sheet | Calcular delta/velocidad en refs; escribir `transform` de elemento e indicador | React state por frame, persistencia, reorder del array, medir todo el layout, `map.resize()` |
| `pointermove` de resize | Escribir `--map-layers-w`; un RAF pendiente con un `map.resize()` | React state por frame, CSS transition de width, más de un resize por frame |
| `pointerup` | Un commit React, un reorder/detente/width, una escritura localStorage y asentamiento | Bucle de eventos sintéticos o actualizaciones por cada posición intermedia |
| Scroll de listas | Momentum nativo y `overscroll-behavior:contain` | Física de scroll propia |

Todo `pointerdown` de resize, reorder o handle hace `stopPropagation` y captura solo después de superar el umbral cuando hay que preservar un clic. `touch-action:none` se limita al asa/separador, nunca a panel completo ni mapa. Un drag iniciado en un panel no cambia center/zoom/bearing del mapa.

## 8. Viento legible y proyección correcta

### 8.1 Rampa, trazo y opacidad

Se conservan `--wind-1…4`, `MAP_WIND_DOMAIN` y `rampStep`, pero se sustituyen los valores por una rampa con contraste útil. El color codifica velocidad; **el ancho es constante** para no añadir una segunda magnitud visual.

| Paso | Velocidad | Claro (`positron`/topo) | Oscuro (`dark`) |
|---|---|---|---|
| `--wind-1` | 0 ≤ v < 5 km/h | `#33445f` | `#8b9bb4` |
| `--wind-2` | 5 ≤ v < 10 km/h | `#2b4f6c` | `#a4b6ca` |
| `--wind-3` | 10 ≤ v < 15 km/h | `#174c6c` | `#bfd0df` |
| `--wind-4` | v ≥ 15 km/h; >20 limitado | `#083f59` | `#dce8f2` |

- Opacidad default de capa: **60 %**, controlable 0–100. El stroke usa `globalAlpha=1`; no se vuelve a multiplicar por 0,75/0,85. La opacidad CSS no reinicia partículas.
- `lineWidth=1,25` CSS px, `lineCap='round'`, máximo 1 000 streamlets, 24 fps, DPR ≤1,5 y `MAX_PIXEL_STEP=4`. Sin blur, glow, gradiente ni color de acento.
- La advección conserva `ADVECTION_SCALE=8` y el ciclo de 12 s. En movimiento de cámara o reducción se dibuja un campo estático nítido, no una acumulación de trails.
- `WindFieldCanvas` permanece `pointer-events:none`, sobre basemap y bajo estaciones, popups, escala y controles. Ocultar limpia el bitmap, no deja un frame congelado.

### 8.2 Estaciones por encima del campo

Las capas existentes `STATION_HALO_LAYER`, `STATION_SELECTED_LAYER` y `STATION_POINTS_LAYER` se ajustan, sin introducir pins DOM paralelos:

- Halo: círculo opaco `--panel`, **28 px de diámetro** (`circle-radius:14`), borde 1,5 px `--line-strong`. El weather glyph mide **20 × 20 px**, opacidad 1, color por temperatura y halo `--fg` de 1 px para que también se distingan los amarillos.
- Selección: anillo de **34 px**, 2 px `--accent`, sin glow. Hover/focus puede elevar el glyph 2 px según ui-v2, sin cambiar su posición geográfica.
- `STATION_CLEAR_RADIUS_PX` pasa a **20 px**: se limpian 40 px de campo alrededor de cada estación, usando la misma proyección de cámara que los glyphs. El campo nunca atraviesa el disco.
- El hit tolerance sigue siendo 22 px alrededor, es decir **44 × 44 px**. Clusters y `icon-allow-overlap` existentes se conservan; estaciones siempre se dibuja después del Canvas y de todos los overlays.

### 8.3 Bearing, pitch, move y resize

Se elimina la proyección manual `center + mercatorY` como vía de render. La referencia es la cámara de MapLibre:

1. Semillas y reproyecciones usan `map.unproject`/`map.project`, incluidos bearing y pitch. Cada vértice de streamline estática se proyecta con la cámara actual; una estación y su disco de limpieza usan el mismo punto proyectado.
2. En `movestart` (pan, zoom, rotate o pitch): cancelar RAF, poner `moving=true` y hacer `clearRect` completo inmediatamente. No se reutiliza el bitmap anterior ni se hace fade durante la cámara.
3. En cada `move`, sincronizar tamaño/centro y dibujar el campo estático con la cámara actual. En `moveend`, reproyectar, dibujar una vez y reanudar advección solo si el modo efectivo es `full` y la pestaña es visible.
4. En `resize`, `ResizeObserver` y cambio DPR: cancelar frame, dimensionar backing store a `round(cssSize*dpr)`, restablecer transform, limpiar y redibujar desde coordenadas geográficas. Nunca escalar el bitmap antiguo.
5. Al cambiar basemap/tema, releer `--wind-*`, limpiar y redibujar; `themeKey` no conserva colores del tema anterior. Al ocultar pestaña se cancela RAF; al volver se reinicia sin delta acumulado.
6. `subtle`, `off` y SO reducido producen streamlines estáticas y **cero RAF decorativo**. Rotate/pitch/resize siguen actualizando ese único frame estático.

## 9. Auditoría tipográfica

**Bricolage Grotesque deja de ser la display.** Su voz editorial era útil para diferenciar un dashboard, pero sus terminales y proporciones variables llaman demasiado la atención a 22–30 px en una herramienta map-first. El atlas ya tiene identidad en datos, hairlines y marca; un panel inspirado en manipulación directa necesita titulares más quietos. Mantenerla solo en marca dejaría una tercera familia para una palabra y no justifica su descarga.

Usar **Instrument Sans Variable**, SIL OFL, autoalojada:

| Rol | Familia y peso | Escala | Uso |
|---|---|---|---|
| Marca/h1 | Instrument Sans 650 | h1 30/36; marca 16/24 | `meteoml`, título de ruta; tracking h1 −0,020 em |
| h2 | Instrument Sans 600 | 22/28 | `PanelHeader`, Capas y grupos; tracking −0,010 em |
| UI/body/label/caption | Source Sans 3 400/600 | Escala ui-v2 | Controles, catálogo, estados, leyendas y lectura |
| Cifras | Source Sans 3 600 + `.nums` | Según contexto | Opacidad, velocidad, escala, temperaturas, tooltips y tablas |
| Técnico | IBM Plex Mono 400/500/600 | Existente | ICAO, identificadores, coordenadas y código; no leyendas generales |

Archivo: `frontend/public/fonts/instrument-sans-latin-var.woff2`, bloque Google Fonts `/* latin */` de `Instrument Sans:wdth,wght@75..100,400..700`, ejes `wdth,wght`, normal únicamente. Licencia `OFL-InstrumentSans.txt` junto a la fuente. `@font-face` usa `font-display:swap`, `format('woff2-variations')` y el `unicode-range` latin existente. `--font-display` pasa a `'Instrument Sans', 'Source Sans 3', ui-sans-serif, system-ui, sans-serif`; se elimina `font-optical-sizing:auto` salvo que la fuente entregada incluya realmente `opsz`.

Solo Source Sans 3 conserva preload. Instrument Sans carga bajo demanda. Tras migrar referencias se eliminan Bricolage, su preload y su licencia; no se deja alias. No se piden fuentes a terceros en runtime. Inter se rechaza porque repite una UI neutra y no aporta un rol distinto de Source Sans 3.

## 10. Estados y movimiento

| Estado | Qué ve y qué puede hacer | Fila de `ui-v2.md` §3 |
|---|---|---|
| **Vacío de estaciones** | Basemap operativo, mensaje inline **«Todavía no hay observaciones en esta ventana»**, sin streamlets ni glyphs inventados. Viento indica `Sin datos de viento`; la tabla usa `EmptyState` y el catálogo sigue disponible. | **Skeleton → contenido** al sustituir carga; sin animación del vacío. |
| **Carga inicial** | `MapSkeleton` con exactamente el tamaño final y texto **«Cargando observaciones…»**; sidebar reserva cabecera, una fila y botón Añadir. Tabla con `TableSkeleton` de su altura final. No spinner nuevo. | **Skeleton → contenido**: shimmer por transform, crossfade 180 ms. |
| **Error de observaciones/mapa** | Basemap y controles permanecen; se limpian datos no actuales. Aviso inline **«No se pudieron cargar las observaciones»** + **«Reintentar»**. Un fallo de overlay dice **«No se pudo cargar esta capa»** solo en su fila y no bloquea las demás. | **Skeleton → contenido** si sustituye carga; **Feedback de toggle de capa** para el estado inline. |
| **Vuelos fuera de rango** | Al activar Tráfico aéreo su fila queda expandida: **«Acerca el mapa para ver vuelos»** + botón **«Acercar el mapa»**. No se emite request con zoom <10 o bbox >10°. El botón conserva centro y lleva a zoom 10. | **Cámara del mapa** para `easeTo` 480 ms; **Feedback de toggle de capa** para el mensaje. |
| **Sin vuelos o feed ausente** | En rango y sin resultados: **«Sin vuelos en esta vista»**. Backend ausente: **«Tráfico aéreo no disponible»**, sin retry en bucle y sin ocultar otras capas. | **Feedback de toggle de capa**, cambio inmediato. |
| **Edificios con Topográfico** | En catálogo, Añadir deshabilitado y nota **«Disponible con Positron u Oscuro»**. Si ya estaba activo al cambiar base, la fila permanece con esa nota, no renderiza edificios y conserva sus ajustes para volver a CARTO. | **Feedback de toggle de capa**, sin animación de extrusión. |
| **Movimiento reducido / desactivado** | Viento estático legible, cámara instantánea, shimmer detenido, sin translate/scale decorativo ni spring/FLIP. Drag 1:1, sliders y reorder siguen funcionando; sheet encaja al detente de inmediato. | Columna **Movimiento reducido** de todas las filas; especialmente **Campo de viento**, **Panel/sheet/dialog** y **Cámara del mapa**. |
| **Capa añadida/visible** | La capa aparece de inmediato, fila anunciada por live region y mapa conserva centro/zoom. No hay toast por cada acción. | **Feedback de toggle de capa** 120 ms; **Panel/sheet/dialog** solo si cambia la superficie. |

## 11. Checklist de aceptación en navegador

### Geometría y overflow

- [ ] Con almacenamiento vacío, DevTools confirma a **1440**: mapa 912 px, sidebar 256 px, estaciones 1168 × 288; a **1280**: 752/256/1008 × 288. Al contraer: mapas 1120 y 960, rail 48.
- [ ] A **768**: mapa 720 × 520, botón 44 × 44, panel flotante 288 y alto ≤444; a **390**: mapa 358 × fórmula 58svh; a **360**: mapa 328. La sheet ocupa el ancho del viewport y sus tres alturas coinciden con §5, medidas desde el borde superior real del mapa.
- [ ] En 360, 390, 768, 1280 y 1440, `document.documentElement.scrollWidth <= innerWidth`. Repetir al 200 % de zoom y con la leyenda más larga abierta. Solo tabla/lista/sheet desplazan su propia región.
- [ ] Los rects de sidebar/panel/sheet no intersectan zoom, brújula ni escala en abierto, contraído, resize extremo y los tres detentes. RadarControls tampoco los tapa.
- [ ] Skeleton, error y éxito tienen idéntico viewport; `PerformanceObserver` registra CLS ≤0,02 sin interacción. Abrir, cerrar y redimensionar no desplaza `PageHeader` ni nav y no produce saltos al recargar preferencias.

### Sidebar, drag y persistencia

- [ ] El separador arrastra de 240 a 420 px, el borde sigue al puntero, doble clic restaura 256 y `←/→`, Shift, Home/End/Enter funcionan. `meteoml.map.layers-ui.v1` restaura open/width tras recargar; JSON corrupto no rompe el mapa.
- [ ] Durante resize hay como máximo un `map.resize()` por RAF y cero commits React por `pointermove`. En filas/sheet solo cambian transforms hasta `pointerup`; React Profiler no registra un commit por frame.
- [ ] Arrastrar una fila produce estado `data-dragging`, shadow-ui, indicador de 2 px y drop en una sola operación. La fila sigue 1:1, rubber-band no supera 24 px y FLIP dura 180 ms solo al soltar. Escape/pointercancel no cambian el orden.
- [ ] Un drag que empieza en separador, asa o handle no modifica `map.getCenter()`, zoom ni bearing. Cursores `col-resize`, `grab/grabbing` y `ns-resize` aparecen y se restauran.
- [ ] Peek/half/full encajan sin animar height; umbral/velocidad cierran solo desde peek. El contenido tiene momentum nativo, el mapa no se mueve y la sheet no tapa controles superiores.

### Teclado y lector de pantalla

- [ ] Recorrido completo: Contraer → tabs con flechas → asa de fila → Alt+↑/↓ → Ajustes → slider con flechas → Leyenda → Añadir → Mapa base → separador → canvas → zoom/brújula. Foco visible ≥2 px y nunca recortado.
- [ ] Añadir anuncia la capa y mueve foco al siguiente disponible; Ver activas enfoca la nueva fila; Ocultar devuelve foco a Añadir. No quedan controles ocultos en tab order.
- [ ] En móvil, handle anuncia Reducida/Media/Completa y responde a flechas/Home/End; Escape/Cerrar devuelven foco a Capas. La tabla permite abrir las 14 estaciones sin depender de glyphs de canvas.
- [ ] Tabs, disclosures, slider, separador y sheet usan los roles/estados APG indicados; `aria-expanded`, `aria-controls`, `aria-valuenow/text` y live regions están sincronizados al terminar cada acción.

### Datos, viento y estados

- [ ] La vista inicial solo lista Viento interpolado y Estaciones; no hay checkboxes inactivos, flechas Subir/Bajar, sliders siempre visibles ni `RampLegends` global. Añadir/ocultar usa `meteoml.layers.v1` y no cierra la sheet.
- [ ] Las cuatro leyendas/valores de viento y el canvas usan bins 0–5, 5–10, 10–15 y 15–20+ km/h. Texto normal ≥4,5:1, texto grande ≥3:1 y foco/iconos/límites ≥3:1 en ambos temas. Los cuatro pasos de viento, compuestos al 60 % sobre el fondo base plano correspondiente, alcanzan ≥3:1.
- [ ] Streamlets miden 1,25 px, sin doble alpha; glyph 20 px dentro de disco 28 px, selección 34 px, clearing 40 px y hit area 44 px. Las 14 estaciones permanecen distinguibles sobre el campo en claro y oscuro.
- [ ] Con bearing 45° y pitch 60°, estaciones y discos no se separan; pan/zoom/rotate/pitch/resize no deja trails ni proyección vieja. Tras resize, backing store = CSS × DPR limitado y no hay errores MapLibre/React.
- [ ] En SO reducido, Sutil y Ninguna no hay RAF de viento, spring ni FLIP; el campo estático sigue visible y rotate/resize lo actualiza.
- [ ] Se fuerzan empty/loading/error, vuelos fuera de rango/sin feed y edificios+topo: aparecen exactamente las acciones y copias de §10, sin requests fuera de presupuesto ni reintentos en bucle.

### Sistema

- [ ] Instrument Sans aparece solo en marca/h1/h2; Source Sans 3 en UI y cifras; IBM Plex Mono solo técnico. No hay Bricolage/Inter/IBM Plex Sans ni fuentes remotas en runtime.
- [ ] No existe `transition:all`, animación de width/height/top/left, glassmorphism, blur, gradiente, glow ni sombra nueva. `package.json` y lockfile no añaden dependencias.
- [ ] Las pruebas afectadas se actualizan al comportamiento v3; `npx vitest run`, `npm run typecheck`, `npm run lint` y `npm run build` se ejecutan desde `frontend/` antes de dar por terminada la implementación.
