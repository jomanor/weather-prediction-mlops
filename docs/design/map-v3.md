# MeteoML Mapa v3 / Atlas 3D WebGL2

**Estado:** implementado y verificado en Fase 2 (2026-12-17). **Ámbito:** Resumen (`/`), `StationMap`, `MapStudioDock`, `MapScaleBar`, motores atmosféricos WebGL2 3D y red nacional de 54 estaciones oficiales + 120 ciudades en vivo. Español `es-ES`, WCAG 2.2 AA, cero dependencias nuevas.

Esta especificación describe el lienzo 100 % full-bleed con `MapStudioDock` y `MapScaleBar` flotantes (sin sidebar lateral en flujo). Conserva los tokens de superficie (`DESIGN.md` / `index.css`), las rampas cuantitativas, `meteoml.layers.v1`, MapLibre GL JS v5 y el motor de física `lib/spring.ts`.

## 1. Geometría full-bleed y controles flotantes

- **Lienzo sin columnas laterales**: `.map-workspace` usa `display: block; position: relative; width: 100%; min-width: 0; height: 100%` y `.map-viewport` ocupa el 100 % del ancho y alto disponibles en todos los breakpoints (sin reglas `--map-layers-w`).
- **Cabecera compacta en `/`**: `OverviewPage.tsx` muestra una barra de control compacta con extremos nacionales clicables (`Máx`, `Mín`, `Viento`), estado de actualización y enlace al registro de modelos, maximizando el alto del lienzo (`clamp(420px,62dvh,560px)` en móvil hasta `clamp(620px,calc(100dvh_-_156px),780px)` en `xl`). Debajo del mapa se renderiza `StationTable` (5 columnas: `Estación`, `Temp.`, `Lluvia prev.`, `Viento`, `Último dato`) con reordenación directa por arrastre de encabezados y redimensionado de bordes.
- **`MapStudioDock` (escritorio `md+`)**: rail compacto de iconos rápidos a la izquierda + estudio flotante arrastrable (`Estudio de capas`) con 3 pestañas:
  1. **Capas**: tarjetas visuales en 2 columnas agrupadas por categoría (`Atmósfera`, `Superficies`, `Sinóptico`, `ML`, `Contexto`). Las capas cuantitativas de relleno comparten `exclusiveGroup: 'surface'` (solo una activa a la vez: `thermal`, `apparent`, `humidity`, `barometric`, `ml-skill`, `ml-rain`) mientras las capas atmosféricas, sinópticas y de contexto se combinan libremente.
  2. **Escena**: modo `2D / 3D` (inclinación 55° + edificios 3D), mapa base (`Claro` / `Oscuro` / `Voyager`), auto-inclinación urbana, desvío de viento entre edificios, vista previa de regímenes meteorológicos (`En vivo`, `Lluvia`, `Tormenta`, `Niebla`, `Nubes`, `Nieve`, `Sol`) y presets de cámara (`Iberia`, `Canarias`, `Madrid 3D`, `Barcelona 3D`, `Bilbao 3D`, `Sevilla 3D`).
  3. **Orden**: lista arrastrable de capas activas (reordenación Z con FLIP limpio y `Alt + ↑/↓`) y deslizador de opacidad por capa (paso 5 %).
- **`MapScaleBar` (escala de color flotante)**: muestra la escala cuantitativa activa (temperatura, sensación, humedad, tendencia ΔP, residuo ML / MAE convertido a °F en imperial, probabilidad de lluvia ML o viento) con indicador de cursor posicionado exclusivamente por GPU `transform: translate3d(...)` (0 reflows por fotograma).
- **`MobileMapLayers` (`< md`)**: bottom sheet no modal de tres detentes (`Peek`, `Half`, `Full`) sobre `lib/spring.ts` (`1/240 s`, `projectMomentum`, `rubberband`).
- **Higiene de ventanas flotantes**: `MapStudioDock`, `MapScaleBar` y `StationPopup` observan el tamaño del contenedor (`ResizeObserver` + `window.resize`) y re-acotan sus coordenadas al montar y redimensionar para no perderse nunca fuera del viewport; todos los manejadores de arrastre usan `touch-none` y limpian en `onLostPointerCapture`.

## 2. Zonas HUD y coordinación de Escape

- **Arriba izquierda**: rail rápido / `MapStudioDock` flotante y sonda atmosférica `AtmosphericProbe` (coordenadas `40,42° N · 3,70° O`, temperatura, viento, presión, rocío y delta ML actualizados por refs en rAF sin re-renderizados React).
- **Arriba derecha**: presets `Iberia` / `Canarias`, píldora `2D / 3D` y acceso directo `Campo ML`.
- **Abajo izquierda / centro / derecha**: `ScaleControl` + `MapScaleBar`, docks contextuales (`MlHorizonControls` para `+1h..+24h` y `RadarControls` de 44 px) y `NavigationControl` con zoom y brújula.
- **Prioridad cooperativa de `Escape`**: nunca se secuestra la fase de captura. El orden estricto de cierre es: Paleta de comandos (`StationSearch`, `data-command-palette-open="true"`) > modal superior (`DraggableDialog`, `[role="dialog"][aria-modal="true"]`) > ventana de atajos (`KeyboardShortcutsWindow`) > `StationPopup` / ciudad en vivo.

## 3. Catálogo de 16 capas interactivas + estaciones (`LAYER_CATALOG`)

Almacenamiento único `meteoml.layers.v1` (sincronizado en vivo con la paleta `Cmd/Ctrl+K` vía `MAP_LAYER_TOGGLE_EVENT` aplicando `exclusiveGroup: 'surface'`). Al cambiar de mapa base, `StationMap` llama a `map.setStyle(url, { diff: false })` y sincroniza mediante `styleReadyRef` + listener persistente `style.load` para preservar todas las capas WebGL2 y estaciones incluso con teselas en descarga.

- **Visibles por defecto**: `wind` (`Viento vivo 3D`, WebGL2), `weather-fx` (`Clima en vivo`, WebGL2), `spain-live` (`Red España · 120 ciudades`, Open-Meteo), y `stations` (`Estaciones`, 54 estaciones oficiales, fijada arriba).
- **Superficies exclusivas (`exclusiveGroup: 'surface'`)**: `thermal` (`Campo térmico` + isotermas 2 °C), `apparent` (`Sensación térmica`), `humidity` (`Humedad y rocío`), `barometric` (`Tendencia 3 h ΔP`), `ml-skill` (`Diagnóstico ML`: residuo ΔT / MAE vs AEMET + anillos IC 80 %), `ml-rain` (`Prob. lluvia ML`).
- **Atmósfera, sinóptico y contexto combinables**: `clouds` (`Nubes volumétricas`, WebGL2), `radar` (`Radar de lluvia`, RainViewer crossfade multi-source), `terminator` (`Día / Noche solar` NOAA), `isobars` (`Isobaras hPa` + centros `A`/`B`), `buildings` (`Edificios 3D` desde zoom 13), `hillshade` (`Relieve DEM`), `topo-relief` (`Topográfico`) y `aircraft` (`Tráfico aéreo` OpenSky con extrapolación cinemática a 30 fps y estelas de 30 s).

## 4. Motores WebGL2 nativos y física de movimiento

1. **`WindGlLayer` (`wind-advection.ts`, `wind-gl-layer.ts`, `urban-wind-grid.ts`)**: motor SoA RK2 sin asignaciones (900 filamentos, 14 pasos) con `renderingMode: '3d'`, deflexión aerodinámica alrededor de huellas de edificios 3D en zoom urbano (protegida con `Number.isFinite`), restauración estricta de `depthMask`/`depthFunc(LEQUAL)` y VAO aislado, pausa/reanudación en `visibilitychange` y líneas de corriente estáticas (0 rAF) bajo movimiento reducido.
2. **`CloudsGlLayer` (`clouds-gl-layer.ts`) y `WeatherFxGlLayer` (`weather-gl-layer.ts`, `weather-field.ts`)**: texturas RGBA8 compactas (`< 4 KB` actualizadas solo cada 5 min o al cambiar vista previa) con **advección periódica dual-phase flow-map** (`fract(uTime / PERIOD)` + fase desplazada `+ 0.5` con peso triangular `abs(2.0 * phase - 1.0)` y envolvente temporal acotada) para eliminar distorsión de cizalladura Jacobiana tras horas de uso continuo.
3. **`ScalarGlLayer` + `spatial-field.ts` + `contour-engine.ts`**: análisis objetivo Barnes sobre Iberia + Baleares + Canarias con atenuación `smoothstep` sobre el mar, proyección inversa exacta de latitud Mercator en fragment shader, crossfade de 220 ms entre horizontes y contornos Marching Squares + 2 pasadas Chaikin.
4. **Resiliencia de datos en vivo**: `spain-live.ts` integra el feed de 120 ciudades (`/api/v1/map/spain-live`) evitando cachear respuestas degradadas vacías (`degraded && features.length === 0`); `weather-icons.ts` genera glyphs SVG puros sin `react-dom/server`.
5. **Física de muelle (`lib/spring.ts`)**: paso fijo `1/240 s`, conversión `px/ms -> px/s`, `projectMomentum` y `rubberband` compartido por bottom sheets móviles y ventanas espaciales.

## 5. Criterios de verificación

- `cd frontend && npx tsc -b --noEmit && npx tsc --noEmit && npx oxlint src vite.config.ts && npx vitest run && npm run build`: `0` errores, `0` avisos, `0` hits de `transition-all` en CSS de producción y `<= 2` enlaces `modulepreload` en `dist/index.html`.
- El lienzo del mapa abarca 100 % del ancho del contenedor en escritorio (1440/1280) y móvil (390) con `document.documentElement.scrollWidth <= innerWidth`.
- Cambiar mapa base (`Claro` ↔ `Oscuro` ↔ `Voyager`) y alternar capas durante la carga de teselas mantiene intactas las 4 capas WebGL2, las 54 estaciones y las 120 ciudades en vivo.
- En movimiento reducido (`subtle`, `off` o preferencia del SO) no se ejecutan bucles rAF decorativos ni muelles y el viento se mantiene legible en líneas estáticas.
