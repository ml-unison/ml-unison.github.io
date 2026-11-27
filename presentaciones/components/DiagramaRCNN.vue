<script setup lang="ts">
// Cómo trabajan R-CNN, Fast R-CNN y Faster R-CNN, dibujado sobre la foto de la calle Matamoros (ejemplo 5).
// Redibujado a partir de las figuras de Girshick et al. (2014), Girshick (2015) y Ren et al. (2015).
//   variante = 'rcnn'   : propuestas en la foto → cada recorte, deformado a 224 × 224, pasa por la red → SVM
//   variante = 'fast'   : la foto pasa UNA vez por la red → las propuestas se recortan del mapa de atributos (7 × 7)
//   variante = 'faster' : igual que Fast, pero las propuestas las da una red sobre el mismo mapa (anclas)
// Las cajas «propuestas» son ilustrativas: las cajas crudas de YOLO26n antes de la NMS (libreta del ejemplo 5).
import datos from '../datos/u06-04.json'
const props = withDefaults(defineProps<{ variante?: 'rcnn' | 'fast' | 'faster' }>(), { variante: 'rcnn' })
const D = (datos as any).deteccion
const F = D.fotos[1]
const AN = Number(F.ancho), AL = Number(F.alto)
const W = 1180, H = 430
const GRIS = '#8A91A0', AZUL = '#24398A', ROJO = '#D5433C', DORADO = '#C9971C', TINTA = '#1A2133'

// foto a la izquierda
const fx = 0, fw = 300, fh = fw * AL / AN, fy = (H - fh) / 2 - 10, s = fw / AN
// tres objetos de ejemplo: el primero de cada clase
const clases = ['auto', 'persona', 'autobús']
const colores = [AZUL, ROJO, DORADO]
const ejemplos = clases.map(c => F.detecciones.find((d: any) => d.clase === c)).filter(Boolean)
const propuestas = (D.nms.crudas as any[]).slice(0, 45).map(c => c.caja)
const enFoto = (c: number[]) => ({ x: fx + c[0] * s, y: fy + c[1] * s, w: (c[2] - c[0]) * s, h: (c[3] - c[1]) * s })

// filas de la derecha (una por objeto)
const filaY = [70, 200, 330]

// mapa de atributos (Fast y Faster)
const mw = 200, mh = mw * AL / AN, mx = 600, my = (H - mh) / 2 - 10, sm = mw / AN
const celda = mw / 25                                      // rejilla gruesa, solo para que se vea (la real: salto 16)
const enMapa = (c: number[]) => ({ x: mx + c[0] * sm, y: my + c[1] * sm, w: (c[2] - c[0]) * sm, h: (c[3] - c[1]) * sm })
// anclas en una posición del mapa (sobre el autobús): 3 tamaños × 3 proporciones
const bus = ejemplos[2] ? enMapa(ejemplos[2].caja) : { x: mx + 100, y: my + 50, w: 40, h: 40 }
const ax = mx + Math.floor((bus.x + bus.w / 2 - mx) / celda + 0.5) * celda, ay = my + Math.floor((bus.y + bus.h / 2 - my) / celda + 0.5) * celda
const anclas = [22, 38, 58].flatMap(t => [[1, 1], [1.4, 0.7], [0.7, 1.4]].map(([a, b]) => ({ w: t * a, h: t * b })))

// pila de capas convolucionales (cuadros decrecientes, como en las otras figuras)
const pila = (x0: number, yc: number, lados: number[], paso: number) =>
  lados.map((l, k) => ({ x: x0 + k * paso, y: yc - l / 2, l }))
const pilaChica = (x0: number, yc: number) => pila(x0, yc, [62, 54, 46, 38, 30], 34)
const pilaGrande = pila(322, H / 2 - 10, [150, 128, 106, 84, 64], 46)
</script>

<template>
  <svg class="grafica" :viewBox="`0 0 ${W} ${H}`">
    <defs>
      <marker id="rcnn-flecha" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">
        <path d="M0,0 L10,5 L0,10 z" fill="#8A91A0" />
      </marker>
    </defs>

    <!-- la foto -->
    <image :href="F.imagen" :x="fx" :y="fy" :width="fw" :height="fh" />
    <text :x="fx" :y="fy - 12" class="rc-t">la foto</text>
    <g v-if="props.variante === 'rcnn'">
      <rect v-for="(c, i) in propuestas" :key="'p' + i" :x="enFoto(c).x" :y="enFoto(c).y" :width="enFoto(c).w" :height="enFoto(c).h"
            fill="none" stroke="#FFFFFF" stroke-width="1" stroke-opacity="0.8" />
      <text :x="fx" :y="fy + fh + 28" class="rc-n">~2,000 regiones propuestas</text>
      <text :x="fx" :y="fy + fh + 50" class="rc-n">(búsqueda selectiva, sin red)</text>
    </g>
    <rect v-for="(e, i) in ejemplos" :key="'e' + i" :x="enFoto(e.caja).x" :y="enFoto(e.caja).y" :width="enFoto(e.caja).w" :height="enFoto(e.caja).h"
          fill="none" :stroke="colores[i]" stroke-width="3" />

    <!-- ===== R-CNN: cada región, por separado, por toda la red ===== -->
    <g v-if="props.variante === 'rcnn'">
      <g v-for="(e, i) in ejemplos" :key="'r' + i">
        <line :x1="enFoto(e.caja).x + enFoto(e.caja).w" :y1="enFoto(e.caja).y + enFoto(e.caja).h / 2" x2="352" :y2="filaY[i]"
              :stroke="colores[i]" stroke-width="1.5" stroke-dasharray="4 4" />
        <!-- recorte deformado a un cuadrado -->
        <svg x="360" :y="filaY[i] - 45" width="90" height="90" :viewBox="`${e.caja[0]} ${e.caja[1]} ${e.caja[2] - e.caja[0]} ${e.caja[3] - e.caja[1]}`" preserveAspectRatio="none">
          <image :href="F.imagen" x="0" y="0" :width="AN" :height="AL" />
        </svg>
        <rect x="360" :y="filaY[i] - 45" width="90" height="90" fill="none" :stroke="colores[i]" stroke-width="3" />
        <line x1="458" :y1="filaY[i]" x2="490" :y2="filaY[i]" stroke="#8A91A0" stroke-width="1.5" marker-end="url(#rcnn-flecha)" />
        <rect v-for="(p, k) in pilaChica(500, filaY[i])" :key="k" :x="p.x" :y="p.y" :width="p.l" :height="p.l" fill="#FFFFFF" :stroke="GRIS" stroke-width="2" />
        <line x1="672" :y1="filaY[i]" x2="702" :y2="filaY[i]" stroke="#8A91A0" stroke-width="1.5" marker-end="url(#rcnn-flecha)" />
        <circle v-for="j in 4" :key="'o' + j" cx="716" :cy="filaY[i] - 37 + j * 15" r="5.5" fill="#FFFFFF" :stroke="GRIS" stroke-width="2" />
        <line x1="732" :y1="filaY[i]" x2="762" :y2="filaY[i]" stroke="#8A91A0" stroke-width="1.5" marker-end="url(#rcnn-flecha)" />
        <text x="772" :y="filaY[i] - 6" class="rc-s" :style="{ fill: colores[i] }">SVM: «{{ e.clase }}»</text>
        <text x="772" :y="filaY[i] + 20" class="rc-n">+ corrección de la caja</text>
      </g>
      <text x="360" y="22" class="rc-t">224 × 224</text>
      <text x="510" y="22" class="rc-t">red de ImageNet</text>
      <text x="700" y="22" class="rc-t">atributos</text>
      <text x="360" :y="H - 8" class="rc-n">… y así para cada una de las 2,000 regiones: 2,000 pasadas por la red por foto</text>
    </g>

    <!-- ===== Fast y Faster: una pasada, recortes del mapa ===== -->
    <g v-else>
      <line :x1="fx + fw + 6" :y1="fy + fh / 2" :x2="312" :y2="fy + fh / 2" stroke="#8A91A0" stroke-width="1.5" marker-end="url(#rcnn-flecha)" />
      <rect v-for="(p, k) in pilaGrande" :key="k" :x="p.x" :y="p.y" :width="p.l" :height="p.l" fill="#FFFFFF" :stroke="GRIS" stroke-width="2" />
      <text x="322" :y="fy - 12" class="rc-t">red de ImageNet, una vez</text>
      <line x1="572" :y1="H / 2 - 10" x2="592" :y2="H / 2 - 10" stroke="#8A91A0" stroke-width="1.5" marker-end="url(#rcnn-flecha)" />

      <!-- mapa de atributos: la foto «borrosa» con su rejilla -->
      <image :href="F.imagen" :x="mx" :y="my" :width="mw" :height="mh" opacity="0.28" preserveAspectRatio="none" />
      <line v-for="k in 24" :key="'mv' + k" :x1="mx + k * celda" :x2="mx + k * celda" :y1="my" :y2="my + mh" stroke="#B8BECB" stroke-width="0.6" />
      <line v-for="k in Math.floor(mh / celda)" :key="'mh' + k" :y1="my + k * celda" :y2="my + k * celda" :x1="mx" :x2="mx + mw" stroke="#B8BECB" stroke-width="0.6" />
      <rect :x="mx" :y="my" :width="mw" :height="mh" fill="none" :stroke="GRIS" stroke-width="2" />
      <text :x="mx" :y="my - 12" class="rc-t">mapa de atributos</text>
      <text :x="mx" :y="my + mh + 26" class="rc-n">50 × 37 posiciones, 512 canales</text>

      <g v-for="(e, i) in ejemplos" :key="'f' + i">
        <rect :x="enMapa(e.caja).x" :y="enMapa(e.caja).y" :width="enMapa(e.caja).w" :height="enMapa(e.caja).h" fill="none" :stroke="colores[i]" stroke-width="2.5" />
        <line :x1="enMapa(e.caja).x + enMapa(e.caja).w" :y1="enMapa(e.caja).y + enMapa(e.caja).h / 2" x2="908" :y2="filaY[i]"
              :stroke="colores[i]" stroke-width="1.5" stroke-dasharray="4 4" />
        <!-- RoI pooling: rejilla fija de 7 × 7 -->
        <rect v-for="q in 49" :key="q" :x="916 + ((q - 1) % 7) * 10" :y="filaY[i] - 35 + Math.floor((q - 1) / 7) * 10" width="10" height="10"
              :fill="colores[i]" :fill-opacity="0.15 + 0.5 * (((q * 37 + i * 11) % 13) / 13)" stroke="#FFFFFF" stroke-width="1" />
        <line x1="994" :y1="filaY[i]" x2="1020" :y2="filaY[i]" stroke="#8A91A0" stroke-width="1.5" marker-end="url(#rcnn-flecha)" />
        <text x="1028" :y="filaY[i] - 6" class="rc-s" :style="{ fill: colores[i] }">«{{ e.clase }}»</text>
        <text x="1028" :y="filaY[i] + 20" class="rc-n">+ caja corregida</text>
      </g>
      <text x="908" y="22" class="rc-t">recorte del mapa, 7 × 7</text>

      <!-- Fast: las propuestas siguen viniendo de afuera -->
      <text v-if="props.variante === 'fast'" :x="fx" :y="fy + fh + 28" class="rc-n">propuestas: búsqueda selectiva</text>
      <text v-if="props.variante === 'fast'" :x="fx" :y="fy + fh + 50" class="rc-n">(fuera de la red, ~2 s por foto)</text>

      <!-- Faster: anclas sobre el mapa -->
      <g v-if="props.variante === 'faster'">
        <rect v-for="(a, k) in anclas" :key="'a' + k" :x="ax - a.w / 2" :y="ay - a.h / 2" :width="a.w" :height="a.h"
              fill="none" stroke="#1A2133" stroke-width="1.2" stroke-dasharray="3 2" />
        <circle :cx="ax" :cy="ay" r="3.5" fill="#1A2133" />
        <text :x="mx" :y="my + mh + 50" class="rc-n" style="fill: #1A2133">red de propuestas: en cada</text>
        <text :x="mx" :y="my + mh + 72" class="rc-n" style="fill: #1A2133">posición, 9 anclas → ¿objeto?</text>
      </g>
    </g>
  </svg>
</template>

<style scoped>
.rc-t { fill: #20305A; font-size: 20px; font-weight: 700; }
.rc-s { font-size: 21px; font-weight: 700; }
.rc-n { fill: #5E6678; font-size: 17px; }
</style>
