<script setup lang="ts">
// Histograma, sobre las 256 unidades de la LSTM, del valor promedio de su compuerta de olvido f en validación
// (25,600 posiciones), antes y después de entrenar. Datos: clave lstm_dentro de herramientas/laminas/u06_05.py.
import { scaleLinear } from 'd3-scale'
import datos from '../datos/u06-05.json'
const D = (datos as any).lstm_dentro
const H0 = D.hist_olvido
const W = 620, H = 380, m = { l: 60, r: 20, t: 30, b: 70 }
const x = scaleLinear().domain([0, 1]).range([m.l, W - m.r])
const y = scaleLinear().domain([0, 130]).range([H - m.b, m.t])
const ancho = (x(0.05) - x(0)) / 2 - 1
const barras = H0.ent.map((n: number, i: number) => ({ x0: H0.bordes[i], ini: H0.ini[i], ent: n }))
</script>

<template>
  <svg class="grafica" :viewBox="`0 0 ${W} ${H}`">
    <Ejes :x="x" :y="y" :x-ticks="[0, 0.25, 0.5, 0.75, 0.9, 1]" :y-ticks="[0, 40, 80, 120]" x-titulo="promedio de la compuerta de olvido f de la unidad" y-titulo="número de unidades" />
    <rect :x="x(0.9)" :y="m.t" :width="x(1) - x(0.9)" :height="H - m.b - m.t" fill="#FBF6E6" />
    <g v-for="(b, i) in barras" :key="i">
      <rect :x="x(b.x0) + 1" :y="y(b.ini)" :width="ancho" :height="y(0) - y(b.ini)" fill="#8A91A0" />
      <rect :x="x(b.x0) + 1 + ancho" :y="y(b.ent)" :width="ancho" :height="y(0) - y(b.ent)" fill="#24398A" />
    </g>
    <text :x="x(0.52) + 14" :y="y(118)" text-anchor="start" class="etiqueta" style="fill: #6B7385">sin entrenar</text>
    <text :x="x(0.9) - 8" :y="y(75)" text-anchor="end" class="etiqueta" style="fill: #24398A">entrenada</text>
    <text :x="x(0.95)" :y="m.t + 18" text-anchor="middle" class="etiqueta" style="fill: #A87C12; font-size: 17px">f &gt; 0.9</text>
  </svg>
</template>
