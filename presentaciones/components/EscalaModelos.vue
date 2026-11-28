<script setup lang="ts">
// Parámetros y tokens de entrenamiento, en escala logarítmica: nuestro transformer del Quijote (libreta u06-e07:
// 1,500 pasos de 32 ventanas de 128 letras) contra GPT-3 (Brown et al., 2020), Chinchilla (Hoffmann et al., 2022)
// y Llama 3.1 405B (Grattafiori et al., 2024).
import { scaleLog } from 'd3-scale'
import datos from '../datos/u06-05.json'
const nuestro = (datos as any).comparacion.find((c: any) => c.modelo === 'transformer').param as number
const modelos = [
  { n: 'nuestro transformer', a: 'libreta del Quijote', p: nuestro, t: 1500 * 32 * 128, pt: nuestro.toLocaleString('en-US'), tt: '6.1 millones de letras' },
  { n: 'GPT-3', a: '2020', p: 175e9, t: 300e9, pt: '175,000 millones', tt: '300,000 millones' },
  { n: 'Chinchilla', a: '2022', p: 70e9, t: 1.4e12, pt: '70,000 millones', tt: '1.4 billones' },
  { n: 'Llama 3.1 405B', a: '2024', p: 405e9, t: 15.6e12, pt: '405,000 millones', tt: '15.6 billones' },
]
const W = 1180, H = 350, x0 = 250, x1 = 1170, y0 = 62, dy = 70
const x = scaleLog().domain([1e5, 1e14]).range([x0, x1])
const ticks = [1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14]
const exp = (v: number) => Math.round(Math.log10(v))
const sup = (n: number) => String(n).split('').map(c => '⁰¹²³⁴⁵⁶⁷⁸⁹'[+c]).join('')
</script>

<template>
  <svg class="grafica" :viewBox="`0 0 ${W} ${H}`">
    <g class="rejilla"><line v-for="t in ticks" :key="t" :x1="x(t)" :x2="x(t)" :y1="y0 - 14" :y2="y0 + dy * 4 - 6" /></g>
    <text v-for="t in ticks" :key="`e${t}`" :x="x(t)" :y="H - 4" text-anchor="middle">10{{ sup(exp(t)) }}</text>
    <rect :x="x0" y="6" width="18" height="18" fill="#24398A" /><text :x="x0 + 26" y="22" class="em-l">parámetros</text>
    <rect :x="x0 + 190" y="6" width="18" height="18" fill="#C9971C" /><text :x="x0 + 216" y="22" class="em-l">tokens de entrenamiento</text>
    <g v-for="(m, i) in modelos" :key="m.n">
      <text :x="x0 - 16" :y="y0 + i * dy + 16" text-anchor="end" class="em-n" :class="{ propio: i === 0 }">{{ m.n }}</text>
      <text :x="x0 - 16" :y="y0 + i * dy + 40" text-anchor="end" class="em-a">{{ m.a }}</text>
      <rect :x="x0" :y="y0 + i * dy" :width="x(m.p) - x0" height="22" fill="#24398A" />
      <text :x="x(m.p) + 8" :y="y0 + i * dy + 18" class="em-v">{{ m.pt }}</text>
      <rect :x="x0" :y="y0 + i * dy + 26" :width="x(m.t) - x0" height="22" fill="#C9971C" />
      <text :x="x(m.t) + 8" :y="y0 + i * dy + 44" class="em-v">{{ m.tt }}</text>
    </g>
  </svg>
</template>

<style scoped>
.em-l { fill: #1A2133; font-size: 18px; }
.em-n { fill: #20305A; font-size: 21px; font-weight: 700; }
.em-n.propio { fill: #D5433C; }
.em-a { fill: #5E6678; font-size: 17px; }
.em-v { fill: #1A2133; font-size: 17px; }
</style>
