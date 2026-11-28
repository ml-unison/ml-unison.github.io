<script setup lang="ts">
// Ley de escala de Kaplan et al. (2020): pérdida de prueba (nats por token) contra parámetros sin contar los
// encajes, L(N) = (N_c / N)^α con N_c = 8.8 × 10¹³ y α = 0.076, ajustada con modelos de ~10³ a 1.5 × 10⁹
// parámetros (línea continua); la parte punteada es extrapolación. En escala log–log es una recta.
import { scaleLog } from 'd3-scale'
const Nc = 8.8e13, a = 0.076
const L = (N: number) => (Nc / N) ** a
const W = 620, H = 380, m = { l: 70, r: 20, t: 16, b: 58 }
const x = scaleLog().domain([1e3, 1e12]).range([m.l, W - m.r])
const y = scaleLog().domain([1.3, 7.5]).range([H - m.b, m.t])
const recta = (n0: number, n1: number) => `M ${x(n0)} ${y(L(n0))} L ${x(n1)} ${y(L(n1))}`
const xt = [1e3, 1e6, 1e9, 1e12]
const xl = ['mil', 'un millón', 'mil millones', 'un billón']
const yt = [1.5, 2, 3, 4, 6]
const gpt3 = 175e9
</script>

<template>
  <svg class="grafica" :viewBox="`0 0 ${W} ${H}`">
    <g class="rejilla">
      <line v-for="t in xt" :key="t" :x1="x(t)" :x2="x(t)" :y1="m.t" :y2="H - m.b" />
      <line v-for="t in yt" :key="`y${t}`" :x1="m.l" :x2="W - m.r" :y1="y(t)" :y2="y(t)" />
    </g>
    <text v-for="(t, i) in xt" :key="`l${t}`" :x="x(t)" :y="H - m.b + 26" text-anchor="middle">{{ xl[i] }}</text>
    <text :x="(m.l + W - m.r) / 2" :y="H - 6" text-anchor="middle" class="eje-t">parámetros N</text>
    <text v-for="t in yt" :key="`v${t}`" :x="m.l - 10" :y="y(t) + 6" text-anchor="end">{{ t }}</text>
    <text :x="16" :y="(m.t + H - m.b) / 2" text-anchor="middle" class="eje-t" :transform="`rotate(-90 16 ${(m.t + H - m.b) / 2})`">pérdida</text>
    <path :d="recta(1e3, 1.5e9)" stroke="#24398A" stroke-width="4" fill="none" />
    <path :d="recta(1.5e9, 1e12)" stroke="#24398A" stroke-width="3" stroke-dasharray="8 7" fill="none" />
    <circle :cx="x(gpt3)" :cy="y(L(gpt3))" r="7" fill="#C9971C" />
    <text :x="x(gpt3) + 6" :y="y(L(gpt3)) + 34" text-anchor="end" class="ley-a">GPT-3: lo que predice la recta</text>
    <text :x="x(1e5) + 14" :y="y(L(1e5)) - 12" class="ley-a" style="fill: #24398A">medido</text>
  </svg>
</template>

<style scoped>
.ley-a { fill: #1A2133; font-size: 17px; }
.eje-t { fill: #5E6678; font-size: 18px; }
</style>
