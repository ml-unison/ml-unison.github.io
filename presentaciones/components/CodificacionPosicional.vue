<script setup lang="ts">
// Codificación posicional de senos y cosenos (Vaswani et al., 2017) para d = 64 y posiciones 0..49,
// calculada aquí mismo: renglón = posición p, columna = coordenada. Azul: −1; blanco: 0; dorado: +1.
// Abajo, dos coordenadas como curvas: una rápida (j = 0) y una lenta (j = 8).
const d = 64, P = 50
const pe = (p: number, k: number) => {
  const j = Math.floor(k / 2), ang = p / Math.pow(10000, (2 * j) / d)
  return k % 2 === 0 ? Math.sin(ang) : Math.cos(ang)
}
const color = (v: number) => {
  const t = Math.abs(v)
  const [r, g, b] = v < 0 ? [36, 57, 138] : [201, 151, 28]
  const m = (c: number) => Math.round(255 + (c - 255) * t)
  return `rgb(${m(r)},${m(g)},${m(b)})`
}
const W = 620, H = 470, x0 = 60, y0 = 30, cw = 8, ch = 6
const celdas: { x: number, y: number, c: string }[] = []
for (let p = 0; p < P; p++) for (let k = 0; k < d; k++) celdas.push({ x: x0 + k * cw, y: y0 + p * ch, c: color(pe(p, k)) })
const yC = 400, alto = 46
const curva = (k: number) => Array.from({ length: P }, (_, p) => `${p ? 'L' : 'M'} ${x0 + p * (d * cw) / (P - 1)} ${yC - alto * pe(p, k) * 0.9}`).join(' ')
</script>

<template>
  <svg class="grafica" :viewBox="`0 0 ${W} ${H}`">
    <rect v-for="(c, i) in celdas" :key="i" :x="c.x" :y="c.y" :width="cw + 0.3" :height="ch + 0.3" :fill="c.c" />
    <text :x="x0 + (d * cw) / 2" :y="y0 - 10" text-anchor="middle" class="cp-t">coordenada (de rápida a lenta) →</text>
    <text :x="x0 - 12" :y="y0 + (P * ch) / 2" text-anchor="middle" class="cp-t" :transform="`rotate(-90 ${x0 - 12} ${y0 + (P * ch) / 2})`">posición p →</text>
    <line :x1="x0" :y1="yC" :x2="x0 + d * cw" :y2="yC" stroke="#E2E5EC" stroke-width="1.5" />
    <path :d="curva(0)" fill="none" stroke="#24398A" stroke-width="2.5" />
    <path :d="curva(16)" fill="none" stroke="#C9971C" stroke-width="3" />
    <text :x="x0" :y="H - 4" class="cp-t" style="fill: #24398A">coordenada 0: cambia en cada posición</text>
    <text :x="x0 + d * cw" :y="H - 4" text-anchor="end" class="cp-t" style="fill: #A87C12">coordenada 16: lenta</text>
    <text :x="x0 - 6" :y="yC + 5" text-anchor="end" class="cp-t" style="font-size: 14px">p →</text>
  </svg>
</template>

<style scoped>
.cp-t { fill: #5E6678; font-size: 17px; }
</style>
