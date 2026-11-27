<script setup lang="ts">
// BLEU en el conjunto de prueba por longitud de la oración en español, para los traductores del ejemplo 8
// (sin atención, atención aditiva, producto punto). modelos: qué curvas dibujar.
// Datos: herramientas/laminas/u06_06.py → presentaciones/datos/u06-06.json (clave longitud).
import { scaleLinear, scalePoint } from 'd3-scale'
import { line } from 'd3-shape'
import datos from '../datos/u06-06.json'
const props = withDefaults(defineProps<{ modelos?: string[] }>(), { modelos: () => ['sin'] })
const L = (datos as any).longitud
const info: Record<string, { c: string, t: string }> = {
  sin: { c: '#6B7385', t: 'sin atención' },
  aditiva: { c: '#24398A', t: 'aditiva' },
  producto: { c: '#D5433C', t: 'producto punto' },
}
const W = 700, H = 400, m = { l: 60, r: 130, t: 24, b: 92 }
const x = scalePoint<string>().domain(L.grupos).range([m.l + 30, W - m.r - 10])
const y = scaleLinear().domain([0, 70]).range([H - m.b, m.t])
const d = (k: string) => line<number>().x((_, i) => x(L.grupos[i])!).y(v => y(v))(L[k])!
// etiquetas al final de cada curva, de arriba abajo y separadas al menos 20 px (las cifras cambian al reentrenar)
const etiquetaY = (() => {
  const ultimo = (k: string) => y(L[k][L[k].length - 1]) + 6
  const orden = [...props.modelos].sort((a, b) => ultimo(a) - ultimo(b))
  const pos: Record<string, number> = {}
  orden.forEach((k, i) => { pos[k] = i === 0 ? ultimo(k) : Math.max(ultimo(k), pos[orden[i - 1]] + 20) })
  return pos
})()
</script>

<template>
  <svg class="grafica" :viewBox="`0 0 ${W} ${H}`">
    <line v-for="v in [0, 20, 40, 60]" :key="v" :x1="m.l" :x2="W - m.r" :y1="y(v)" :y2="y(v)" stroke="#E2E5EC" />
    <text v-for="v in [0, 20, 40, 60]" :key="'t' + v" :x="m.l - 10" :y="y(v) + 6" text-anchor="end" class="eje">{{ v }}</text>
    <text :x="m.l - 46" :y="m.t - 6" class="eje">BLEU</text>
    <g v-for="(g, i) in L.grupos" :key="g">
      <text :x="x(g)" :y="H - m.b + 24" text-anchor="middle" class="eje">{{ g }}</text>
      <text :x="x(g)" :y="H - m.b + 46" text-anchor="middle" class="eje" style="font-size: 14px; fill: #8A91A0">{{ L.oraciones[i].toLocaleString('en-US') }}</text>
    </g>
    <text :x="(m.l + W - m.r) / 2" :y="H - 12" text-anchor="middle" class="eje">palabras de la oración en español (abajo: cuántas oraciones de prueba)</text>
    <g v-for="k in props.modelos" :key="k">
      <path :d="d(k)" fill="none" :stroke="info[k].c" stroke-width="3" />
      <circle v-for="(v, i) in L[k]" :key="i" :cx="x(L.grupos[i])" :cy="y(v)" r="4.5" :fill="info[k].c" />
      <text :x="x(L.grupos[L.grupos.length - 1])! + 12" :y="etiquetaY[k]" class="etiqueta" :style="{ fill: info[k].c }">{{ info[k].t }}</text>
    </g>
  </svg>
</template>

<style scoped>
.eje { fill: #5E6678; font-size: 16px; }
</style>
