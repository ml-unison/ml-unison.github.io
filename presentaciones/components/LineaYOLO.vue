<script setup lang="ts">
// Diez años de YOLO: cada versión en la fecha de su primera publicación (arXiv o lanzamiento), con la idea
// principal que agregó, coloreada por quién la hizo. Fuentes: los artículos de cada versión, la documentación de
// Ultralytics y la revisión de Sapkota et al., «YOLO advances to its genesis», Artif. Intell. Rev. 58:274 (2025).
const W = 1180, H = 380, EJE = 170
const x = (a: number) => 70 + (a - 2015) * (W - 140) / 11.3
const equipos: Record<string, { c: string, t: string }> = {
  redmon: { c: '#20305A', t: 'Redmon y Farhadi' },
  wang: { c: '#496EA5', t: 'C.-Y. Wang, H.-Y. M. Liao y colegas' },
  ultra: { c: '#A87C12', t: 'Ultralytics' },
  otros: { c: '#D5433C', t: 'otros grupos' },
}
// nivel: dónde va la etiqueta (positivo arriba del eje, negativo abajo)
const versiones = [
  { v: 'YOLO', a: 2015.45, e: 'redmon', idea: 'rejilla, una pasada', n: 1 },
  { v: 'v2', a: 2016.95, e: 'redmon', idea: 'cajas ancla', n: -1 },
  { v: 'v3', a: 2018.3, e: 'redmon', idea: 'tres escalas', n: 1 },
  { v: 'v4', a: 2020.3, e: 'wang', idea: 'aumento «mosaico»', n: 1 },
  { v: 'v5', a: 2020.45, e: 'ultra', idea: 'PyTorch, fácil de usar', n: -1 },
  { v: 'v6', a: 2022.38, e: 'otros', idea: 'Meituan, para la industria', n: -2 },
  { v: 'v7', a: 2022.6, e: 'wang', idea: 'reparametrización', n: 1 },
  { v: 'v8', a: 2023.03, e: 'ultra', idea: 'sin anclas', n: 2 },
  { v: 'v9', a: 2024.15, e: 'wang', idea: 'GELAN', n: -1 },
  { v: 'v10', a: 2024.4, e: 'otros', idea: 'Tsinghua: sin NMS', n: 1 },
  { v: 'YOLO11', a: 2024.75, e: 'ultra', idea: 'más ligera', n: -2 },
  { v: 'v12', a: 2025.13, e: 'otros', idea: 'con atención', n: 2 },
  { v: 'YOLO26', a: 2026.04, e: 'ultra', idea: 'sin NMS ni DFL', n: -1 },
]
const alto = (n: number) => EJE - n * 62
const ancla = (a: number) => (a > 2025.6 ? 'end' : a < 2015.8 ? 'start' : 'middle')
</script>

<template>
  <svg class="grafica" :viewBox="`0 0 ${W} ${H}`">
    <line :x1="x(2015)" :x2="x(2026.3)" :y1="EJE" :y2="EJE" stroke="#8A91A0" stroke-width="2" />
    <g v-for="a in [2016, 2018, 2020, 2022, 2024, 2026]" :key="a">
      <line :x1="x(a)" :x2="x(a)" :y1="EJE - 6" :y2="EJE + 6" stroke="#8A91A0" stroke-width="2" />
      <text :x="x(a)" :y="EJE + (a === 2020 || a === 2024 ? -12 : 26)" text-anchor="middle" class="ly-a">{{ a }}</text>
    </g>
    <g v-for="v in versiones" :key="v.v">
      <line :x1="x(v.a)" :x2="x(v.a)" :y1="EJE" :y2="alto(v.n) + (v.n > 0 ? 10 : -40)" :stroke="equipos[v.e].c" stroke-width="1.5" stroke-dasharray="3 3" />
      <circle :cx="x(v.a)" :cy="EJE" r="7" :fill="equipos[v.e].c" stroke="#FFFFFF" stroke-width="2" />
      <text :x="x(v.a)" :y="alto(v.n) - (v.n > 0 ? 20 : -10)" :text-anchor="ancla(v.a)" class="ly-v" :style="{ fill: equipos[v.e].c }">{{ v.v }}</text>
      <text :x="x(v.a)" :y="alto(v.n) + (v.n > 0 ? 2 : 32)" :text-anchor="ancla(v.a)" class="ly-i">{{ v.idea }}</text>
    </g>
    <g v-for="(e, k, i) in equipos" :key="k" :transform="`translate(${[70, 300, 640, 820][i]}, ${H - 10})`">
      <circle cx="0" cy="-6" r="7" :fill="e.c" />
      <text x="14" y="0" class="ly-i">{{ e.t }}</text>
    </g>
  </svg>
</template>

<style scoped>
.ly-a { fill: #8A91A0; font-size: 16px; }
.ly-v { font-size: 22px; font-weight: 700; }
.ly-i { fill: #5E6678; font-size: 17px; }
</style>
