<script setup lang="ts">
// Autoatención sobre una oración: cada palabra (abajo, como consulta) reparte su peso entre todas las palabras
// de la misma oración (arriba, como claves y valores). Los pesos están puestos a mano para ilustrar; no salen
// de un modelo. Clic en una palabra de abajo para cambiar la consulta.
import { ref } from 'vue'
const palabras = ['el', 'gato', 'que', 'vimos', 'ayer', 'duerme']
// pesos[i][j]: cuánto atiende la palabra i a la palabra j (cada renglón suma 1)
const pesos = [
  [0.30, 0.55, 0.05, 0.04, 0.03, 0.03],
  [0.25, 0.30, 0.08, 0.07, 0.05, 0.25],
  [0.05, 0.60, 0.15, 0.15, 0.03, 0.02],
  [0.04, 0.35, 0.20, 0.20, 0.18, 0.03],
  [0.03, 0.05, 0.05, 0.60, 0.25, 0.02],
  [0.05, 0.62, 0.04, 0.06, 0.03, 0.20],
]
const props = withDefaults(defineProps<{ consulta?: number }>(), { consulta: 5 })
const q = ref(props.consulta)
const W = 760, H = 380, yK = 70, yQ = 300
const x = (i: number) => 70 + i * 124
</script>

<template>
  <svg class="grafica" :viewBox="`0 0 ${W} ${H}`">
    <text :x="20" :y="yK - 44" class="aa-et">claves y valores</text>
    <text :x="20" :y="yQ + 72" class="aa-et">consultas (clic para cambiar)</text>
    <path v-for="(w, j) in palabras" :key="'l' + j"
          :d="`M ${x(q)} ${yQ - 24} C ${x(q)} ${(yQ + yK) / 2}, ${x(j)} ${(yQ + yK) / 2}, ${x(j)} ${yK + 24}`"
          fill="none" stroke="#C9971C" :stroke-width="1 + 22 * pesos[q][j]" :opacity="0.3 + 0.7 * pesos[q][j]" class="aa-t" />
    <g v-for="(w, j) in palabras" :key="'k' + j">
      <rect :x="x(j) - 54" :y="yK - 22" width="108" height="44" rx="8" fill="#EFF2F9" stroke="#24398A" stroke-width="2" />
      <text :x="x(j)" :y="yK + 8" text-anchor="middle" class="aa-w">{{ w }}</text>
      <text :x="x(j)" :y="yK + 50" text-anchor="middle" class="aa-p">{{ pesos[q][j].toFixed(2) }}</text>
    </g>
    <g v-for="(w, i) in palabras" :key="'q' + i" style="cursor: pointer" @click="q = i">
      <rect :x="x(i) - 54" :y="yQ - 22" width="108" height="44" rx="8" :fill="i === q ? '#E1B73D' : '#FFFFFF'" :stroke="i === q ? '#A87C12' : '#8A91A0'" stroke-width="2" />
      <text :x="x(i)" :y="yQ + 8" text-anchor="middle" class="aa-w">{{ w }}</text>
    </g>
  </svg>
</template>

<style scoped>
.aa-t { transition: all .3s; }
.aa-w { fill: #1A2133; font-size: 24px; font-family: var(--f-codigo); }
.aa-p { fill: #A87C12; font-size: 20px; font-weight: 700; }
.aa-et { fill: #5E6678; font-size: 18px; }
</style>
