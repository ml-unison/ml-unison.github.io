<script setup lang="ts">
// Capa de mezcla de expertos (Shazeer et al., 2017): en lugar de un solo MLP, E expertos (MLP) y un enrutador
// que, para cada token, elige los k de mayor puntaje y mezcla sus salidas con los pesos de una softmax.
// Clic en un token para ver qué expertos elige. Los puntajes son ilustrativos.
import { ref, computed } from 'vue'
const tokens = ['El', 'gato', 'resolvió', '∫', 'x²', 'dx']
// puntajes del enrutador por token (8 expertos), dibujados a mano
const puntajes = [
  [2.1, 0.2, 0.1, 1.5, 0.3, 0.0, 0.2, 0.1],
  [0.3, 2.4, 0.2, 1.7, 0.1, 0.2, 0.0, 0.3],
  [0.2, 0.8, 0.1, 2.2, 0.3, 0.1, 1.9, 0.2],
  [0.1, 0.0, 0.3, 0.2, 2.6, 1.8, 0.1, 0.3],
  [0.2, 0.1, 0.2, 0.1, 2.0, 2.3, 0.0, 0.1],
  [0.0, 0.1, 0.1, 0.3, 1.6, 2.4, 0.2, 0.0],
]
const sel = ref(2)
const k = 2
const elegidos = computed(() => {
  const p = puntajes[sel.value]
  const orden = p.map((v, i) => [v, i]).sort((a, b) => b[0] - a[0]).slice(0, k)
  const z = orden.reduce((s, [v]) => s + Math.exp(v), 0)
  return new Map(orden.map(([v, i]) => [i, Math.exp(v) / z]))
})
const W = 900, H = 470
const xT = (i: number) => 110 + i * 136
const xE = (e: number) => 90 + e * 103
const yT = 440, yR = 330, yE = 190, yS = 50
</script>

<template>
  <svg class="grafica" :viewBox="`0 0 ${W} ${H}`">
    <defs>
      <marker id="me-f" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#1A2133" /></marker>
    </defs>
    <!-- tokens -->
    <g v-for="(t, i) in tokens" :key="t" style="cursor: pointer" @click="sel = i">
      <rect :x="xT(i) - 52" :y="yT - 22" width="104" height="40" rx="8" :fill="i === sel ? '#E1B73D' : '#FFFFFF'" :stroke="i === sel ? '#A87C12' : '#8A91A0'" stroke-width="2" />
      <text :x="xT(i)" :y="yT + 6" text-anchor="middle" class="me-w">{{ t }}</text>
    </g>
    <line :x1="xT(sel)" :y1="yT - 24" :x2="W / 2" :y2="yR + 24" stroke="#1A2133" stroke-width="2" marker-end="url(#me-f)" />
    <!-- enrutador -->
    <rect :x="W / 2 - 130" :y="yR - 22" width="260" height="44" rx="8" fill="#20305A" />
    <text :x="W / 2" :y="yR + 7" text-anchor="middle" class="me-r">enrutador: elige k = 2</text>
    <!-- expertos -->
    <g v-for="e in 8" :key="e">
      <line v-if="elegidos.has(e - 1)" :x1="W / 2" :y1="yR - 24" :x2="xE(e - 1)" :y2="yE + 28" stroke="#C9971C" stroke-width="3" marker-end="url(#me-f)" />
      <rect :x="xE(e - 1) - 42" :y="yE - 26" width="84" height="52" rx="8"
            :fill="elegidos.has(e - 1) ? '#FBF6E6' : '#F6F7FA'" :stroke="elegidos.has(e - 1) ? '#C9971C' : '#C9CED8'" stroke-width="2.5" />
      <text :x="xE(e - 1)" :y="yE - 1" text-anchor="middle" class="me-e" :style="{ fill: elegidos.has(e - 1) ? '#1A2133' : '#A0A6B2' }">MLP {{ e }}</text>
      <text :x="xE(e - 1)" :y="yE + 18" text-anchor="middle" class="me-p">{{ elegidos.has(e - 1) ? 'g = ' + elegidos.get(e - 1)!.toFixed(2) : 'apagado' }}</text>
      <line v-if="elegidos.has(e - 1)" :x1="xE(e - 1)" :y1="yE - 28" :x2="W / 2" :y2="yS + 26" stroke="#C9971C" stroke-width="3" marker-end="url(#me-f)" />
    </g>
    <circle :cx="W / 2" :cy="yS" r="22" fill="#FFFFFF" stroke="#20305A" stroke-width="2.5" />
    <text :x="W / 2" :y="yS + 9" text-anchor="middle" style="fill: #20305A; font-size: 28px; font-weight: 800">Σ</text>
    <text :x="W / 2 + 34" :y="yS + 8" class="me-p" style="font-size: 20px">∑ gₑ · MLPₑ(𝐱)</text>
  </svg>
</template>

<style scoped>
.me-w { fill: #1A2133; font-size: 22px; font-family: var(--f-codigo); }
.me-r { fill: #FFFFFF; font-size: 20px; font-weight: 700; }
.me-e { font-size: 19px; font-weight: 700; }
.me-p { fill: #5E6678; font-size: 16px; }
</style>
