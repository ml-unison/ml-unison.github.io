<script setup lang="ts">
// Codificador–decodificador recurrente para traducir, a la manera de Cho et al. (2014) y Sutskever et al. (2014).
// modo 'basico': paso 0 el codificador lee la oración; 1 su último estado es el contexto 𝐜 (el cuello de botella);
//   2..(n+1) el decodificador genera una palabra por paso, alimentándose con la anterior.
// modo 'atencion': todo dibujado sin 𝐜 único; en el paso `paso` del decodificador (1..n) se dibujan las
//   conexiones a todos los estados del codificador, con grosor proporcional a los pesos α (prop `alfas`).
import { computed } from 'vue'
const props = withDefaults(defineProps<{
  modo?: 'basico' | 'atencion', paso?: number,
  fuente?: string[], destino?: string[], alfas?: number[][],
}>(), {
  modo: 'basico', paso: 99,
  fuente: () => ['el', 'gato', 'negro', 'duerme'],
  destino: () => ['the', 'black', 'cat', 'sleeps', '<fin>'],
  alfas: () => [[0.05, 0.2, 0.15, 0.6]],
})
const sub = (t: number) => String(t).replace(/\d/g, d => '₀₁₂₃₄₅₆₇₈₉'[+d])
const att = computed(() => props.modo === 'atencion')
const H = 475
const yE = 395, yS = 270, yO = 70
const S = computed(() => props.fuente.length)
const dxE = 125, x0E = 80
const enc = computed(() => props.fuente.map((w, i) => ({ s: i + 1, w, x: x0E + i * dxE })))
const xC = computed(() => x0E + S.value * dxE - 10)
const dxD = 128
const x0D = computed(() => xC.value + (att.value ? 40 : 175))
const entradasD = computed(() => ['<ini>', ...props.destino.slice(0, -1)])
const dec = computed(() => props.destino.map((w, i) => ({ t: i + 1, w, ent: entradasD.value[i], x: x0D.value + i * dxD })))
const visDec = (t: number) => att.value || props.paso >= t + 1
const ctxVisible = computed(() => !att.value && props.paso >= 1)
const W = computed(() => Math.max(1260, x0D.value + (props.destino.length - 1) * dxD + 70))
const k = computed(() => Math.min(Math.max(props.paso, 1), props.destino.length))
const alfaK = computed(() => props.alfas[Math.min(k.value - 1, props.alfas.length - 1)] ?? [])
</script>

<template>
  <svg class="grafica" :viewBox="`0 0 ${W} ${H}`">
    <defs>
      <marker id="ss-f" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#1A2133" /></marker>
      <marker id="ss-d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#A87C12" /></marker>
    </defs>
    <text :x="x0E - 40" y="465" class="ss-tit">codificador</text>
    <text :x="x0D - 40" y="465" class="ss-tit" style="fill: #A87C12">decodificador</text>

    <!-- codificador -->
    <g v-for="e in enc" :key="'e' + e.s">
      <text :x="e.x" :y="yE + 8" text-anchor="middle" class="ss-w">{{ e.w }}</text>
      <line :x1="e.x" :y1="yE - 22" :x2="e.x" :y2="yS + 30" stroke="#1A2133" stroke-width="2" marker-end="url(#ss-f)" />
      <rect :x="e.x - 40" :y="yS - 28" width="80" height="56" rx="8" class="ss-h" />
      <text :x="e.x" :y="yS + 9" text-anchor="middle" class="ss-t">𝐡{{ sub(e.s) }}</text>
      <line v-if="e.s < S" :x1="e.x + 42" :y1="yS" :x2="e.x + dxE - 44" :y2="yS" stroke="#1A2133" stroke-width="2" marker-end="url(#ss-f)" />
      <text v-if="att" :x="e.x" :y="yS - 44" text-anchor="middle" class="ss-alfa"
            :style="{ opacity: alfaK[e.s - 1] !== undefined ? 1 : 0 }">{{ (alfaK[e.s - 1] ?? 0).toFixed(2) }}</text>
    </g>

    <!-- contexto único -->
    <g v-if="!att" :style="{ opacity: ctxVisible ? 1 : 0.0 }" class="ss-fade">
      <line :x1="enc[S - 1].x + 42" :y1="yS" :x2="xC + 32" :y2="yS" stroke="#C9971C" stroke-width="3" />
      <rect :x="xC + 34" :y="yS - 34" width="68" height="68" rx="10" fill="#E1B73D" stroke="#A87C12" stroke-width="2.5" />
      <text :x="xC + 68" :y="yS + 10" text-anchor="middle" class="ss-t" style="font-size: 30px">𝐜</text>
      <text :x="xC + 68" :y="yS + 64" text-anchor="middle" class="ss-nota">toda la oración</text>
      <text :x="xC + 68" :y="yS + 86" text-anchor="middle" class="ss-nota">en un vector</text>
    </g>

    <!-- decodificador -->
    <g v-for="d in dec" :key="'d' + d.t" :style="{ opacity: visDec(d.t) ? 1 : 0 }" class="ss-fade">
      <line v-if="d.t === 1 && !att" :x1="xC + 104" :y1="yS" :x2="d.x - 42" :y2="yS" stroke="#C9971C" stroke-width="3" marker-end="url(#ss-d)" />
      <line v-if="d.t > 1" :x1="d.x - dxD + 42" :y1="yS" :x2="d.x - 42" :y2="yS" stroke="#1A2133" stroke-width="2" marker-end="url(#ss-f)" />
      <text :x="d.x" :y="yE + 8" text-anchor="middle" class="ss-w ss-in">{{ d.ent }}</text>
      <line :x1="d.x" :y1="yE - 22" :x2="d.x" :y2="yS + 30" stroke="#1A2133" stroke-width="2" marker-end="url(#ss-f)" />
      <rect :x="d.x - 40" :y="yS - 28" width="80" height="56" rx="8" class="ss-s" />
      <text :x="d.x" :y="yS + 9" text-anchor="middle" class="ss-t">𝐬{{ sub(d.t) }}</text>
      <line :x1="d.x" :y1="yS - 30" :x2="d.x" :y2="yO + 22" stroke="#1A2133" stroke-width="2" marker-end="url(#ss-f)" />
      <text :x="d.x" :y="yO + 8" text-anchor="middle" class="ss-w ss-out">{{ d.w }}</text>
      <path v-if="d.t < dec.length && !att" :d="`M ${d.x + 30} ${yO + 4} C ${d.x + 80} ${yO + 4}, ${d.x + dxD - 70} ${yE - 60}, ${d.x + dxD - 16} ${yE - 18}`"
            fill="none" stroke="#8A91A0" stroke-width="1.5" stroke-dasharray="5 4" marker-end="url(#ss-f)" />
    </g>

    <!-- atención: conexiones del paso k -->
    <g v-if="att">
      <path v-for="e in enc" :key="'a' + e.s"
            :d="`M ${e.x} ${yS - 30} C ${e.x} ${yS - 150}, ${dec[k - 1].x} ${yS - 170}, ${dec[k - 1].x - 6} ${yS - 32}`"
            fill="none" stroke="#C9971C" :stroke-width="1 + 14 * (alfaK[e.s - 1] ?? 0)" :opacity="0.25 + 0.75 * (alfaK[e.s - 1] ?? 0)" />
      <rect :x="dec[k - 1].x - 44" :y="yS - 32" width="88" height="64" rx="10" fill="none" stroke="#C9971C" stroke-width="3" />
      <text :x="dec[k - 1].x + 50" :y="yS - 40" class="ss-alfa">𝐜{{ sub(k) }}</text>
    </g>
  </svg>
</template>

<style scoped>
.ss-fade { transition: opacity .35s; }
.ss-h { fill: #EFF2F9; stroke: #24398A; stroke-width: 2.5; }
.ss-s { fill: #FBF6E6; stroke: #C9971C; stroke-width: 2.5; }
.ss-t { fill: #1A2133; font-size: 26px; font-weight: 650; }
.ss-w { fill: #1A2133; font-size: 25px; font-family: var(--f-codigo); }
.ss-in { fill: #5E6678; font-size: 21px; }
.ss-out { fill: #24398A; font-weight: 700; }
.ss-tit { fill: #24398A; font-size: 20px; font-weight: 700; letter-spacing: .06em; text-transform: uppercase; }
.ss-nota { fill: #5E6678; font-size: 17px; }
.ss-alfa { fill: #A87C12; font-size: 21px; font-weight: 700; }
</style>
