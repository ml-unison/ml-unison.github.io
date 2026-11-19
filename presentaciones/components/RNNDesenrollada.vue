<script setup lang="ts">
// Una red recurrente leyendo «Manc», dibujada de dos formas: plegada (una celda con un lazo) y
// desenrollada en el tiempo (una columna por letra, los mismos pesos en todas).
// modo 'adelante': paso 0 solo la red plegada; paso t (1..4) desenrolla hasta la letra t.
// modo 'atras' (retropropagación en el tiempo): todo desenrollado con las pérdidas ℓ_t; paso k (1..4)
// muestra el gradiente que ya regresó hasta la columna T − k + 1, y paso 5 resalta los pesos compartidos.
import { computed } from 'vue'
const props = withDefaults(defineProps<{ paso?: number, modo?: 'adelante' | 'atras', letras?: string }>(),
  { paso: 4, modo: 'adelante', letras: 'Manc' })
const sig = 'anch'
const sub = (t: number) => String(t).replace(/\d/g, d => '₀₁₂₃₄₅₆₇₈₉'[+d])
const T = 4
const atras = computed(() => props.modo === 'atras')
const W = 1180, H = 430
const yS = 200, yX = 345, yY = 52           // centros: estado, entrada, salida
const cols = computed(() => {
  const x0 = atras.value ? 290 : 500, dx = atras.value ? 230 : 180
  return Array.from({ length: T }, (_, i) => ({ t: i + 1, x: x0 + i * dx, x_: props.letras[i], y_: sig[i] }))
})
const xh0 = computed(() => cols.value[0].x - (atras.value ? 200 : 130))
const visible = (t: number) => atras.value || props.paso >= t
// gradiente: en modo atrás, la columna t ya recibió su δ si paso >= T − t + 1
const conDelta = (t: number) => atras.value && props.paso >= T - t + 1
const compartidos = computed(() => atras.value && props.paso >= 5)
</script>

<template>
  <svg class="grafica" :viewBox="`0 0 ${W} ${H}`">
    <defs>
      <marker id="rd-f" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#1A2133" /></marker>
      <marker id="rd-r" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#D5433C" /></marker>
    </defs>

    <!-- red plegada -->
    <g v-if="!atras">
      <rect x="45" :y="yS - 36" width="130" height="72" rx="10" class="rd-h" />
      <text x="110" :y="yS + 10" text-anchor="middle" class="rd-t">𝐡ₜ</text>
      <path :d="`M 175 ${yS - 14} C 255 ${yS - 70}, 255 ${yS + 70}, 177 ${yS + 16}`" fill="none" stroke="#1A2133" stroke-width="2.5" marker-end="url(#rd-f)" />
      <text x="244" :y="yS + 8" class="rd-w">𝐖</text>
      <rect x="82" :y="yX - 28" width="56" height="56" rx="8" class="rd-x" />
      <text x="110" :y="yX + 9" text-anchor="middle" class="rd-t">xₜ</text>
      <line x1="110" :y1="yX - 30" x2="110" :y2="yS + 40" stroke="#1A2133" stroke-width="2.5" marker-end="url(#rd-f)" />
      <text x="120" :y="(yX + yS) / 2 + 12" class="rd-w">𝐔</text>
      <rect x="55" :y="yY - 28" width="110" height="56" rx="8" class="rd-y" />
      <text x="110" :y="yY + 9" text-anchor="middle" class="rd-t" style="font-size: 24px">P(xₜ₊₁)</text>
      <line x1="110" :y1="yS - 38" x2="110" :y2="yY + 32" stroke="#1A2133" stroke-width="2.5" marker-end="url(#rd-f)" />
      <text x="120" :y="(yY + yS) / 2 + 8" class="rd-w">𝐀</text>
      <g v-if="paso >= 1">
        <text x="300" :y="yS + 12" text-anchor="middle" class="rd-igual">=</text>
      </g>
    </g>

    <!-- estado inicial -->
    <g v-if="atras || paso >= 1">
      <rect :x="xh0 - 34" :y="yS - 26" width="68" height="52" rx="8" class="rd-h0" />
      <text :x="xh0" :y="yS + 9" text-anchor="middle" class="rd-t" style="font-size: 24px">𝐡₀=𝟎</text>
    </g>

    <!-- columnas desenrolladas -->
    <g v-for="c in cols" :key="c.t" :style="{ opacity: visible(c.t) ? 1 : 0 }" class="rd-col">
      <!-- flecha horizontal desde el estado anterior -->
      <line :x1="(c.t === 1 ? xh0 + 36 : c.x - (atras ? 230 : 180) + 58)" :y1="yS" :x2="c.x - 60" :y2="yS"
            :stroke="compartidos ? '#C9971C' : '#1A2133'" :stroke-width="compartidos ? 4 : 2.5" marker-end="url(#rd-f)" />
      <text :x="c.x - (atras ? 115 : 90) + (c.t === 1 ? (atras ? 15 : 10) : 0)" :y="yS - 12" text-anchor="middle" class="rd-w"
            :style="{ fill: compartidos ? '#A87C12' : undefined }">𝐖</text>
      <!-- estado -->
      <rect :x="c.x - 56" :y="yS - 36" width="112" height="72" rx="10" class="rd-h" />
      <text :x="c.x" :y="yS + 10" text-anchor="middle" class="rd-t">𝐡{{ sub(c.t) }}</text>
      <!-- entrada -->
      <rect :x="c.x - 28" :y="yX - 28" width="56" height="56" rx="8" class="rd-x" />
      <text :x="c.x" :y="yX + 10" text-anchor="middle" class="rd-letra">{{ c.x_ }}</text>
      <text :x="c.x" :y="yX + 58" text-anchor="middle" class="rd-pie">x{{ sub(c.t) }}</text>
      <line :x1="c.x" :y1="yX - 30" :x2="c.x" :y2="yS + 40" :stroke="compartidos ? '#C9971C' : '#1A2133'" :stroke-width="compartidos ? 4 : 2.5" marker-end="url(#rd-f)" />
      <text :x="c.x + 10" :y="(yX + yS) / 2 + 12" class="rd-w" :style="{ fill: compartidos ? '#A87C12' : undefined }">𝐔</text>
      <!-- salida -->
      <rect :x="c.x - (atras ? 92 : 70)" :y="yY - 30" :width="atras ? 184 : 140" height="60" rx="8" class="rd-y" />
      <text v-if="!atras" :x="c.x" :y="yY + 9" text-anchor="middle" class="rd-t" style="font-size: 22px">P(· | {{ letras.slice(0, c.t) }})</text>
      <text v-else :x="c.x" :y="yY + 9" text-anchor="middle" class="rd-t" style="font-size: 22px">ℓ{{ sub(c.t) }} = −ln P({{ c.y_ }})</text>
      <line :x1="c.x" :y1="yS - 38" :x2="c.x" :y2="yY + 34" :stroke="compartidos ? '#C9971C' : '#1A2133'" :stroke-width="compartidos ? 4 : 2.5" marker-end="url(#rd-f)" />
      <text :x="c.x + 10" :y="(yY + yS) / 2 + 8" class="rd-w" :style="{ fill: compartidos ? '#A87C12' : undefined }">𝐀</text>
      <text v-if="!atras" :x="c.x + 78" :y="yY - 10" class="rd-sig">«{{ c.y_ }}»</text>

      <!-- gradiente hacia atrás -->
      <g v-if="conDelta(c.t)">
        <path :d="`M ${c.x + 34} ${yY + 32} L ${c.x + 34} ${yS - 40}`" stroke="#D5433C" stroke-width="2.5" stroke-dasharray="7 5" marker-end="url(#rd-r)" />
        <text :x="c.x + 44" :y="(yY + yS) / 2 + 30" class="rd-g">∂ℓ{{ sub(c.t) }}</text>
        <path v-if="c.t < T" :d="`M ${c.x + 230 - 58} ${yS + 26} L ${c.x + 60} ${yS + 26}`" stroke="#D5433C" stroke-width="2.5" stroke-dasharray="7 5" marker-end="url(#rd-r)" />
        <text :x="c.x - 12" :y="yS + 70" text-anchor="end" class="rd-g" style="font-weight: 700; font-size: 26px">𝛅{{ sub(c.t) }}</text>
      </g>
    </g>
  </svg>
</template>

<style scoped>
.rd-col { transition: opacity .35s; }
.rd-h { fill: #EFF2F9; stroke: #24398A; stroke-width: 2.5; }
.rd-h0 { fill: #F6F7FA; stroke: #8A91A0; stroke-width: 2; stroke-dasharray: 5 4; }
.rd-x { fill: #FFFFFF; stroke: #8A91A0; stroke-width: 2; }
.rd-y { fill: #FBF6E6; stroke: #C9971C; stroke-width: 2; }
.rd-t { fill: #1A2133; font-size: 28px; font-weight: 650; }
.rd-letra { fill: #1A2133; font-size: 32px; font-weight: 700; font-family: var(--f-codigo); }
.rd-pie { fill: #5E6678; font-size: 20px; }
.rd-w { fill: #5E6678; font-size: 22px; font-weight: 700; }
.rd-sig { fill: #A87C12; font-size: 20px; font-weight: 700; }
.rd-g { fill: #D5433C; font-size: 21px; }
.rd-igual { fill: #1A2133; font-size: 54px; font-weight: 300; }
</style>
