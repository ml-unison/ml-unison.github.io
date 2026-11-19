<script setup lang="ts">
// La celda de una LSTM, redibujada a la manera del diagrama de C. Olah («Understanding LSTM Networks», 2015).
// Arriba corre la celda 𝐜 (la «cinta»); abajo entran 𝐡ₜ₋₁ y el encaje 𝐞ₓₜ, que alimentan las cuatro capas:
// compuertas de olvido 𝐟, entrada 𝐢 y salida 𝐨 (logísticas σ) y el candidato 𝐜̃ (tanh).
// resalta: qué parte se enciende; lo demás queda tenue. 'gradiente' dibuja el camino del gradiente por la cinta.
import { computed } from 'vue'
type Parte = 'todo' | 'celda' | 'olvido' | 'entrada' | 'actualiza' | 'salida'
const props = withDefaults(defineProps<{ resalta?: Parte, gradiente?: boolean }>(), { resalta: 'todo', gradiente: false })
const encendido = (k: string) => {
  const r = props.resalta
  if (r === 'todo') return true
  if (r === 'actualiza') return ['celda', 'olvido', 'entrada', 'base'].includes(k)
  return k === r || k === 'base' || (k === 'celda' && r !== 'salida')
}
const op = (k: string) => (encendido(k) ? 1 : 0.18)
const W = 1040, H = 470
const yC = 100, yB = 372, yG = 262        // cinta, bus de entrada, compuertas
const gx = { f: 330, i: 470, g: 570, o: 690 }
const xMf = 330, xMi = 570, xS = 570, xMo = 820, xTanh = 820
const AZ = '#24398A', DO = '#C9971C', RO = '#D5433C', TI = '#1A2133'
const caja = (x: number, txt: string, color: string) => ({ x, txt, color })
const capas = computed(() => [
  { ...caja(gx.f, 'σ', AZ), k: 'olvido', n: '𝐟ₜ' },
  { ...caja(gx.i, 'σ', AZ), k: 'entrada', n: '𝐢ₜ' },
  { ...caja(gx.g, 'tanh', DO), k: 'entrada', n: '𝐜̃ₜ' },
  { ...caja(gx.o, 'σ', AZ), k: 'salida', n: '𝐨ₜ' },
])
</script>

<template>
  <svg class="grafica" :viewBox="`0 0 ${W} ${H}`">
    <defs>
      <marker id="lc-f" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#1A2133" /></marker>
      <marker id="lc-r" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#D5433C" /></marker>
    </defs>
    <!-- contorno de la celda -->
    <rect x="150" y="40" width="760" height="380" rx="26" fill="#F6F7FA" stroke="#C9CED8" stroke-width="2" />

    <!-- la cinta: c_{t-1} → × → + → c_t -->
    <g :opacity="op('celda')">
      <line x1="40" :y1="yC" :x2="xMf - 20" :y2="yC" :stroke="DO" stroke-width="7" />
      <line :x1="xMf + 20" :y1="yC" :x2="xS - 20" :y2="yC" :stroke="DO" stroke-width="7" />
      <line :x1="xS + 20" :y1="yC" x2="985" :y2="yC" :stroke="DO" stroke-width="7" />
      <path :d="`M 982 ${yC - 13} L 1004 ${yC} L 982 ${yC + 13} z`" :fill="DO" />
      <text x="40" :y="yC - 22" class="lc-n">𝐜ₜ₋₁</text>
      <text x="960" :y="yC - 22" class="lc-n">𝐜ₜ</text>
      <circle :cx="xS" :cy="yC" r="20" class="lc-op" />
      <text :x="xS" :y="yC + 9" text-anchor="middle" class="lc-opt">+</text>
    </g>
    <g :opacity="op('olvido')">
      <circle :cx="xMf" :cy="yC" r="20" class="lc-op" />
      <text :x="xMf" :y="yC + 8" text-anchor="middle" class="lc-opt">×</text>
    </g>

    <!-- bus de entrada: h_{t-1} y e_{x_t} -->
    <g :opacity="op('base')">
      <line x1="40" :y1="yB" x2="230" :y2="yB" :stroke="TI" stroke-width="2.5" />
      <text x="40" :y="yB + 34" class="lc-n">𝐡ₜ₋₁</text>
      <line x1="230" y1="460" x2="230" :y2="yB" :stroke="TI" stroke-width="2.5" />
      <text x="244" y="458" class="lc-n">𝐞ₓₜ</text>
      <circle cx="230" :cy="yB" r="6" :fill="TI" />
      <line x1="230" :y1="yB" :x2="gx.o" :y2="yB" :stroke="TI" stroke-width="2.5" />
    </g>

    <!-- las cuatro capas -->
    <g v-for="c in capas" :key="c.n" :opacity="op(c.k)">
      <line :x1="c.x" :y1="yB" :x2="c.x" :y2="yG + 24" :stroke="TI" stroke-width="2.5" marker-end="url(#lc-f)" />
      <rect :x="c.x - 38" :y="yG - 22" width="76" height="46" rx="6" :fill="c.color" />
      <text :x="c.x" :y="yG + 9" text-anchor="middle" class="lc-capa">{{ c.txt }}</text>
      <text :x="c.x + 44" :y="yG - 28" class="lc-g" :style="{ fill: c.color === DO ? '#A87C12' : AZ }">{{ c.n }}</text>
    </g>
    <!-- olvido: f → × de la cinta -->
    <g :opacity="op('olvido')">
      <line :x1="gx.f" :y1="yG - 24" :x2="xMf" :y2="yC + 22" :stroke="TI" stroke-width="2.5" marker-end="url(#lc-f)" />
    </g>
    <!-- entrada: i × c̃ → + -->
    <g :opacity="op('entrada')">
      <path :d="`M ${gx.i} ${yG - 24} L ${gx.i} 180 L ${xMi - 22} 180`" fill="none" :stroke="TI" stroke-width="2.5" marker-end="url(#lc-f)" />
      <line :x1="gx.g" :y1="yG - 24" :x2="xMi" y2="202" :stroke="TI" stroke-width="2.5" marker-end="url(#lc-f)" />
      <circle :cx="xMi" cy="180" r="20" class="lc-op" />
      <text :x="xMi" y="188" text-anchor="middle" class="lc-opt">×</text>
      <line :x1="xMi" y1="158" :x2="xS" :y2="yC + 22" :stroke="TI" stroke-width="2.5" marker-end="url(#lc-f)" />
    </g>
    <!-- salida: tanh(c_t) × o → h_t -->
    <g :opacity="op('salida')">
      <line :x1="xTanh" :y1="yC" :x2="xTanh" y2="150" :stroke="TI" stroke-width="2.5" marker-end="url(#lc-f)" />
      <rect :x="xTanh - 36" y="152" width="72" height="36" rx="18" fill="#FFFFFF" :stroke="DO" stroke-width="2.5" />
      <text :x="xTanh" y="177" text-anchor="middle" style="fill: #A87C12; font-size: 20px; font-weight: 700">tanh</text>
      <line :x1="xTanh" y1="188" :x2="xMo" :y2="yG - 22" :stroke="TI" stroke-width="2.5" marker-end="url(#lc-f)" />
      <line :x1="gx.o + 38" :y1="yG" :x2="xMo - 22" :y2="yG" :stroke="TI" stroke-width="2.5" marker-end="url(#lc-f)" />
      <circle :cx="xMo" :cy="yG" r="20" class="lc-op" />
      <text :x="xMo" :y="yG + 8" text-anchor="middle" class="lc-opt">×</text>
      <path :d="`M ${xMo} ${yG + 22} L ${xMo} ${yB} L 1000 ${yB}`" fill="none" :stroke="TI" stroke-width="2.5" marker-end="url(#lc-f)" />
      <text x="960" :y="yB + 34" class="lc-n">𝐡ₜ</text>
      <path :d="`M 880 ${yB} L 880 ${yC + 44} L 1000 ${yC + 44}`" fill="none" :stroke="TI" stroke-width="2.5" marker-end="url(#lc-f)" />
      <text x="1000" :y="yC + 74" text-anchor="end" class="lc-pie">a la salida</text>
    </g>

    <!-- camino del gradiente por la cinta -->
    <g v-if="gradiente">
      <line x1="990" :y1="yC + 22" x2="50" :y2="yC + 22" stroke="#D5433C" stroke-width="3" stroke-dasharray="9 6" marker-end="url(#lc-r)" />
      <text x="640" :y="yC - 20" class="lc-gr">∂𝐜ₜ/∂𝐜ₜ₋₁ = diag(𝐟ₜ)</text>
    </g>
  </svg>
</template>

<style scoped>
g { transition: opacity .3s; }
.lc-n { fill: #1A2133; font-size: 32px; font-weight: 700; }
.lc-g { font-size: 30px; font-weight: 700; }
.lc-op { fill: #FFFFFF; stroke: #20305A; stroke-width: 2.5; }
.lc-opt { fill: #20305A; font-size: 26px; font-weight: 800; }
.lc-capa { fill: #FFFFFF; font-size: 26px; font-weight: 700; }
.lc-pie { fill: #5E6678; font-size: 22px; }
.lc-gr { fill: #D5433C; font-size: 28px; font-weight: 700; }
</style>
