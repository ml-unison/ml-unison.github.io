<script setup lang="ts">
// Un paso de la atención del traductor del ejemplo 8: al escribir «white» (t = 4) en «Ella tiene un gato blanco.»,
// el puntaje e de cada palabra fuente y su peso α = softmax(e). modelo 'aditiva' o 'punto'.
// Datos: herramientas/laminas/u06_06.py → presentaciones/datos/u06-06.json (clave paso).
import datos from '../datos/u06-06.json'
const props = withDefaults(defineProps<{ modelo?: 'aditiva' | 'punto' }>(), { modelo: 'aditiva' })
const P = (datos as any).paso
const M = props.modelo === 'aditiva' ? P.aditiva : P.producto
const f = (v: number, d = 2) => (v < 0 ? '−' : '') + Math.abs(v).toFixed(d)
</script>

<template>
  <div class="ap">
    <div class="ap__tit">«{{ P.oracion }}» → al escribir «{{ P.palabra }}» (t = {{ M.t }})</div>
    <table>
      <thead><tr><th>palabra fuente</th><th>{{ modelo === 'aditiva' ? 'puntaje eₜₛ' : 'eₜₛ = 𝐪ₜᵀ𝐤ₛ / √dₖ' }}</th><th>peso αₜₛ</th></tr></thead>
      <tbody>
        <tr v-for="(w, s) in P.fuente" :key="s">
          <td class="ap__w">{{ w }}</td>
          <td>{{ f(M.e[s]) }}</td>
          <td class="ap__barra"><span :style="{ width: (M.alfa[s] * 170) + 'px' }"></span>{{ M.alfa[s].toFixed(3) }}</td>
        </tr>
      </tbody>
    </table>
    <div class="ap__pie">
      {{ modelo === 'aditiva' ? 'El contexto 𝐜₄ es casi el estado de «blanco», con algo de «gato».' : `Con dₖ = ${P.d_k}: aún más concentrada en «blanco».` }}
    </div>
  </div>
</template>

<style scoped>
.ap__tit { font-size: 17px; color: var(--marino); font-weight: 650; margin-bottom: 6px; }
.ap table { width: 100%; font-size: 19px; }
.ap th { font-size: 15px; text-transform: none !important; letter-spacing: 0; }
.ap td { padding: 5px 8px; font-family: var(--f-codigo); font-size: 17px; }
.ap__w { font-weight: 700; color: var(--tinta); }
.ap__barra span { display: inline-block; height: 14px; background: var(--dorado); margin-right: 8px; vertical-align: -1px; border-radius: 2px; }
.ap__pie { font-size: 17px; color: var(--tenue); margin-top: 8px; }
</style>
