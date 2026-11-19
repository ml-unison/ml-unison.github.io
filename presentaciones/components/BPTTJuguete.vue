<script setup lang="ts">
// Retropropagación en el tiempo en la RNN diminuta que lee «casa», de t = 3 hacia t = 1.
// paso k (1..3): ya se calculó la fila t = 4 − k; con paso 3 aparece la suma de las contribuciones a ∂L/∂𝐖,
// igual a la de autograd. Datos: clave rnn_juguete de herramientas/laminas/u06_05.py.
// (En el JSON, 'delta' es el gradiente antes de la tanh, que en la lámina se llama 𝛄ₜ.)
import datos from '../datos/u06-05.json'
withDefaults(defineProps<{ paso?: number }>(), { paso: 3 })
const J = (datos as any).rnn_juguete
const f = (v: number, d = 3) => (v < 0 ? '−' : '') + Math.abs(v).toFixed(d)
const vec = (v: number[], d = 3) => `(${v.map(x => f(x, d)).join(', ')})`
const cient = (v: number) => { const [m, e] = v.toExponential(0).split('e'); return `${m} × 10${e.replace('-', '⁻').replace('+', '').replace(/\d/g, d => '⁰¹²³⁴⁵⁶⁷⁸⁹'[+d])}` }
const filas = [2, 1, 0].map(i => ({
  t: i + 1, propia: J.dL_dh.propia[i], sig: J.dL_dh.siguiente[i], total: J.dL_dh.total[i],
  gamma: J.delta[i], aporte: J.contrib_W[i],
}))
</script>

<template>
  <div class="bj">
    <table>
      <thead>
        <tr>
          <th>t</th><th>de su predicción<br>(1/T) ∂ℓₜ/∂𝐡ₜ</th><th>del paso siguiente<br>(∂𝐡ₜ₊₁/∂𝐡ₜ)ᵀ 𝛅ₜ₊₁</th>
          <th>𝛅ₜ = ∂L/∂𝐡ₜ</th><th>𝛄ₜ = (1 − 𝐡ₜ²) ⊙ 𝛅ₜ</th><th>aporte a ∂L/∂𝐖<br>𝛄ₜ 𝐡ₜ₋₁ᵀ</th>
        </tr>
      </thead>
      <tbody>
        <tr v-for="(r, k) in filas" :key="r.t" :style="{ opacity: paso >= k + 1 ? 1 : 0 }">
          <td class="bj__t">{{ r.t }}</td>
          <td>{{ vec(r.propia) }}</td>
          <td :class="{ tenue: r.t === 3 }">{{ r.t === 3 ? '(0, 0): no hay paso 4' : vec(r.sig) }}</td>
          <td class="bj__d">{{ vec(r.total) }}</td>
          <td>{{ vec(r.gamma) }}</td>
          <td><table class="bj__m"><tr v-for="(row, i) in r.aporte" :key="i"><td v-for="(x, j) in row" :key="j">{{ f(x) }}</td></tr></table></td>
        </tr>
      </tbody>
    </table>
    <div class="bj__suma" :style="{ opacity: paso >= 3 ? 1 : 0 }">
      <span>∂L/∂𝐖 = suma de los tres aportes =</span>
      <table class="bj__m bj__m--g"><tr v-for="(row, i) in J.dL_dW" :key="i"><td v-for="(x, j) in row" :key="j">{{ f(x, 4) }}</td></tr></table>
      <span class="tenue">igual a la de <code>torch.autograd</code> (diferencia de {{ cient(J.dif_autograd) }}). El paso 1 no aporta porque 𝐡₀ = 𝟎.</span>
    </div>
  </div>
</template>

<style scoped>
.bj table { width: 100%; }
.bj th { font-size: 14px; line-height: 1.3; }
.bj tbody > tr { transition: opacity .3s; }
.bj td { font-family: var(--f-codigo); font-size: 16px; padding: 8px 6px; vertical-align: middle; }
.bj__t { font-weight: 700; color: var(--azul); font-size: 20px !important; }
.bj__d { color: #B23028; font-weight: 700; }
.bj__m { width: auto !important; border-left: 2px solid var(--tinta); border-right: 2px solid var(--tinta); border-collapse: separate; }
.bj__m td { padding: 0 6px !important; border: none !important; text-align: right; font-size: 15px; }
.bj__m--g td { font-size: 18px; font-weight: 700; }
.bj__suma { display: flex; align-items: center; gap: 14px; margin-top: 16px; font-size: 19px; transition: opacity .3s; flex-wrap: wrap; }
.bj__suma .tenue { font-size: 17px; flex-basis: 100%; }
</style>
