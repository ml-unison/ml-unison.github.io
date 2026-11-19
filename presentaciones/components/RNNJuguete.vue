<script setup lang="ts">
// Una RNN diminuta leyendo «casa»: vocabulario (a, c, s) en one-hot, estado de dimensión 2, pesos fijos.
// paso 0: solo los pesos; paso t (1..3): las filas hasta la letra t. Datos: clave rnn_juguete de
// herramientas/laminas/u06_05.py (mismos números que la libreta, verificados con autograd).
import datos from '../datos/u06-05.json'
withDefaults(defineProps<{ paso?: number }>(), { paso: 3 })
const J = (datos as any).rnn_juguete
const f = (v: number, d = 2) => (v < 0 ? '−' : '') + Math.abs(v).toFixed(d)
const sim: Record<string, string> = { W: '𝐖', U: '𝐔', A: '𝐀' }
const vec = (v: number[], d = 2) => `(${v.map(x => f(x, d)).join(', ')})`
</script>

<template>
  <div class="rj">
    <div class="rj__pesos">
      <div class="rj__tit">Pesos (fijos, para el ejemplo)</div>
      <div class="rj__mat" v-for="(M, nombre) in { 'W': J.W, 'U': J.U, 'A': J.A }" :key="nombre">
        <span class="rj__n">{{ sim[nombre] }}</span>
        <table class="rj__m"><tr v-for="(r, i) in M" :key="i"><td v-for="(x, j) in r" :key="j">{{ f(x, 1) }}</td></tr></table>
        <span class="rj__nota">{{ nombre === 'W' ? 'memoria (2 × 2)' : nombre === 'U' ? 'letra: columnas a, c, s' : 'salida: renglones a, c, s' }}</span>
      </div>
      <div class="rj__pie">Letras en <em>one-hot</em>: 𝐔 𝐞ₓ es la columna de la letra. Sesgos en 0 y 𝐡₀ = 𝟎.</div>
    </div>
    <div class="rj__tabla">
      <div class="rj__tit">Lee «c a s» y debe predecir «a s a» (la palabra «casa»)</div>
      <table>
        <thead><tr><th>t</th><th>lee</th><th>𝐡ₜ = tanh(𝐖𝐡ₜ₋₁ + 𝐔𝐞ₓₜ)</th><th>P(a), P(c), P(s)</th><th>sigue</th><th>ℓₜ = −ln P</th></tr></thead>
        <tbody>
          <tr v-for="(h, t) in J.h" :key="t" :style="{ opacity: paso >= t + 1 ? 1 : 0 }">
            <td>{{ t + 1 }}</td>
            <td class="rj__l">{{ J.entradas[t] }}</td>
            <td>{{ vec(h, 3) }}</td>
            <td>{{ J.p[t].map((x: number) => x.toFixed(2)).join(', ') }}</td>
            <td class="rj__l">{{ J.objetivos[t] }}</td>
            <td>{{ J.l[t].toFixed(3) }}</td>
          </tr>
        </tbody>
      </table>
      <div class="rj__total" :style="{ opacity: paso >= 3 ? 1 : 0 }">
        L = (ℓ₁ + ℓ₂ + ℓ₃) / 3 = <b>{{ J.L.toFixed(3) }}</b>. En el paso 3 la red da 0.65 a la «s» y solo 0.15 a la «a» correcta: hay que corregir los pesos.
      </div>
    </div>
  </div>
</template>

<style scoped>
.rj { display: grid; grid-template-columns: 330px 1fr; gap: 40px; font-size: 21px; margin-top: 6px; }
.rj__tit { font-family: var(--f-titulo); font-size: 15px; font-weight: 650; letter-spacing: .06em; text-transform: uppercase; color: var(--marino); margin-bottom: 10px; }
.rj__mat { display: grid; grid-template-columns: 34px auto 1fr; align-items: center; gap: 10px; margin-bottom: 14px; }
.rj__n { font-weight: 700; font-size: 24px; }
.rj__m { border-left: 2px solid var(--tinta); border-right: 2px solid var(--tinta); border-collapse: separate; font-family: var(--f-codigo); font-size: 17px; }
.rj__m td { padding: 1px 8px; text-align: right; border: none; }
.rj__nota { font-size: 16px; color: var(--tenue); }
.rj__pie { font-size: 17px; color: var(--tenue); }
.rj__tabla table { width: 100%; font-size: 19px; }
.rj__tabla th { font-size: 14px; }
.rj__tabla tr { transition: opacity .3s; }
.rj__tabla td { font-family: var(--f-codigo); font-size: 17px; padding: 9px 8px; }
.rj__l { font-weight: 700; color: var(--azul); font-size: 20px !important; }
.rj__total { margin-top: 18px; font-size: 20px; transition: opacity .3s; }
</style>
