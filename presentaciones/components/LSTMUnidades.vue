<script setup lang="ts">
// Qué sigue una unidad de la LSTM entrenada del Quijote: la frase de validación, cada letra coloreada con el
// valor de la celda 𝐜ₜ (o de la compuerta de olvido 𝐟ₜ) de una unidad, a la manera de Karpathy, Johnson y
// Fei-Fei (2015). Botones para cambiar de unidad. Datos: clave lstm_dentro de herramientas/laminas/u06_05.py.
import { ref, computed } from 'vue'
import datos from '../datos/u06-05.json'
const D = (datos as any).lstm_dentro
const props = withDefaults(defineProps<{ inicial?: number }>(), { inicial: 0 })
// por propiedad y no por índice: los índices cambian cada vez que se reentrena la LSTM
const orden: [string, string][] = [
  ['posición en la línea', 'c'], ['posición en la palabra', 'c'], ['inicio de palabra', 'f'], ['dentro de un inciso', 'c'],
]
const unidades = orden.map(([q, p]) => D.unidades.find((u: any) => u.que === q && u.parte === p)).filter(Boolean)
const sel = ref(props.inicial)
const u = computed(() => unidades[sel.value])
const nombre = (u: any) => (u.parte === 'c' ? `celda ${u.indice}` : `olvido de la unidad ${u.indice}`)
// color: de azul (valor bajo) a dorado (valor alto), con el rango p2–p98 de la unidad
const color = (v: number) => {
  const [a, b] = u.value.p2_p98
  const t = Math.min(1, Math.max(0, (v - a) / (b - a)))
  const c1 = [36, 57, 138], c0 = [255, 255, 255], c2 = [225, 183, 61]
  const mez = (p: number[], q: number[], s: number) => p.map((x, i) => Math.round(x + (q[i] - x) * s))
  const rgb = t < 0.5 ? mez(c1, c0, t * 2) : mez(c0, c2, (t - 0.5) * 2)
  return `rgb(${rgb.join(',')})`
}
const tinta = (v: number) => {
  const [a, b] = u.value.p2_p98
  const t = (v - a) / (b - a)
  return t < 0.18 ? '#FFFFFF' : '#1A2133'
}
const valores = computed(() => (u.value.parte === 'c' ? u.value.c : u.value.f))
const letras = [...D.frase]
</script>

<template>
  <div class="lu">
    <div class="lu__botones">
      <button v-for="(x, i) in unidades" :key="x.indice" :class="{ activo: i === sel }" @click="sel = i">
        {{ x.que }} <span>{{ nombre(x) }} · r = {{ x.corr.toFixed(2).replace('-', '−') }}</span>
      </button>
    </div>
    <div class="lu__texto">
      <template v-for="(l, k) in letras" :key="k">
        <br v-if="l === '\n'" /><span v-else :style="{ background: color(valores[k]), color: tinta(valores[k]) }">{{ l === ' ' ? ' ' : l }}</span><span v-if="l === '\n'" class="lu__salto" :style="{ background: color(valores[k]) }">¶</span>
      </template>
    </div>
    <div class="lu__escala">
      <span style="background: rgb(36,57,138)"></span> valor bajo
      <span style="background: #fff; border: 1px solid #C9CED8"></span> medio
      <span style="background: rgb(225,183,61)"></span> valor alto
      <em>r: correlación con la propiedad, medida en 25,600 posiciones de validación.</em>
    </div>
  </div>
</template>

<style scoped>
.lu__botones { display: flex; gap: 10px; flex-wrap: wrap; margin-bottom: 16px; }
.lu__botones button { font: 600 17px var(--f-texto); padding: 6px 12px; border-radius: 8px; border: 2px solid var(--linea); background: #fff; color: var(--tinta); cursor: pointer; text-align: left; line-height: 1.2; }
.lu__botones button span { display: block; font-weight: 400; font-size: 14px; color: var(--tenue); }
.lu__botones button.activo { border-color: var(--dorado); background: var(--tinte-dorado); }
.lu__texto { font-family: var(--f-codigo); font-size: 22px; line-height: 1.75; }
.lu__texto span { padding: 2px 0; transition: background .25s; }
.lu__salto { color: var(--tenue); font-size: 16px; }
.lu__escala { margin-top: 14px; font-size: 16px; color: var(--tenue); display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
.lu__escala span { display: inline-block; width: 22px; height: 14px; border-radius: 2px; }
.lu__escala em { margin-left: 12px; }
</style>
