<script setup lang="ts">
// Matrices de alineación (pesos de atención αₜₛ) del traductor del ejemplo 8 para cuatro oraciones de prueba:
// renglón = palabra escrita en inglés (t), columna = palabra en español (s). Botones para cambiar de oración y de
// tipo de atención. Debajo, lo que escribió el modelo sin atención.
// Datos: herramientas/laminas/u06_06.py → presentaciones/datos/u06-06.json (clave alineacion).
import { ref, computed } from 'vue'
import datos from '../datos/u06-06.json'
const props = withDefaults(defineProps<{ modelo?: 'aditiva' | 'producto', oracion?: number }>(), { modelo: 'aditiva', oracion: 0 })
const A = (datos as any).alineacion
const o = ref(props.oracion)
const mod = ref(props.modelo)
const M = computed(() => A[o.value][mod.value])
const celda = computed(() => Math.min(46, 560 / M.value.fuente.length, 330 / M.value.destino.length))
const xs = 120, ys = 110
const W = computed(() => xs + celda.value * M.value.fuente.length + 10)
const H = computed(() => ys + celda.value * M.value.destino.length + 10)
const color = (a: number) => {
  const c = [36, 57, 138]
  return `rgb(${c.map(v => Math.round(255 + (v - 255) * Math.sqrt(a))).join(',')})`
}
</script>

<template>
  <div class="ta">
    <div class="ta__botones">
      <button v-for="(x, i) in A" :key="i" :class="{ activo: i === o }" @click="o = i">{{ x.oracion.length > 34 ? x.oracion.slice(0, 32) + '…' : x.oracion }}</button>
    </div>
    <div class="ta__botones">
      <button :class="{ activo: mod === 'aditiva' }" @click="mod = 'aditiva'">atención aditiva</button>
      <button :class="{ activo: mod === 'producto' }" @click="mod = 'producto'">producto punto</button>
    </div>
    <div class="ta__cuerpo">
      <svg :viewBox="`0 0 ${W} ${H}`" :style="{ width: W + 'px', maxWidth: '100%' }">
        <text v-for="(w, s) in M.fuente" :key="'f' + s" :transform="`translate(${xs + (s + 0.5) * celda}, ${ys - 8}) rotate(-50)`" class="ta__w">{{ w }}</text>
        <g v-for="(fila, t) in M.alfa" :key="'r' + t">
          <text :x="xs - 8" :y="ys + (t + 0.5) * celda + 6" text-anchor="end" class="ta__w" style="fill: #24398A">{{ M.destino[t] }}</text>
          <rect v-for="(a, s) in fila" :key="s" :x="xs + s * celda" :y="ys + t * celda" :width="celda - 1" :height="celda - 1" :fill="color(a)">
            <title>{{ M.destino[t] }} ← {{ M.fuente[s] }}: {{ a.toFixed(3) }}</title>
          </rect>
        </g>
      </svg>
      <div class="ta__nota">
        <div><b>Sin atención:</b> {{ A[o].sin }}</div>
        <div class="tenue">Renglón: palabra que escribe en inglés; columna: palabra en español. Más oscuro, más peso. Pasa el ratón por una celda para ver su valor.</div>
      </div>
    </div>
  </div>
</template>

<style scoped>
.ta__botones { display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 8px; }
.ta__botones button { font: 600 15px var(--f-texto); padding: 4px 10px; border-radius: 8px; border: 2px solid var(--linea); background: #fff; color: var(--tinta); cursor: pointer; }
.ta__botones button.activo { border-color: var(--dorado); background: var(--tinte-dorado); }
.ta__cuerpo { display: grid; grid-template-columns: auto 1fr; gap: 28px; align-items: start; }
.ta__w { font-family: var(--f-codigo); font-size: 15px; fill: #1A2133; }
.ta__nota { font-size: 18px; display: flex; flex-direction: column; gap: 12px; padding-top: 30px; }
.ta__nota .tenue { font-size: 15px; }
</style>
