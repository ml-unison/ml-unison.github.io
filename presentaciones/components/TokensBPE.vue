<script setup lang="ts">
// Cómo parte el texto un tokenizador BPE entrenado con el Quijote, después de 0, 10, 100, 1,000 y 5,000 uniones.
// Cada recuadro es un token; «·» es un espacio. Datos: herramientas/laminas/u06_07.py.
import { computed, ref } from 'vue'
import datos from '../datos/u06-07.json'
const props = withDefaults(defineProps<{ inicial?: number }>(), { inicial: 0 })
const etapas = (datos as any).etapas as { uniones: number, vocabulario: number, letras_por_token: number, frases: string[][] }[]
const k = ref(props.inicial)
const E = computed(() => etapas[k.value])
const vis = (t: string) => t.replace(/ /g, '·')
const fmt = (n: number) => n.toLocaleString('en-US')
</script>

<template>
  <div class="bpe">
    <div class="bpe__botones">
      <span class="bpe__et">uniones:</span>
      <button v-for="(e, i) in etapas" :key="e.uniones" :class="{ activo: i === k }" @click="k = i">{{ fmt(e.uniones) }}</button>
    </div>
    <div v-for="(f, j) in E.frases" :key="j" class="bpe__frase">
      <span v-for="(t, i) in f" :key="i" class="bpe__tok" :class="{ par: i % 2 }">{{ vis(t) }}</span>
      <span class="bpe__n">{{ f.length }} tokens</span>
    </div>
    <div class="bpe__datos">
      <span>vocabulario: <b>{{ fmt(E.vocabulario) }}</b> tokens</span>
      <span>en validación, cada token cubre <b>{{ E.letras_por_token.toFixed(2) }}</b> letras en promedio</span>
    </div>
  </div>
</template>

<style scoped>
.bpe { display: flex; flex-direction: column; gap: 12px; }
.bpe__botones { display: flex; gap: 10px; align-items: center; }
.bpe__et { font-size: 19px; color: var(--tenue); margin-right: 4px; }
button { font: inherit; font-size: 19px; font-family: var(--f-codigo); padding: 4px 14px; border-radius: 8px; cursor: pointer;
         border: 2px solid var(--linea); background: #fff; color: var(--marino); }
button.activo { border-color: var(--azul); background: var(--tinte-azul); font-weight: 700; }
.bpe__frase { display: flex; flex-wrap: wrap; gap: 3px; align-items: center; min-height: 36px; }
.bpe__tok { font-family: var(--f-codigo); font-size: 18px; padding: 1px 4px; border-radius: 5px; white-space: pre;
            background: #EFF2F9; border: 1.5px solid #9AA7CF; color: var(--tinta); }
.bpe__tok.par { background: #FBF6E6; border-color: #DDBE6A; }
.bpe__n { margin-left: 12px; font-size: 18px; color: var(--tenue); }
.bpe__datos { display: flex; gap: 40px; font-size: 19px; color: var(--tinta); }
.bpe__datos b { color: var(--azul); }
</style>
