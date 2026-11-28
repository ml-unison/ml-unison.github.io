<script setup lang="ts">
// Una conversación, tal como la ve el modelo: un solo texto con tokens especiales que marcan quién habla.
// En el ajuste por instrucciones la pérdida se calcula solo en los tokens de la respuesta (en azul).
// La partición en tokens es ilustrativa.
withDefaults(defineProps<{ perdida?: boolean }>(), { perdida: true })
const partes = [
  { t: ['<|usuario|>'], esp: true },
  { t: ['¿', 'Cuál', ' es', ' la', ' capital', ' de', ' Son', 'ora', '?'] },
  { t: ['<|fin|>', '<|asistente|>'], esp: true },
  { t: ['La', ' capital', ' de', ' Son', 'ora', ' es', ' Her', 'mos', 'illo', '.'], resp: true },
  { t: ['<|fin|>'], esp: true, resp: true },
]
</script>

<template>
  <div class="cd">
    <template v-for="(p, i) in partes" :key="i">
      <span v-for="(t, j) in p.t" :key="j" class="cd__tok"
            :class="{ esp: p.esp, resp: perdida && p.resp }">{{ t.replace(/ /g, '·') }}</span>
    </template>
  </div>
</template>

<style scoped>
.cd { display: flex; flex-wrap: wrap; gap: 5px; align-items: center; }
.cd__tok { font-family: var(--f-codigo); font-size: 20px; padding: 3px 6px; border-radius: 5px; white-space: pre; font-variant-ligatures: none;
           background: #F4F5F8; border: 1.5px solid #C9CED8; color: var(--tinta); }
.cd__tok.esp { background: #20305A; border-color: #20305A; color: #fff; font-size: 17px; }
.cd__tok.resp { background: #EFF2F9; border-color: var(--azul); color: var(--azul); font-weight: 600; }
.cd__tok.esp.resp { background: var(--azul); color: #fff; }
</style>
