<script setup lang="ts">
// Traducciones de oraciones de prueba (de 4 a 19 palabras) por los traductores del ejemplo 8, con la referencia
// de Tatoeba. modelos: qué salidas mostrar ('sin', 'aditiva', 'producto').
// Datos: herramientas/laminas/u06_06.py → presentaciones/datos/u06-06.json (clave ejemplos).
import datos from '../datos/u06-06.json'
const props = withDefaults(defineProps<{ modelos?: string[] }>(), { modelos: () => ['sin'] })
const E = (datos as any).ejemplos
const nombre: Record<string, string> = { sin: 'sin atención', aditiva: 'aditiva', producto: 'producto punto' }
</script>

<template>
  <table class="te">
    <tbody>
      <template v-for="(e, i) in E" :key="i">
        <tr class="te__fuente"><td colspan="2">{{ e.fuente }} <span>({{ e.tokens }} palabras)</span></td></tr>
        <tr><td class="te__et">referencia</td><td class="te__ref">{{ e.referencia }}</td></tr>
        <tr v-for="m in props.modelos" :key="m"><td class="te__et">{{ nombre[m] }}</td><td>{{ e[m] }}</td></tr>
      </template>
    </tbody>
  </table>
</template>

<style scoped>
.te { width: 100%; font-size: 17px; }
.te td { padding: 3px 8px; border: none; vertical-align: top; }
.te__fuente td { padding-top: 12px; font-weight: 650; color: var(--marino); font-size: 18px; border-top: 1px solid var(--linea); }
.te__fuente span { font-weight: 400; color: var(--tenue); font-size: 15px; }
.te__et { color: var(--tenue); font-size: 14px; white-space: nowrap; width: 110px; }
.te__ref { color: var(--azul); }
</style>
