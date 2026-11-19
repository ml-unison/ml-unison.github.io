<script setup lang="ts">
// Un agente: el modelo de lenguaje en un ciclo razonar → usar una herramienta → observar el resultado, hasta
// terminar la tarea (a la manera de ReAct, Yao et al., 2022). modo 'varios': un orquestador reparte la tarea
// entre subagentes que trabajan en paralelo, cada uno con su propio contexto, y combina sus resultados.
withDefaults(defineProps<{ modo?: 'uno' | 'varios' }>(), { modo: 'uno' })
const herramientas = ['buscar en la web', 'ejecutar código', 'leer y escribir archivos', 'consultar una base de datos']
const W = 1000, H = 420
</script>

<template>
  <svg class="grafica" :viewBox="`0 0 ${W} ${H}`">
    <defs>
      <marker id="ag-f" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#1A2133" /></marker>
      <marker id="ag-d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#A87C12" /></marker>
    </defs>
    <template v-if="modo === 'uno'">
      <rect x="20" y="180" width="160" height="60" rx="10" fill="#FFFFFF" stroke="#8A91A0" stroke-width="2" />
      <text x="100" y="217" text-anchor="middle" class="ag-t">tarea</text>
      <line x1="182" y1="210" x2="318" y2="210" stroke="#1A2133" stroke-width="2" marker-end="url(#ag-f)" />
      <rect x="320" y="160" width="220" height="100" rx="14" fill="#20305A" />
      <text x="430" y="203" text-anchor="middle" class="ag-b">modelo de</text>
      <text x="430" y="232" text-anchor="middle" class="ag-b">lenguaje</text>
      <!-- ciclo -->
      <path d="M 540 185 C 640 100, 700 100, 718 112" fill="none" stroke="#C9971C" stroke-width="3" marker-end="url(#ag-d)" />
      <text x="600" y="110" text-anchor="middle" class="ag-c">acción</text>
      <path d="M 718 308 C 700 320, 640 320, 542 236" fill="none" stroke="#C9971C" stroke-width="3" marker-end="url(#ag-d)" />
      <text x="600" y="330" text-anchor="middle" class="ag-c">observación</text>
      <rect x="720" y="90" width="260" height="240" rx="12" fill="#FBF6E6" stroke="#C9971C" stroke-width="2" />
      <text x="850" y="124" text-anchor="middle" class="ag-t" style="fill: #A87C12">herramientas</text>
      <text v-for="(h, i) in herramientas" :key="h" x="740" :y="168 + i * 42" class="ag-m">· {{ h }}</text>
      <line x1="430" y1="262" x2="430" y2="370" stroke="#1A2133" stroke-width="2" marker-end="url(#ag-f)" />
      <text x="430" y="400" text-anchor="middle" class="ag-t">resultado, cuando decide que terminó</text>
      <text x="300" y="130" text-anchor="middle" class="ag-m" style="font-size: 17px">razona en texto antes de cada acción</text>
    </template>
    <template v-else>
      <rect x="20" y="180" width="140" height="60" rx="10" fill="#FFFFFF" stroke="#8A91A0" stroke-width="2" />
      <text x="90" y="217" text-anchor="middle" class="ag-t">tarea</text>
      <line x1="162" y1="210" x2="238" y2="210" stroke="#1A2133" stroke-width="2" marker-end="url(#ag-f)" />
      <rect x="240" y="160" width="200" height="100" rx="14" fill="#20305A" />
      <text x="340" y="203" text-anchor="middle" class="ag-b">orquestador</text>
      <text x="340" y="232" text-anchor="middle" class="ag-b" style="font-size: 17px; font-weight: 400">planea y reparte</text>
      <g v-for="i in 3" :key="i">
        <path :d="`M 442 210 C 500 210, 500 ${70 + (i - 1) * 140}, 556 ${70 + (i - 1) * 140}`" fill="none" stroke="#1A2133" stroke-width="2" marker-end="url(#ag-f)" />
        <rect x="560" :y="40 + (i - 1) * 140" width="200" height="60" rx="10" fill="#EFF2F9" stroke="#24398A" stroke-width="2" />
        <text x="660" :y="66 + (i - 1) * 140" text-anchor="middle" class="ag-t">subagente {{ i }}</text>
        <text x="660" :y="88 + (i - 1) * 140" text-anchor="middle" class="ag-m" style="font-size: 15px">su contexto y sus herramientas</text>
        <path :d="`M 762 ${70 + (i - 1) * 140} C 820 ${70 + (i - 1) * 140}, 820 210, 858 210`" fill="none" stroke="#C9971C" stroke-width="2" marker-end="url(#ag-d)" />
      </g>
      <rect x="860" y="180" width="130" height="60" rx="10" fill="#FBF6E6" stroke="#C9971C" stroke-width="2" />
      <text x="925" y="217" text-anchor="middle" class="ag-t" style="fill: #A87C12">síntesis</text>
      <text x="340" y="300" text-anchor="middle" class="ag-m">en paralelo, y cada uno</text>
      <text x="340" y="324" text-anchor="middle" class="ag-m">con la ventana de contexto limpia</text>
    </template>
  </svg>
</template>

<style scoped>
.ag-t { fill: #1A2133; font-size: 21px; font-weight: 700; }
.ag-b { fill: #FFFFFF; font-size: 23px; font-weight: 700; }
.ag-c { fill: #A87C12; font-size: 19px; font-weight: 700; }
.ag-m { fill: #5E6678; font-size: 19px; }
</style>
