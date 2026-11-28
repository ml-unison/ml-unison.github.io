<script setup lang="ts">
// El hilo de la presentación: de nuestro transformer del Quijote a un asistente, en cuatro pasos.
// paso 0: todos iguales; paso k: resalta el paso k, los anteriores quedan hechos y los siguientes, tenues.
withDefaults(defineProps<{ paso?: number }>(), { paso: 0 })
const W = 1180, H = 240, Y = 140
const pasos = [
  { x: 270, t: 'tokens', s: 'pedazos de palabra' },
  { x: 500, t: 'escala', s: 'mucho más grande' },
  { x: 730, t: 'conversar', s: 'instrucciones y preferencias' },
  { x: 960, t: 'pensar y actuar', s: 'razonar y usar herramientas' },
]
const estado = (k: number, paso: number) => (paso === 0 || k === paso ? 'activo' : k < paso ? 'hecho' : 'tenue')
</script>

<template>
  <svg class="grafica" :viewBox="`0 0 ${W} ${H}`">
    <line x1="120" :y1="Y" x2="1080" :y2="Y" stroke="#C9CED8" stroke-width="6" stroke-linecap="round" />
    <line v-if="paso > 0" x1="120" :y1="Y" :x2="pasos[paso - 1].x" :y2="Y" stroke="#24398A" stroke-width="6" stroke-linecap="round" />
    <text x="70" :y="Y - 8" text-anchor="middle" class="rc-f">transformer</text>
    <text x="70" :y="Y + 18" text-anchor="middle" class="rc-f">del Quijote</text>
    <text x="1120" :y="Y - 8" text-anchor="middle" class="rc-f">un</text>
    <text x="1120" :y="Y + 18" text-anchor="middle" class="rc-f">asistente</text>

    <g v-for="(p, k) in pasos" :key="p.t" :class="['rc', estado(k + 1, paso)]">
      <!-- dibujos -->
      <g v-if="k === 0">
        <g v-for="(t, j) in ['fer', 'ro', 'car', 'ril']" :key="t">
          <rect :x="p.x - 92 + j * 47" y="52" width="42" height="34" rx="6" class="rc-chip" />
          <text :x="p.x - 71 + j * 47" y="76" text-anchor="middle" class="rc-m">{{ t }}</text>
        </g>
      </g>
      <g v-else-if="k === 1">
        <rect v-for="(h, j) in [8, 18, 34, 58]" :key="j" :x="p.x - 46 + j * 24" :y="96 - h" width="18" :height="h" rx="2" class="rc-dib" />
      </g>
      <g v-else-if="k === 2">
        <path :d="`M ${p.x - 60} 44 h 66 a 8 8 0 0 1 8 8 v 18 a 8 8 0 0 1 -8 8 h -50 l -12 10 v -10 h -4 a 8 8 0 0 1 -8 -8 v -18 a 8 8 0 0 1 8 -8 z`" class="rc-dib" />
        <path :d="`M ${p.x - 4} 62 h 58 a 8 8 0 0 1 8 8 v 16 a 8 8 0 0 1 -8 8 h 0 v 10 l -12 -10 h -38 a 8 8 0 0 1 -8 -8 v -16 a 8 8 0 0 1 8 -8 z`" class="rc-dib2" />
      </g>
      <g v-else>
        <path :d="`M ${p.x + 22} 60 A 26 22 0 1 0 ${p.x + 26} 80`" fill="none" class="rc-linea" />
        <path :d="`M ${p.x + 14} 52 L ${p.x + 24} 61 L ${p.x + 12} 66`" fill="none" class="rc-linea" />
        <text :x="p.x - 4" y="78" text-anchor="middle" class="rc-m">…</text>
        <rect :x="p.x + 40" y="56" width="34" height="30" rx="5" class="rc-chip" />
        <text :x="p.x + 57" y="78" text-anchor="middle" class="rc-m">&lt;/&gt;</text>
      </g>
      <circle :cx="p.x" :cy="Y" r="25" class="rc-c" />
      <text :x="p.x" :y="Y + 9" text-anchor="middle" class="rc-n">{{ k + 1 }}</text>
      <text :x="p.x" :y="Y + 58" text-anchor="middle" class="rc-t">{{ p.t }}</text>
      <text :x="p.x" :y="Y + 86" text-anchor="middle" class="rc-f">{{ p.s }}</text>
    </g>
  </svg>
</template>

<style scoped>
.rc { transition: opacity .3s; }
.rc.tenue { opacity: .3; }
.rc-c { fill: #24398A; stroke: #fff; stroke-width: 4; }
.rc.hecho .rc-c { fill: #20305A; }
.rc.activo .rc-c { fill: #C9971C; }
.rc-n { fill: #fff; font-size: 24px; font-weight: 800; }
.rc-t { fill: #20305A; font-size: 24px; font-weight: 700; }
.rc-f { fill: #5E6678; font-size: 18px; }
.rc-m { fill: #1A2133; font-size: 17px; font-family: var(--f-codigo); }
.rc-chip { fill: #EFF2F9; stroke: #24398A; stroke-width: 1.5; }
.rc-dib { fill: #24398A; }
.rc-dib2 { fill: #C9971C; }
.rc-linea { stroke: #24398A; stroke-width: 3.5; stroke-linecap: round; stroke-linejoin: round; }
</style>
