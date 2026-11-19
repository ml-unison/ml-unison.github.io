<script setup lang="ts">
// La arquitectura del transformer de «Attention is all you need» (Vaswani et al., 2017, fig. 1), redibujada.
// paso 0: entradas, encajes y posición; 1: el codificador; 2: el decodificador con su autoatención
// enmascarada; 3: la atención cruzada (consultas del decodificador, claves y valores del codificador);
// 4: la salida (lineal + softmax). `resalta` enciende un tipo de caja: 'atencion', 'mlp', 'suma', 'posicion'.
const props = withDefaults(defineProps<{ paso?: number, resalta?: string }>(), { paso: 4, resalta: '' })
const W = 1060, H = 780
const xe = 250, xd = 760, an = 300
type Caja = { y: number, t: string, tipo: string, h?: number, sub?: string }
// cajas de abajo hacia arriba (y del centro)
const encoder: Caja[] = [
  { y: 560, t: 'Atención de varias cabezas', tipo: 'atencion' },
  { y: 500, t: 'Sumar y normalizar', tipo: 'suma', h: 34 },
  { y: 430, t: 'MLP por posición', tipo: 'mlp' },
  { y: 370, t: 'Sumar y normalizar', tipo: 'suma', h: 34 },
]
const decoder: Caja[] = [
  { y: 560, t: 'Atención enmascarada', tipo: 'atencion', sub: 'de varias cabezas' },
  { y: 500, t: 'Sumar y normalizar', tipo: 'suma', h: 34 },
  { y: 420, t: 'Atención cruzada', tipo: 'atencion', sub: 'de varias cabezas' },
  { y: 360, t: 'Sumar y normalizar', tipo: 'suma', h: 34 },
  { y: 290, t: 'MLP por posición', tipo: 'mlp' },
  { y: 230, t: 'Sumar y normalizar', tipo: 'suma', h: 34 },
]
const color: Record<string, [string, string]> = {
  atencion: ['#FBF6E6', '#C9971C'], mlp: ['#EFF2F9', '#24398A'], suma: ['#F6F7FA', '#8A91A0'],
  encaje: ['#FFFFFF', '#5E6678'], salida: ['#EFF2F9', '#20305A'],
}
const op = (tipo: string) => (!props.resalta || props.resalta === tipo ? 1 : 0.25)
const vis = (p: number) => (props.paso >= p ? 1 : 0)
</script>

<template>
  <svg class="grafica" :viewBox="`0 0 ${W} ${H}`">
    <defs>
      <marker id="ta-f" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#1A2133" /></marker>
      <marker id="ta-d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#A87C12" /></marker>
    </defs>

    <!-- entradas, encajes y posición (paso 0) -->
    <g v-for="(lado, j) in [{ x: xe, t: 'oración fuente', p: 0 }, { x: xd, t: 'salida hasta t − 1 (desplazada)', p: 2 }]" :key="j" :opacity="vis(lado.p)" class="ta-fade">
      <text :x="lado.x" y="768" text-anchor="middle" class="ta-et">{{ lado.t }}</text>
      <line :x1="lado.x" y1="745" :x2="lado.x" y2="722" stroke="#1A2133" stroke-width="2" marker-end="url(#ta-f)" />
      <rect :x="lado.x - an / 2" y="684" :width="an" height="36" rx="6" :fill="color.encaje[0]" :stroke="color.encaje[1]" stroke-width="2" />
      <text :x="lado.x" y="709" text-anchor="middle" class="ta-t">encaje</text>
      <line :x1="lado.x" y1="684" :x2="lado.x" y2="660" stroke="#1A2133" stroke-width="2" marker-end="url(#ta-f)" />
      <g :opacity="op('posicion')">
        <circle :cx="lado.x" cy="642" r="16" fill="#FFFFFF" stroke="#20305A" stroke-width="2" />
        <text :x="lado.x" y="649" text-anchor="middle" style="fill: #20305A; font-size: 22px; font-weight: 800">+</text>
        <path :d="`M ${lado.x + (j === 0 ? -118 : 72)} 642 q 8 -14 16 0 t 16 0 t 16 0`" fill="none" stroke="#C9971C" stroke-width="2.5" />
        <line :x1="lado.x + (j === 0 ? -66 : 68)" y1="642" :x2="lado.x + (j === 0 ? -18 : 18)" y2="642" stroke="#1A2133" stroke-width="1.5" marker-end="url(#ta-f)" v-if="j === 0" />
        <line :x1="lado.x + 70" y1="642" :x2="lado.x + 18" y2="642" stroke="#1A2133" stroke-width="1.5" marker-end="url(#ta-f)" v-else />
        <text :x="lado.x + (j === 0 ? -96 : 96)" y="676" text-anchor="middle" class="ta-mini">posición</text>
      </g>
      <line :x1="lado.x" y1="626" :x2="lado.x" :y2="j === 0 ? 582 : 582" stroke="#1A2133" stroke-width="2" marker-end="url(#ta-f)" />
    </g>

    <!-- codificador (paso 1) -->
    <g :opacity="vis(1)" class="ta-fade">
      <rect :x="xe - an / 2 - 26" y="340" :width="an + 52" height="270" rx="16" fill="none" stroke="#C9CED8" stroke-width="2" />
      <text :x="xe - an / 2 - 40" y="480" text-anchor="end" class="ta-n">N ×</text>
      <text :x="xe" y="330" text-anchor="middle" class="ta-tit">codificador</text>
      <g v-for="(c, i) in encoder" :key="'e' + i" :opacity="op(c.tipo)">
        <rect :x="xe - an / 2" :y="c.y - (c.h ?? 48) / 2" :width="an" :height="c.h ?? 48" rx="6" :fill="color[c.tipo][0]" :stroke="color[c.tipo][1]" stroke-width="2" />
        <text :x="xe" :y="c.y + 7" text-anchor="middle" class="ta-t">{{ c.t }}</text>
      </g>
      <line :x1="xe" y1="536" :x2="xe" y2="519" stroke="#1A2133" stroke-width="2" marker-end="url(#ta-f)" />
      <line :x1="xe" y1="483" :x2="xe" y2="456" stroke="#1A2133" stroke-width="2" marker-end="url(#ta-f)" />
      <line :x1="xe" y1="406" :x2="xe" y2="389" stroke="#1A2133" stroke-width="2" marker-end="url(#ta-f)" />
      <!-- residuales -->
      <path :d="`M ${xe} 598 L ${xe - an / 2 - 14} 598 L ${xe - an / 2 - 14} 500 L ${xe - an / 2 - 2} 500`" fill="none" stroke="#8A91A0" stroke-width="2" marker-end="url(#ta-f)" :opacity="op('suma')" />
      <path :d="`M ${xe} 470 L ${xe - an / 2 - 14} 470 L ${xe - an / 2 - 14} 370 L ${xe - an / 2 - 2} 370`" fill="none" stroke="#8A91A0" stroke-width="2" marker-end="url(#ta-f)" :opacity="op('suma')" />
      <!-- tres flechas a la atención: Q, K, V de la misma secuencia -->
      <text :x="xe + an / 2 + 8" y="596" class="ta-mini">𝐐 𝐊 𝐕</text>
      <!-- salida del codificador -->
      <path :d="`M ${xe} 353 L ${xe} 300 L ${xe + an / 2 + 30} 300`" fill="none" stroke="#1A2133" stroke-width="2" />
    </g>

    <!-- decodificador (paso 2) -->
    <g :opacity="vis(2)" class="ta-fade">
      <rect :x="xd - an / 2 - 26" y="200" :width="an + 52" height="410" rx="16" fill="none" stroke="#C9CED8" stroke-width="2" />
      <text :x="xd + an / 2 + 30" y="290" class="ta-n">× N</text>
      <text :x="xd" y="190" text-anchor="middle" class="ta-tit">decodificador</text>
      <g v-for="(c, i) in decoder" :key="'d' + i" :opacity="i === 2 || i === 3 ? Math.min(op(c.tipo), vis(3)) : op(c.tipo)" class="ta-fade">
        <rect :x="xd - an / 2" :y="c.y - (c.h ?? 48) / 2" :width="an" :height="c.h ?? 48" rx="6" :fill="color[c.tipo][0]" :stroke="color[c.tipo][1]" stroke-width="2" />
        <text :x="xd" :y="c.y + (c.sub ? -2 : 7)" text-anchor="middle" class="ta-t">{{ c.t }}</text>
        <text v-if="c.sub" :x="xd" :y="c.y + 17" text-anchor="middle" class="ta-mini">{{ c.sub }}</text>
      </g>
      <line :x1="xd" y1="536" :x2="xd" y2="519" stroke="#1A2133" stroke-width="2" marker-end="url(#ta-f)" />
      <path :d="`M ${xd} 483 L ${xd} ${props.paso >= 3 ? 446 : 309}`" fill="none" stroke="#1A2133" stroke-width="2" marker-end="url(#ta-f)" />
      <g :opacity="vis(3)">
        <line :x1="xd" y1="396" :x2="xd" y2="379" stroke="#1A2133" stroke-width="2" marker-end="url(#ta-f)" />
        <line :x1="xd" y1="343" :x2="xd" y2="316" stroke="#1A2133" stroke-width="2" marker-end="url(#ta-f)" />
      </g>
      <line :x1="xd" y1="266" :x2="xd" y2="249" stroke="#1A2133" stroke-width="2" marker-end="url(#ta-f)" />
      <g :opacity="op('suma')">
        <path :d="`M ${xd} 598 L ${xd + an / 2 + 14} 598 L ${xd + an / 2 + 14} 500 L ${xd + an / 2 + 2} 500`" fill="none" stroke="#8A91A0" stroke-width="2" marker-end="url(#ta-f)" />
        <path :d="`M ${xd} 330 L ${xd + an / 2 + 14} 330 L ${xd + an / 2 + 14} 230 L ${xd + an / 2 + 2} 230`" fill="none" stroke="#8A91A0" stroke-width="2" marker-end="url(#ta-f)" />
        <path v-if="paso >= 3" :d="`M ${xd} 470 L ${xd + an / 2 + 14} 470 L ${xd + an / 2 + 14} 360 L ${xd + an / 2 + 2} 360`" fill="none" stroke="#8A91A0" stroke-width="2" marker-end="url(#ta-f)" />
      </g>
      <text :x="xd - an / 2 - 10" y="596" text-anchor="end" class="ta-mini">𝐐 𝐊 𝐕</text>
      <text :x="xd + an / 2 + 30" y="548" class="ta-mini" style="fill: #D5433C">sin ver</text>
      <text :x="xd + an / 2 + 30" y="568" class="ta-mini" style="fill: #D5433C">el futuro</text>
    </g>

    <!-- atención cruzada (paso 3) -->
    <g :opacity="vis(3)" class="ta-fade">
      <path :d="`M ${xe + an / 2 + 30} 300 L ${xd - an / 2 - 60} 300 L ${xd - an / 2 - 60} 420 L ${xd - an / 2 - 2} 420`" fill="none" stroke="#C9971C" stroke-width="3.5" marker-end="url(#ta-d)" />
      <text :x="(xe + xd) / 2 - 20" y="288" text-anchor="middle" class="ta-mini" style="fill: #A87C12; font-weight: 700">𝐊, 𝐕 del codificador</text>
      <text :x="xd + an / 2 + 30" y="420" class="ta-mini">𝐐 de aquí</text>
    </g>

    <!-- salida (paso 4) -->
    <g :opacity="vis(4)" class="ta-fade">
      <line :x1="xd" y1="213" :x2="xd" y2="150" stroke="#1A2133" stroke-width="2" marker-end="url(#ta-f)" />
      <rect :x="xd - an / 2" y="112" :width="an" height="36" rx="6" :fill="color.salida[0]" :stroke="color.salida[1]" stroke-width="2" />
      <text :x="xd" y="137" text-anchor="middle" class="ta-t">lineal</text>
      <line :x1="xd" y1="112" :x2="xd" y2="90" stroke="#1A2133" stroke-width="2" marker-end="url(#ta-f)" />
      <rect :x="xd - an / 2" y="52" :width="an" height="36" rx="6" :fill="color.salida[0]" :stroke="color.salida[1]" stroke-width="2" />
      <text :x="xd" y="77" text-anchor="middle" class="ta-t">softmax</text>
      <line :x1="xd" y1="52" :x2="xd" y2="30" stroke="#1A2133" stroke-width="2" marker-end="url(#ta-f)" />
      <text :x="xd" y="18" text-anchor="middle" class="ta-et">P(palabra t | fuente, palabras &lt; t)</text>
    </g>
  </svg>
</template>

<style scoped>
.ta-fade { transition: opacity .35s; }
.ta-t { fill: #1A2133; font-size: 23px; font-weight: 600; }
.ta-et { fill: #1A2133; font-size: 22px; }
.ta-mini { fill: #5E6678; font-size: 19px; }
.ta-n { fill: #20305A; font-size: 24px; font-weight: 800; }
.ta-tit { fill: #24398A; font-size: 20px; font-weight: 700; letter-spacing: .06em; text-transform: uppercase; }
</style>
