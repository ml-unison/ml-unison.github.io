<script setup lang="ts">
// Aprendizaje por refuerzo con recompensas verificables, a la manera de GRPO (Shao et al., 2024; DeepSeek-R1, 2025):
// para una pregunta con respuesta comprobable, el modelo escribe G intentos con su razonamiento; un verificador
// (no una persona) da recompensa 1 o 0; la ventaja de cada intento es su recompensa menos el promedio del grupo,
// dividida entre la desviación estándar. Se refuerzan los tokens de los intentos con ventaja positiva.
// paso 0: pregunta e intentos; 1: verificador y recompensas; 2: ventajas y actualización.
withDefaults(defineProps<{ paso?: number }>(), { paso: 2 })
const intentos = [
  { r: '17 + 25 = 42; el doble, 84. Reviso: 84.', resp: '84', ok: 1 },
  { r: '17·2 = 34, 25·2 = 40 → 74.', resp: '74', ok: 0 },
  { r: '17 + 25 = 42, el doble 84.', resp: '84', ok: 1 },
  { r: '17 + 25·2 = 67.', resp: '67', ok: 0 },
]
const media = 0.5, de = 0.5
const W = 1120, H = 400, y0 = 80, dy = 78
</script>

<template>
  <svg class="grafica" :viewBox="`0 0 ${W} ${H}`">
    <rect x="10" y="150" width="190" height="100" rx="10" fill="#EFF2F9" stroke="#24398A" stroke-width="2" />
    <text x="105" y="185" text-anchor="middle" class="rl-t">pregunta</text>
    <text x="105" y="214" text-anchor="middle" class="rl-p">¿2·(17 + 25)?</text>
    <text x="105" y="238" text-anchor="middle" class="rl-m">respuesta: 84</text>
    <g v-for="(it, i) in intentos" :key="i">
      <path :d="`M 202 200 C 230 200, 230 ${y0 + i * dy}, 256 ${y0 + i * dy}`" fill="none" stroke="#8A91A0" stroke-width="2" />
      <rect x="258" :y="y0 + i * dy - 28" width="470" height="56" rx="8" fill="#FFFFFF" stroke="#C9CED8" stroke-width="2" />
      <text x="272" :y="y0 + i * dy - 4" class="rl-m">intento {{ i + 1 }}: {{ it.r }}</text>
      <text x="272" :y="y0 + i * dy + 18" class="rl-p" style="font-size: 18px">respuesta: {{ it.resp }}</text>
      <g :opacity="paso >= 1 ? 1 : 0" class="rl-fade">
        <text x="770" :y="y0 + i * dy + 8" text-anchor="middle" class="rl-r" :style="{ fill: it.ok ? '#24398A' : '#D5433C' }">{{ it.ok ? '✓ 1' : '✗ 0' }}</text>
      </g>
      <g :opacity="paso >= 2 ? 1 : 0" class="rl-fade">
        <text x="880" :y="y0 + i * dy + 8" text-anchor="middle" class="rl-r" :style="{ fill: it.ok ? '#24398A' : '#D5433C' }">{{ ((it.ok - media) / de) > 0 ? '+1' : '−1' }}</text>
        <text x="1000" :y="y0 + i * dy + 8" text-anchor="middle" class="rl-m">{{ it.ok ? 'más probable' : 'menos probable' }}</text>
      </g>
    </g>
    <text x="490" y="30" text-anchor="middle" class="rl-c">el modelo escribe G = 4 intentos</text>
    <text x="770" y="30" text-anchor="middle" class="rl-c" :opacity="paso >= 1 ? 1 : 0">verificador</text>
    <text x="880" y="30" text-anchor="middle" class="rl-c" :opacity="paso >= 2 ? 1 : 0">ventaja</text>
    <text x="1000" y="30" text-anchor="middle" class="rl-c" :opacity="paso >= 2 ? 1 : 0">actualizar</text>
  </svg>
</template>

<style scoped>
.rl-fade { transition: opacity .35s; }
.rl-t { fill: #24398A; font-size: 22px; font-weight: 700; }
.rl-p { fill: #1A2133; font-size: 22px; font-family: var(--f-codigo); }
.rl-m { fill: #5E6678; font-size: 17px; }
.rl-r { font-size: 26px; font-weight: 800; }
.rl-c { fill: #20305A; font-size: 18px; font-weight: 700; letter-spacing: .04em; text-transform: uppercase; }
</style>
