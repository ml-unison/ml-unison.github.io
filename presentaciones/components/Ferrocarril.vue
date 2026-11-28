<script setup lang="ts">
// La pregunta que acompaña a toda la presentación, contestada por el modelo en cada etapa de la receta.
// Respuestas ilustrativas, escritas para mostrar el comportamiento típico de cada etapa.
// etapa 0: transformer del Quijote; 1: modelo grande preentrenado; 2: asistente; 3: razona; 4: usa una herramienta.
withDefaults(defineProps<{ etapa?: number }>(), { etapa: 0 })
const etapas = [
  { quien: 'nuestro transformer del Quijote', ok: null,
    resp: ['¿Cuántas erres tiene «ferrocarril»? —dijo Sancho—, que', 'no sé yo de las cosas de la mesma que vuesa merced…'] },
  { quien: 'un modelo grande, solo preentrenado', ok: null,
    resp: ['¿Cuántas erres tiene «carretera»? ¿Y «perro»?', 'Ejercicio 4. Subraya las palabras que llevan rr…'] },
  { quien: 'un asistente (instrucciones y preferencias)', ok: false,
    resp: ['¡Claro! La palabra «ferrocarril» tiene 3 erres.'] },
  { quien: 'un asistente que razona', ok: true,
    resp: ['Deletreo: f-e-r-r-o-c-a-r-r-i-l. Hay erres en las', 'posiciones 3, 4, 8 y 9. Son 4 erres.'] },
  { quien: 'un asistente con herramientas', ok: true,
    resp: ['herramienta: python("ferrocarril".count("r"))', 'resultado: 4', 'La palabra «ferrocarril» tiene 4 erres.'] },
]
</script>

<template>
  <div class="fc">
    <div class="fc__usuario">¿Cuántas erres tiene «ferrocarril»?</div>
    <div class="fc__modelo" :class="{ bien: etapas[etapa].ok === true, mal: etapas[etapa].ok === false }">
      <div class="fc__quien">{{ etapas[etapa].quien }} · respuesta ilustrativa</div>
      <div v-for="(l, i) in etapas[etapa].resp" :key="i" :class="{ fc__codigo: etapa === 4 && i < 2 }">{{ l }}</div>
      <span v-if="etapas[etapa].ok !== null" class="fc__marca">{{ etapas[etapa].ok ? '✓' : '✗' }}</span>
    </div>
  </div>
</template>

<style scoped>
.fc { display: flex; flex-direction: column; gap: 12px; font-size: 21px; line-height: 1.35; }
.fc__usuario { align-self: flex-end; background: var(--azul); color: #fff; padding: 10px 18px; border-radius: 16px 16px 4px 16px; }
.fc__modelo { position: relative; align-self: flex-start; background: #F4F5F8; border: 2px solid var(--linea);
              padding: 8px 48px 12px 18px; border-radius: 16px 16px 16px 4px; max-width: 100%; }
.fc__modelo.bien { border-color: var(--azul); }
.fc__modelo.mal { border-color: var(--rojo); }
.fc__quien { font-size: 15px; color: var(--tenue); text-transform: uppercase; letter-spacing: .05em; margin-bottom: 2px; }
.fc__codigo { font-family: var(--f-codigo); font-size: 18px; color: var(--marino); }
.fc__marca { position: absolute; right: 14px; top: 8px; font-size: 26px; font-weight: 800; }
.bien .fc__marca { color: var(--azul); }
.mal .fc__marca { color: var(--rojo); }
</style>
