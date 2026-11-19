<script setup lang="ts">
// El diagrama codificador–decodificador con atención, con los pesos reales del traductor aditivo del ejemplo 8
// para «Ella tiene un gato blanco.» → «she has a white cat . <fin>». paso t (1..7): la palabra que se escribe.
// Datos: herramientas/laminas/u06_06.py → presentaciones/datos/u06-06.json (clave alineacion).
import datos from '../datos/u06-06.json'
withDefaults(defineProps<{ paso?: number }>(), { paso: 4 })
const M = (datos as any).alineacion[0].aditiva
</script>

<template>
  <Seq2SeqDiagrama modo="atencion" :paso="Math.max(paso, 1)" :fuente="M.fuente" :destino="M.destino" :alfas="M.alfa" />
</template>
