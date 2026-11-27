<script setup lang="ts">
// Explorador de lo que activa a los canales de una VGG-16 de ImageNet. Arriba se elige la capa; a la izquierda,
// 16 canales de esa capa (los 4 que eligió la libreta, marcados con un punto, y 12 al azar), cada uno con sus
// 9 recortes de fotos de Imagenette que más lo activan; al dar clic en uno, a la derecha se ven en grande sus
// recortes y la imagen sintética que lo maximiza. Datos: herramientas/laminas/u06_04.py (clave explorador).
import { computed, ref } from 'vue'
import datos from '../datos/u06-04.json'
const capas = (datos as any).explorador as {
  nombre: string, canales_total: number, campo: number, lado: number,
  canales: { canal: number, elegido: boolean, parches: string[], maxima: string, act: number, apagado: boolean }[]
}[]
const desc = ['bordes y colores', 'curvas y esquinas', 'texturas y patrones', 'partes de objetos', 'objetos']
const capa = ref(0)
const canal = ref(0)
const C = computed(() => capas[capa.value])
const K = computed(() => C.value.canales[canal.value])
</script>

<template>
  <div class="ex">
    <div class="ex__capas">
      <button v-for="(c, i) in capas" :key="c.nombre" class="ex__capa" :class="{ activa: i === capa }" @click="capa = i">
        <span class="ex__nombre">{{ c.nombre }}</span>
        <span class="ex__desc">{{ desc[i] }}</span>
        <span class="ex__desc">ve {{ c.campo }} px · {{ c.canales_total }} canales</span>
      </button>
    </div>
    <div class="ex__cuerpo">
      <div class="ex__rejilla">
        <button v-for="(k, j) in C.canales" :key="k.canal" class="ex__canal" :class="{ activo: j === canal }" @click="canal = j"
                :title="`canal ${k.canal}`">
          <img v-for="(p, t) in k.parches" :key="t" :src="p" alt="" />
          <span v-if="k.elegido" class="ex__punto" />
        </button>
      </div>
      <div class="ex__detalle">
        <div class="ex__titulo">
          <span class="ex__nombre">{{ C.nombre }} · canal {{ K.canal }}</span>
          <span class="ex__desc">{{ K.elegido ? 'elegido a mano en la libreta' : 'elegido al azar' }}</span>
        </div>
        <div class="ex__grande">
          <div>
            <div class="ex__mosaico">
              <img v-for="(p, t) in K.parches" :key="t" :src="p" :alt="`recorte ${t + 1}`" />
            </div>
            <div class="ex__pie">las 9 fotos que más lo activan, recortadas a {{ C.lado }}&nbsp;×&nbsp;{{ C.lado }}&nbsp;px</div>
          </div>
          <div>
            <img class="ex__maxima" :src="K.maxima" alt="imagen sintética" />
            <div class="ex__pie">la imagen que lo maximiza</div>
          </div>
        </div>
        <div v-if="K.apagado" class="ex__pie" style="color: var(--rojo)">Este canal no se activa con ninguna de las 400 fotos.</div>
      </div>
    </div>
  </div>
</template>

<style scoped>
.ex { display: flex; flex-direction: column; gap: 14px; }
.ex__capas { display: grid; grid-template-columns: repeat(5, 1fr); gap: 10px; }
button { font: inherit; background: none; border: none; padding: 0; cursor: pointer; text-align: left; }
.ex__capa { display: flex; flex-direction: column; padding: 6px 12px; border-radius: 8px; border: 2px solid var(--linea); }
.ex__capa.activa { border-color: var(--azul); background: var(--tinte-azul); }
.ex__nombre { font-family: var(--f-codigo); font-size: 18px; font-weight: 600; color: var(--marino); }
.ex__desc { font-size: 15px; color: var(--tenue); line-height: 1.25; }
.ex__cuerpo { display: grid; grid-template-columns: 384px 1fr; gap: 32px; }
.ex__rejilla { display: grid; grid-template-columns: repeat(4, 1fr); gap: 6px; }
.ex__canal { position: relative; display: grid; grid-template-columns: repeat(3, 1fr); gap: 1px; padding: 3px;
             border-radius: 6px; border: 3px solid transparent; }
.ex__canal.activo { border-color: var(--dorado); }
.ex__canal img, .ex__mosaico img { width: 100%; display: block; image-rendering: auto; }
.ex__punto { position: absolute; top: -4px; right: -4px; width: 12px; height: 12px; border-radius: 50%;
             background: var(--azul); border: 2px solid #fff; }
.ex__detalle { display: flex; flex-direction: column; gap: 8px; }
.ex__titulo { display: flex; align-items: baseline; gap: 14px; }
.ex__grande { display: grid; grid-template-columns: 290px 220px; gap: 28px; align-items: start; }
.ex__mosaico { display: grid; grid-template-columns: repeat(3, 1fr); gap: 3px; }
.ex__maxima { width: 220px; display: block; border-radius: 4px; }
.ex__pie { font-size: 15px; color: var(--tenue); margin-top: 4px; line-height: 1.25; }
</style>
