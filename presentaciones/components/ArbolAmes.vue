<script setup lang="ts">
// El árbol de regresión de profundidad 3 para el logaritmo del precio en Ames: el modelo completo.
// Cada hoja muestra su predicción en miles de dólares (e elevado al promedio del logaritmo) y cuántas casas caen ahí.
import datos from '../datos/u05-04.json'
import { AZUL, MARINO } from './colores'
type Nodo = { atr: string | null, umbral: number | null, izq: number, der: number, n: number, precio: number }
const nodos = (datos as any).arbol_chico.nodos as Nodo[]
const W = 840, H = 470, top = 30, paso = 124, m = 40
// posición horizontal: las hojas en orden, cada nodo interno al centro de sus hijos
const pos: { x: number, y: number }[] = []
let hoja = 0
const nh = nodos.filter(n => n.atr === null).length
function colocar(k: number, prof: number): number {
  const n = nodos[k]
  const x = n.atr === null
    ? m + (hoja++ + 0.5) * (W - 2 * m) / nh
    : (colocar(n.izq, prof + 1) + colocar(n.der, prof + 1)) / 2
  pos[k] = { x, y: top + prof * paso }
  return x
}
colocar(0, 0)
const aristas = nodos.flatMap((n, k) => n.atr === null ? [] : [
  { de: k, a: n.izq, si: true }, { de: k, a: n.der, si: false }])
// nombres cortos: los umbrales de calidad quedan entre enteros (6.5); los de área y barrio se redondean
const CORTO: Record<string, (u: number) => string> = {
  calidad: u => `calidad ≤ ${u}`, area: u => `área ≤ ${Math.round(u)} m²`, barrio: u => `barrio ≤ ${Math.round(u)} mil`,
}
const etiqueta = (n: Nodo) => (CORTO[n.atr!] ?? (u => `${n.atr} ≤ ${u}`))(n.umbral!)
</script>

<template>
  <svg class="grafica" :viewBox="`0 0 ${W} ${H}`" role="img" aria-label="Árbol de regresión de profundidad 3 para el precio de las casas de Ames">
    <g v-for="(e, i) in aristas" :key="i">
      <line :x1="pos[e.de].x" :y1="pos[e.de].y + 16" :x2="pos[e.a].x" :y2="pos[e.a].y - 22" :stroke="MARINO" stroke-width="2" />
      <text :x="(pos[e.de].x + pos[e.a].x) / 2 + (e.si ? -14 : 14)" :y="(pos[e.de].y + pos[e.a].y) / 2 + 4"
        :text-anchor="e.si ? 'end' : 'start'" style="font-size: 18px; fill: #5A6275">{{ e.si ? 'sí' : 'no' }}</text>
    </g>
    <g v-for="(n, k) in nodos" :key="k" :transform="`translate(${pos[k].x}, ${pos[k].y})`">
      <template v-if="n.atr !== null">
        <rect :x="-etiqueta(n).length * 5.6 - 12" y="-20" :width="etiqueta(n).length * 11.2 + 24" height="38" rx="19"
          fill="#fff" :stroke="AZUL" stroke-width="2" />
        <text text-anchor="middle" y="7" style="font-size: 20px; fill: #1A2133; font-weight: 600">{{ etiqueta(n) }}</text>
      </template>
      <template v-else>
        <circle r="8" cy="-8" :fill="AZUL" />
        <text text-anchor="middle" y="26" style="font-size: 22px; fill: #1A2133; font-weight: 650">{{ n.precio }} mil</text>
        <text text-anchor="middle" y="50" style="font-size: 17px; fill: #5A6275">{{ n.n }} casas</text>
      </template>
    </g>
  </svg>
</template>
