<script setup lang="ts">
// pivot (largo → ancho) y melt (ancho → largo) con colores por papel:
// gris = lo que se queda como identificador (fecha), dorado = lo que pasa de valores a nombres de columna (presa),
// azul = los valores que se acomodan (llenado). Mismos datos que la libreta de presas (15 y 16 de septiembre de 2022).
const props = withDefaults(defineProps<{ modo?: 'pivot' | 'melt' }>(), { modo: 'pivot' })
const presas = ['El Novillo', 'La Angostura', 'Oviachic']   // pivot ordena las columnas alfabéticamente
const fechas = ['2022-09-15', '2022-09-16']
const v: Record<string, number[]> = { 'El Novillo': [99.0, 99.1], 'La Angostura': [89.2, 89.5], 'Oviachic': [36.9, 37.3] }
// melt recorre columna por columna: primero todas las fechas de El Novillo, luego las de La Angostura…
const largo = presas.flatMap(p => fechas.map((f, k) => [f, p, v[p][k]] as [string, string, number]))
const ancho = fechas.map((f, k) => [f, ...presas.map(p => v[p][k])])
const n = (x: number) => x.toFixed(1)
</script>

<template>
  <div class="pm" :class="{ 'pm--melt': props.modo === 'melt' }">
    <table class="pm__t">
      <thead><tr><th class="id">fecha</th><th class="col">presa</th><th class="val">llenado</th></tr></thead>
      <tbody>
        <tr v-for="(r, i) in largo" :key="i">
          <td class="id">{{ r[0] }}</td><td class="col">{{ r[1] }}</td><td class="val num">{{ n(r[2]) }}</td>
        </tr>
      </tbody>
    </table>
    <div class="pm__flecha">{{ props.modo === 'pivot' ? '⟶' : '⟵' }}<code>{{ props.modo }}</code></div>
    <table class="pm__t">
      <thead><tr><th class="id">fecha</th><th v-for="p in presas" :key="p" class="col">{{ p }}</th></tr></thead>
      <tbody>
        <tr v-for="(r, i) in ancho" :key="i">
          <td class="id">{{ r[0] }}</td><td v-for="(x, j) in r.slice(1)" :key="j" class="val num">{{ n(x as number) }}</td>
        </tr>
      </tbody>
    </table>
  </div>
</template>

<style scoped>
.pm { display: flex; align-items: center; justify-content: center; gap: 28px; }
.pm--melt { flex-direction: row-reverse; }
.pm__t { border-collapse: collapse; font: 400 17px var(--f-texto); }
:root .slidev-layout .pm__t th { font: 600 15px var(--f-codigo); padding: 6px 12px 7px; border-bottom: 2px solid var(--marino); text-align: left; text-transform: none; letter-spacing: 0; }
:root .slidev-layout .pm__t td { padding: 3px 12px; font-weight: 400; border-bottom: 1px solid var(--linea); white-space: nowrap; color: var(--tinta); }
.pm__t .num { text-align: right; font-variant-numeric: tabular-nums; }
.pm__t th.id { color: var(--tenue); }
.pm__t th.col, .pm__t td.col { background: #FBF6E6; color: #8A6510; }
.pm__t td.val, .pm__t th.val { background: #EFF2F9; }
.pm__t th.val { color: var(--azul); }
.pm__flecha { display: flex; flex-direction: column; align-items: center; gap: 4px; font-size: 44px; color: var(--azul-claro); }
.pm__flecha code { font-size: 20px; }
</style>
