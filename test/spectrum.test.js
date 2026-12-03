import { test } from 'node:test'
import assert from 'node:assert/strict'
import { initialSpectrum } from '../src/spectrum.js'

test('patch energy matches forecast Hs and waves travel away from dir', () => {
  const n = 256, size = 1000, hs = 2.7, tp = 12.8, dir = 228 // waves from the SW
  const h0 = initialSpectrum(n, size, { hs, tp, dir })
  let e = 0, ex = 0, ez = 0
  for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
    const o = (j * n + i) * 4, p = h0[o] ** 2 + h0[o + 1] ** 2
    const kx = i < n / 2 ? i : i - n, kz = j < n / 2 ? j : j - n, k = Math.hypot(kx, kz) || 1
    e += p; ex += p * kx / k; ez += p * kz / k
  }
  const hsSim = 4 * Math.sqrt(2 * e) // var(h) = 2 sum |h0|^2
  assert.ok(Math.abs(hsSim - hs) / hs < 0.05, `Hs ${hsSim.toFixed(2)} vs ${hs}`)
  const bearing = (Math.atan2(ex, -ez) * 180 / Math.PI + 360) % 360 // x east, z south
  assert.ok(Math.abs(bearing - (dir + 180) % 360) < 5, `travels towards ${bearing.toFixed(0)}`)
})
