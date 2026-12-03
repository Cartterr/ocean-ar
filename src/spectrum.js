// Directional JONSWAP spectrum sampled on an N x N wavenumber grid.
// Pure JS, no DOM, so `node --test` can check it.
export const G = 9.81

// JONSWAP in angular frequency (Goda's form, driven by Hs and Tp).
export function jonswap(w, hs, tp, gamma = 3.3) {
  const wp = 2 * Math.PI / tp
  const sigma = w <= wp ? 0.07 : 0.09
  const r = Math.exp(-((w - wp) ** 2) / (2 * sigma ** 2 * wp ** 2))
  return hs * hs * wp ** 4 * w ** -5 * Math.exp(-1.25 * (wp / w) ** 4) * gamma ** r
}

// Keep the energetic band only (ω < 3 ωp). The tail holds about 1% of the energy but most of the slope,
// which turns into noise once heights are exaggerated for a tabletop view.
const CUT = 3

// Spreading cos^(2s)(dθ/2) around the mean propagation direction.
const SPREAD = 10
const spread = (dth) => Math.cos(dth / 2) ** (2 * SPREAD)

function rng(seed) { // mulberry32 + Box-Muller, deterministic so both days share phases
  let a = seed >>> 0
  const u = () => {
    a = (a + 0x6d2b79f5) >>> 0
    let t = Math.imul(a ^ (a >>> 15), 1 | a)
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
    return (((t ^ (t >>> 14)) >>> 0) + 1) / 4294967297
  }
  return () => Math.sqrt(-2 * Math.log(u())) * Math.cos(2 * Math.PI * u())
}

// Scene axes: x east, z south (north is -z). dir is the compass bearing waves come FROM (degrees).
// Returns Float32Array of vec4 per grid cell in FFT order:
// (h0(k).re, h0(k).im, conj(h0(-k)).re, conj(h0(-k)).im)
// Amplitudes are rescaled so the patch holds exactly the forecast energy, 4 sqrt(m0) = Hs.
export function initialSpectrum(n, size, { hs, tp, dir }, seed = 7) {
  const dk = 2 * Math.PI / size
  const towards = (dir + 180) * Math.PI / 180
  const gauss = rng(seed)
  const amp = new Float32Array(n * n * 2)
  let m0 = 0
  for (let j = 0; j < n; j++) {
    for (let i = 0; i < n; i++) {
      const kx = dk * (i < n / 2 ? i : i - n)
      const kz = dk * (j < n / 2 ? j : j - n)
      const k = Math.hypot(kx, kz)
      const a = gauss(), b = gauss()
      const w = Math.sqrt(G * k)
      if (k === 0 || w > CUT * 2 * Math.PI / tp) continue
      const sk = jonswap(w, hs, tp) * G / (2 * w) // S(ω) dω/dk
      let dth = Math.atan2(kx, -kz) - towards
      dth = Math.atan2(Math.sin(dth), Math.cos(dth))
      const psi = sk * spread(dth) / k * dk * dk // energy in this cell, up to a constant
      const s = Math.sqrt(psi) / 2 // E|h0|^2 = psi / 2, and h = 2 Re(sum h0 e^i..) -> var(h) = sum psi
      amp[(j * n + i) * 2] = s * a
      amp[(j * n + i) * 2 + 1] = s * b
      m0 += 2 * s * s * (a * a + b * b) // realized variance, so this exact patch has the forecast Hs
    }
  }
  const scale = m0 > 0 ? (hs / 4) / Math.sqrt(m0) : 0
  const out = new Float32Array(n * n * 4)
  for (let j = 0; j < n; j++) {
    for (let i = 0; i < n; i++) {
      const p = (j * n + i) * 2, q = (((n - j) % n) * n + (n - i) % n) * 2, o = (j * n + i) * 4
      out[o] = amp[p] * scale
      out[o + 1] = amp[p + 1] * scale
      out[o + 2] = amp[q] * scale
      out[o + 3] = -amp[q + 1] * scale
    }
  }
  return out
}
