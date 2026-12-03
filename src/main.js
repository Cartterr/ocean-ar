import { createOcean } from './ocean.js'

const $ = (id) => document.getElementById(id)
const q = new URLSearchParams(location.search)
const lat = +(q.get('lat') ?? -33.05), lon = +(q.get('lon') ?? -71.75) // offshore Valparaíso
const GRIDS = [64, 128, 256, 512]
let N = GRIDS.find((x) => x === +q.get('n')) ?? (matchMedia('(pointer: coarse)').matches ? 128 : 256)
const SIZE = 1000   // simulated patch, metres
const WIDTH = 0.5   // shown patch width, metres (tabletop scale in AR)
const COMPASS = ['N', 'NNE', 'NE', 'ENE', 'E', 'ESE', 'SE', 'SSE', 'S', 'SSW', 'SW', 'WSW', 'W', 'WNW', 'NW', 'NNW']

async function forecast() {
  const url = `https://marine-api.open-meteo.com/v1/marine?latitude=${lat}&longitude=${lon}` +
    '&hourly=wave_height,wave_peak_period,wave_direction&models=ecmwf_wam025&timezone=auto&forecast_days=7'
  const h = (await (await fetch(url)).json()).hourly
  const hours = (h?.time ?? []).map((t, i) => ({ t, hs: h.wave_height[i], tp: h.wave_peak_period[i], dir: h.wave_direction[i] }))
    .filter((x) => [x.hs, x.tp, x.dir].every(Number.isFinite) && x.tp > 1 && x.hs > 0)
  if (!hours.length) throw new Error('No wave forecast at this point (on land?)')
  return hours
}

const label = (x) => `${new Date(x.t).toLocaleString('en', { weekday: 'short', day: 'numeric', month: 'short', hour: 'numeric' })}, ` +
  `Hs ${x.hs.toFixed(1)} m, Tp ${x.tp.toFixed(1)} s, from ${COMPASS[Math.round(x.dir / 22.5) % 16]}`

let hours
try {
  hours = await forecast()
  $('place').textContent = `${Math.abs(lat)}° ${lat < 0 ? 'S' : 'N'}, ${Math.abs(lon)}° ${lon < 0 ? 'W' : 'E'}, ${hours.length} forecast hours`
} catch (e) {
  hours = [{ t: new Date().toISOString(), hs: 2.5, tp: 12, dir: 225 }]
  $('place').textContent = `${e.message}. Showing a default sea.`
}

let ocean = null
const gpuTimes = [], frameTimes = []
async function setGrid(n) {
  const old = ocean
  ocean = null
  old?.destroy()
  N = n
  ocean = await createOcean($('gpu'), n, SIZE)
  ocean.onGpuTime = (ms) => push(gpuTimes, ms)
  $('sA').oninput?.(); $('sB').oninput?.()
  $('grid').value = n
  $('info').textContent = `${n}×${n} FFT per sea, ${SIZE} m patch shown ${WIDTH * 100} cm wide. Left is A, right is B.`
  q.set('n', n); history.replaceState(null, '', `?${q}`)
}
const push = (a, v) => { a.push(v); if (a.length > 4000) a.shift() }
$('grid').onchange = () => setGrid(+$('grid').value)
try {
  await setGrid(N)
} catch (e) {
  $('info').textContent = e.message
  throw e
}

const now = Math.max(0, hours.findIndex((x) => new Date(x.t) >= Date.now()))
for (const [s, slot, start] of [['sA', 0, now], ['sB', 1, Math.min(now + 24, hours.length - 1)]]) {
  const el = $(s)
  el.max = hours.length - 1
  el.value = start
  el.oninput = () => { ocean?.setSea(slot, hours[el.value]); $(s.replace('s', 't')).textContent = label(hours[el.value]) }
  el.oninput()
}
$('sE').oninput = () => { $('tE').textContent = `×${$('sE').value}` }
$('sE').oninput()

// Desktop orbit camera
let yaw = 0.5, pitch = 0.75, dist = 1.2
$('gpu').onpointermove = (e) => {
  if (!e.buttons) return
  yaw -= e.movementX * 0.005
  pitch = Math.min(1.5, Math.max(0.05, pitch + e.movementY * 0.005))
}
$('gpu').onwheel = (e) => { dist = Math.min(5, Math.max(0.3, dist * Math.exp(e.deltaY * 0.001))) }

const I = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
function perspective(fovy, aspect, near, far) {
  const f = 1 / Math.tan(fovy / 2), nf = 1 / (near - far)
  return [f / aspect, 0, 0, 0, 0, f, 0, 0, 0, 0, (far + near) * nf, -1, 0, 0, 2 * far * near * nf, 0]
}
function lookAt(eye) { // towards the origin, y up
  const n = (v) => { const l = Math.hypot(...v); return v.map((c) => c / l) }
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
  const z = n(eye), x = n(cross([0, 1, 0], z)), y = cross(z, x)
  return [x[0], y[0], z[0], 0, x[1], y[1], z[1], 0, x[2], y[2], z[2], 0, -dot(x, eye), -dot(y, eye), -dot(z, eye), 1]
}

const params = () => ({ scale: WIDTH / SIZE, exag: +$('sE').value, choppy: 1, count: $('cmp').checked ? 2 : 1 })

// Frame timing. frame = interval between animation frames (capped by the display refresh),
// GPU = timestamp queries around the compute pass and each render pass, when the browser exposes them.
let xr = null, lastT = 0, shown = 0, views = 1, benching = false
const median = (a, p = 0.5) => { const s = [...a].sort((x, y) => x - y); return s[Math.min(s.length - 1, Math.floor(p * s.length))] ?? NaN }
function tick(t) {
  if (lastT) push(frameTimes, t - lastT)
  lastT = t
  if (t - shown < 500) return
  shown = t
  const f = median(frameTimes.slice(-60)), g = median(gpuTimes.slice(-60))
  $('fps').textContent = `Frame ${f.toFixed(2)} ms (${Math.round(1000 / f)} fps), GPU ${ocean?.timing ? `${g.toFixed(2)} ms` : 'timing not available'}`
}

function loop(t) {
  if (xr) return
  requestAnimationFrame(loop)
  if (!ocean) return
  const c = ocean.canvas, dpr = Math.min(devicePixelRatio, 2)
  const w = Math.round(c.clientWidth * dpr), h = Math.round(c.clientHeight * dpr)
  if (c.width !== w || c.height !== h) { c.width = w; c.height = h }
  const eye = [dist * Math.cos(pitch) * Math.sin(yaw), dist * Math.sin(pitch), dist * Math.cos(pitch) * Math.cos(yaw)]
  ocean.step(t / 1000)
  ocean.render({ proj: perspective(0.8, w / h, 0.01, 50), view: lookAt(eye), model: I, eye, clear: [0.043, 0.086, 0.133, 1], ...params() })
  tick(t)
}
requestAnimationFrame(loop)

// AR. WebGPU draws each XR view into its own canvas, WebGL copies that canvas into the XR layer.
// ponytail: one GPU copy per view per frame; switch to XRGPUBinding once Chrome ships it by default.
if (await navigator.xr?.isSessionSupported('immersive-ar').catch(() => false)) {
  $('ar').hidden = false
  $('ar').onclick = () => (xr ? xr.end() : startAR().catch((e) => { $('info').textContent = `AR failed, ${e.message}` }))
}
$('ui').addEventListener('beforexrselect', (e) => e.preventDefault()) // taps on the panel are not placement taps

async function startAR() {
  const session = await navigator.xr.requestSession('immersive-ar', {
    optionalFeatures: ['hit-test', 'dom-overlay'], domOverlay: { root: $('ui') },
  })
  const gl = document.createElement('canvas').getContext('webgl2', { xrCompatible: true, alpha: true })
  const layer = new XRWebGLLayer(session, gl, { alpha: true, depth: false, antialias: false, framebufferScaleFactor: 0.75 })
  session.updateRenderState({ baseLayer: layer })
  const local = await session.requestReferenceSpace('local')
  const hits = await session.requestHitTestSource?.({ space: await session.requestReferenceSpace('viewer') }).catch(() => null)
  let model = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, -0.6, -1, 1] // in front and below the phone until a surface is found
  let placed = !hits
  session.addEventListener('select', () => { placed = true })

  const sh = (type, src) => { const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s); return s }
  const prog = gl.createProgram()
  gl.attachShader(prog, sh(gl.VERTEX_SHADER, `#version 300 es
    out vec2 uv; void main() { vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2); uv = vec2(p.x, 1.0 - p.y); gl_Position = vec4(p * 2.0 - 1.0, 0, 1); }`))
  gl.attachShader(prog, sh(gl.FRAGMENT_SHADER, `#version 300 es
    precision mediump float; in vec2 uv; uniform sampler2D t; out vec4 o; void main() { o = texture(t, uv); }`))
  gl.linkProgram(prog)
  const tex = gl.createTexture()
  gl.bindTexture(gl.TEXTURE_2D, tex)
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR)
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE)
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE)

  xr = session
  $('ar').textContent = 'Exit AR'
  session.addEventListener('end', () => { xr = null; lastT = 0; $('ar').textContent = 'Enter AR'; requestAnimationFrame(loop) })
  if (q.has('bench')) bench()
  session.requestAnimationFrame(function frame(t, f) {
    session.requestAnimationFrame(frame)
    const pose = f.getViewerPose(local)
    if (!pose || !ocean) return
    const hit = !placed && f.getHitTestResults(hits)[0]?.getPose(local)
    if (hit) model = hit.transform.matrix
    ocean.step(t / 1000)
    gl.bindFramebuffer(gl.FRAMEBUFFER, layer.framebuffer)
    gl.clearColor(0, 0, 0, 0)
    gl.clear(gl.COLOR_BUFFER_BIT)
    gl.useProgram(prog)
    for (const view of pose.views) {
      const vp = layer.getViewport(view), c = ocean.canvas
      if (c.width !== vp.width || c.height !== vp.height) { c.width = vp.width; c.height = vp.height }
      const p = view.transform.position
      ocean.render({ proj: view.projectionMatrix, view: view.transform.inverse.matrix, model, eye: [p.x, p.y, p.z], clear: [0, 0, 0, 0], ...params() })
      gl.viewport(vp.x, vp.y, vp.width, vp.height)
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, c)
      gl.drawArrays(gl.TRIANGLES, 0, 3)
    }
    views = pose.views.length
    tick(t)
  })
}

// Benchmark. Runs every grid size for BENCH_MS after a warm up, then prints one JSON line to the console
// (prefixed OCEAN_AR_BENCH), shows it on the page and keeps it in window.oceanBench.
const BENCH_MS = +(q.get('benchms') ?? 10000)
async function bench() {
  if (benching) return
  benching = true
  $('benchbtn').disabled = true
  const start = N, results = []
  const stats = (a) => ({ median: +median(a).toFixed(3), p95: +median(a, 0.95).toFixed(3), samples: a.length })
  for (const n of GRIDS) {
    $('benchout').textContent = `Benchmark running, ${n}×${n}`
    await setGrid(n)
    await new Promise((r) => setTimeout(r, 1500)) // warm up, pipelines compiled
    frameTimes.length = 0; gpuTimes.length = 0
    await new Promise((r) => setTimeout(r, BENCH_MS))
    results.push({ n, frame_ms: stats(frameTimes), gpu_ms: ocean.timing ? stats(gpuTimes) : null })
  }
  const c = $('gpu')
  const out = {
    app: 'ocean-ar', url: location.href, date: new Date().toISOString(), mode: xr ? 'immersive-ar' : 'page',
    userAgent: navigator.userAgent,
    gpu: { vendor: ocean.info?.vendor, architecture: ocean.info?.architecture, device: ocean.info?.device, description: ocean.info?.description },
    timestampQuery: ocean.timing, render: { width: c.width, height: c.height, views: xr ? views : 1, seas: params().count },
    seconds_per_size: BENCH_MS / 1000,
    notes: 'frame_ms is the animation frame interval, capped by the display refresh. gpu_ms sums timestamp queries around the FFT compute pass and every render pass of the frame (browsers may round timestamps for privacy).',
    results,
  }
  window.oceanBench = out
  console.log('OCEAN_AR_BENCH ' + JSON.stringify(out))
  $('benchout').textContent = JSON.stringify(out, null, 1)
  await setGrid(start)
  $('benchbtn').disabled = false
  benching = false
}
$('benchbtn').onclick = bench
if (q.has('bench') && !xr) bench()
