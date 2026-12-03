import code from './ocean.wgsl?raw'
import { initialSpectrum } from './spectrum.js'

// WebGPU FFT ocean with two simulations (A, B) drawn side by side.
export async function createOcean(canvas, n, size) {
  const adapter = await navigator.gpu?.requestAdapter()
  if (!adapter) throw new Error('This browser has no WebGPU. Try Chrome 121 or newer.')
  const timing = adapter.features.has('timestamp-query')
  const device = await adapter.requestDevice({ requiredFeatures: timing ? ['timestamp-query'] : [] })
  const ctx = canvas.getContext('webgpu')
  const format = navigator.gpu.getPreferredCanvasFormat()
  ctx.configure({ device, format, alphaMode: 'premultiplied' })

  const U = GPUBufferUsage
  const buffer = (bytes, usage) => device.createBuffer({ size: bytes, usage })
  const field = 2 * n * n * 16
  const h0 = buffer(field, U.STORAGE | U.COPY_DST)
  const rows = buffer(field, U.STORAGE)
  const disp = buffer(field, U.STORAGE)
  const simU = buffer(16, U.UNIFORM | U.COPY_DST)
  const viewU = buffer(224, U.UNIFORM | U.COPY_DST)

  const module = device.createShaderModule({ code })
  const constants = { N: n, LOGN: Math.log2(n), WG: Math.min(n, 256) }
  const compute = (entryPoint) => device.createComputePipeline({ layout: 'auto', compute: { module, entryPoint, constants } })
  const rowPipe = compute('rowPass'), colPipe = compute('colPass')
  const drawPipe = device.createRenderPipeline({
    layout: 'auto',
    vertex: { module, entryPoint: 'vs', constants: { N: n } },
    fragment: { module, entryPoint: 'fs', targets: [{ format }] },
    depthStencil: { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less' },
  })
  const group = (pipe, bindings) => device.createBindGroup({
    layout: pipe.getBindGroupLayout(0),
    entries: Object.entries(bindings).map(([b, buffer]) => ({ binding: +b, resource: { buffer } })),
  })
  const rowGroup = group(rowPipe, { 0: simU, 1: h0, 2: rows })
  const colGroup = group(colPipe, { 2: rows, 3: disp })
  const drawGroup = group(drawPipe, { 0: simU, 4: disp, 5: viewU })

  let depth
  const viewData = new Float32Array(56)

  // GPU time per frame from timestamp queries: slots 0,1 bracket the compute pass, then one pair per rendered view.
  const SLOTS = 10
  const qs = timing && device.createQuerySet({ type: 'timestamp', count: SLOTS })
  const resolved = timing && buffer(SLOTS * 8, U.QUERY_RESOLVE | U.COPY_SRC)
  const readback = timing && buffer(SLOTS * 8, U.MAP_READ | U.COPY_DST)
  let used = 0, reading = false
  const stamp = () => (timing && used + 2 <= SLOTS ? { querySet: qs, beginningOfPassWriteIndex: used++, endOfPassWriteIndex: used++ } : undefined)

  const api = {
    canvas,
    timing,
    info: adapter.info,
    onGpuTime: null, // called with milliseconds when a measurement arrives (a frame or two late)
    destroy() { ctx.unconfigure(); device.destroy() },
    // Upload the spectrum of forecast hour `p` ({hs, tp, dir}) into simulation slot 0 or 1.
    setSea(slot, p) {
      device.queue.writeBuffer(h0, slot * n * n * 16, initialSpectrum(n, size, p))
    },
    // Advance both simulations to time t (seconds).
    step(t) {
      device.queue.writeBuffer(simU, 0, new Float32Array([t, size, 0, 0]))
      const enc = device.createCommandEncoder()
      const pairs = used / 2
      if (timing && pairs && !reading) { // resolve the previous frame
        enc.resolveQuerySet(qs, 0, used, resolved, 0)
        enc.copyBufferToBuffer(resolved, 0, readback, 0, used * 8)
        reading = true
      }
      used = 0
      const pass = enc.beginComputePass({ timestampWrites: stamp() })
      pass.setPipeline(rowPipe); pass.setBindGroup(0, rowGroup); pass.dispatchWorkgroups(n, 2)
      pass.setPipeline(colPipe); pass.setBindGroup(0, colGroup); pass.dispatchWorkgroups(n, 2)
      pass.end()
      device.queue.submit([enc.finish()])
      if (reading === true) {
        reading = 'mapping'
        readback.mapAsync(GPUMapMode.READ).then(() => {
          const t = new BigInt64Array(readback.getMappedRange())
          let ns = 0n
          for (let i = 0; i < pairs; i++) ns += t[2 * i + 1] - t[2 * i]
          readback.unmap()
          reading = false
          if (ns > 0n) api.onGpuTime?.(Number(ns) / 1e6)
        }, () => {})
      }
    },
    // Draw into the canvas. Matrices are column major, GL style (as WebXR gives them).
    render({ proj, view, model, eye, scale, exag, choppy, count, clear }) {
      if (!depth || depth.width !== canvas.width || depth.height !== canvas.height) {
        depth?.destroy()
        depth = device.createTexture({ size: [canvas.width, canvas.height], format: 'depth24plus', usage: GPUTextureUsage.RENDER_ATTACHMENT })
      }
      viewData.set(proj, 0); viewData.set(view, 16); viewData.set(model, 32)
      viewData.set([eye[0], eye[1], eye[2], 1, scale, exag, choppy, count], 48)
      device.queue.writeBuffer(viewU, 0, viewData)
      const enc = device.createCommandEncoder()
      const pass = enc.beginRenderPass({
        colorAttachments: [{ view: ctx.getCurrentTexture().createView(), clearValue: clear, loadOp: 'clear', storeOp: 'store' }],
        depthStencilAttachment: { view: depth.createView(), depthClearValue: 1, depthLoadOp: 'clear', depthStoreOp: 'discard' },
        timestampWrites: stamp(),
      })
      pass.setPipeline(drawPipe); pass.setBindGroup(0, drawGroup)
      pass.draw(6 * (n - 1) * (n - 1), count)
      pass.end()
      device.queue.submit([enc.finish()])
    },
  }
  return api
}
