import code from './ocean.wgsl?raw'
import { initialSpectrum } from './spectrum.js'

// WebGPU FFT ocean with two simulations (A, B) drawn side by side.
export async function createOcean(canvas, n, size) {
  const adapter = await navigator.gpu?.requestAdapter()
  if (!adapter) throw new Error('This browser has no WebGPU. Try Chrome 121 or newer.')
  const device = await adapter.requestDevice()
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
  const constants = { N: n, LOGN: Math.log2(n) }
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

  return {
    canvas,
    // Upload the spectrum of forecast hour `p` ({hs, tp, dir}) into simulation slot 0 or 1.
    setSea(slot, p) {
      device.queue.writeBuffer(h0, slot * n * n * 16, initialSpectrum(n, size, p))
    },
    // Advance both simulations to time t (seconds).
    step(t) {
      device.queue.writeBuffer(simU, 0, new Float32Array([t, size, 0, 0]))
      const enc = device.createCommandEncoder()
      const pass = enc.beginComputePass()
      pass.setPipeline(rowPipe); pass.setBindGroup(0, rowGroup); pass.dispatchWorkgroups(n, 2)
      pass.setPipeline(colPipe); pass.setBindGroup(0, colGroup); pass.dispatchWorkgroups(n, 2)
      pass.end()
      device.queue.submit([enc.finish()])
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
      })
      pass.setPipeline(drawPipe); pass.setBindGroup(0, drawGroup)
      pass.draw(6 * (n - 1) * (n - 1), count)
      pass.end()
      device.queue.submit([enc.finish()])
    },
  }
}
