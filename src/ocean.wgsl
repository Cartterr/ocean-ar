// FFT ocean (Tessendorf). Two simulations (day A, day B) share every buffer, sim index = workgroup_id.y / instance_index.
override N: u32 = 256u;
override LOGN: u32 = 8u;
override WG: u32 = 256u; // threads per workgroup, min(N, 256); each thread handles N / WG elements

struct Sim { time: f32, size: f32, pad0: f32, pad1: f32 }
@group(0) @binding(0) var<uniform> sim: Sim;
@group(0) @binding(1) var<storage, read> h0: array<vec4f>;          // (h0(k), conj h0(-k)) per cell
@group(0) @binding(2) var<storage, read_write> rows: array<vec4f>;  // after row IFFT
@group(0) @binding(3) var<storage, read_write> disp: array<vec4f>;  // (height, dx, dz, 0)

var<workgroup> buf: array<vec4f, 1024>; // ping-pong 2 * N for N <= 512, exactly the 16 KiB default limit

const PI = 3.14159265;

fn cmul(a: vec2f, b: vec2f) -> vec2f { return vec2f(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x); }

// Radix 2 decimation in time inverse FFT of one line held in buf[0..N), loaded in bit reversed order.
// Returns the offset (0 or N) where the result lives. Each vec4 carries two complex signals.
fn ifft(t: u32) -> u32 {
  var src = 0u;
  for (var s = 0u; s < LOGN; s++) {
    workgroupBarrier();
    let half = 1u << s;
    for (var m = 0u; m < N / WG; m++) {
      let i = t + m * WG;
      let pos = i & (2u * half - 1u);
      let p = pos & (half - 1u);
      let e = buf[src + i - pos + p];
      let o = buf[src + i - pos + p + half];
      let a = PI * f32(p) / f32(half);
      let w = vec2f(cos(a), sin(a));
      let tw = vec4f(cmul(o.xy, w), cmul(o.zw, w));
      buf[N - src + i] = select(e + tw, e - tw, pos >= half);
    }
    src = N - src;
  }
  workgroupBarrier();
  return src;
}

fn kval(i: u32) -> f32 { return 2.0 * PI * (f32(i) - select(0.0, f32(N), i >= N / 2u)) / sim.size; }

fn bitrev(i: u32) -> u32 { return reverseBits(i) >> (32u - LOGN); }

// Pass 1: evolve the spectrum to time t, pack (h + i Dx, Dz) and IFFT along x.
@compute @workgroup_size(WG)
fn rowPass(@builtin(local_invocation_id) l: vec3u, @builtin(workgroup_id) g: vec3u) {
  let row = g.x;
  let base = g.y * N * N;
  let kz = kval(row);
  for (var m = 0u; m < N / WG; m++) {
    let i = l.x + m * WG;
    let col = bitrev(i);
    let kx = kval(col);
    let k = length(vec2f(kx, kz));
    var c = vec4f(0.0);
    if (k > 0.0) {
      let ph = sqrt(9.81 * k) * sim.time; // deep water dispersion
      let e = vec2f(cos(ph), -sin(ph));   // e^{-iωt}: energy travels along +k
      let v = h0[base + row * N + col];
      let h = cmul(v.xy, e) + cmul(v.zw, vec2f(e.x, -e.y));
      // Choppy displacement D = i k/|k| h. Real fields h and Dx share one complex FFT as h + i Dx.
      c = vec4f(h * (1.0 - kx / k), vec2f(-h.y, h.x) * (kz / k));
    }
    buf[i] = c;
  }
  let o = ifft(l.x);
  for (var m = 0u; m < N / WG; m++) {
    let i = l.x + m * WG;
    rows[base + row * N + i] = buf[o + i];
  }
}

// Pass 2: IFFT along z, write the real displacement field.
@compute @workgroup_size(WG)
fn colPass(@builtin(local_invocation_id) l: vec3u, @builtin(workgroup_id) g: vec3u) {
  let col = g.x;
  let base = g.y * N * N;
  for (var m = 0u; m < N / WG; m++) {
    let i = l.x + m * WG;
    buf[i] = rows[base + bitrev(i) * N + col];
  }
  let o = ifft(l.x);
  for (var m = 0u; m < N / WG; m++) {
    let i = l.x + m * WG;
    let c = buf[o + i];
    disp[base + i * N + col] = vec4f(c.x, c.y, c.z, 0.0);
  }
}

// Rendering
struct View { proj: mat4x4f, view: mat4x4f, model: mat4x4f, eye: vec4f, scale: f32, exag: f32, choppy: f32, count: f32 }
@group(0) @binding(4) var<storage, read> field: array<vec4f>;
@group(0) @binding(5) var<uniform> v: View;

struct VOut { @builtin(position) pos: vec4f, @location(0) world: vec3f, @location(1) normal: vec3f, @location(2) foam: f32, @location(3) height: f32 }

fn d(s: u32, i: u32, j: u32) -> vec3f {
  let f = field[s * N * N + (j % N) * N + (i % N)];
  return vec3f(f.y * v.choppy, f.x * v.exag, f.z * v.choppy);
}

@vertex
fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) s: u32) -> VOut {
  let corners = array(vec2u(0u, 0u), vec2u(0u, 1u), vec2u(1u, 0u), vec2u(1u, 0u), vec2u(0u, 1u), vec2u(1u, 1u));
  let q = vi / 6u;
  let c = corners[vi % 6u];
  let i = q % (N - 1u) + c.x;
  let j = q / (N - 1u) + c.y;
  let sp = sim.size / f32(N);
  let gap = select(0.0, (f32(s) - 0.5) * sim.size * 1.08, v.count > 1.5);
  let p = vec3f((f32(i) - f32(N - 1u) * 0.5) * sp + gap, 0.0, (f32(j) - f32(N - 1u) * 0.5) * sp) + d(s, i, j);
  // Tangents from the periodic displacement field (central differences, wrapped).
  let tx = vec3f(2.0 * sp, 0.0, 0.0) + d(s, i + 1u, j) - d(s, i + N - 1u, j);
  let tz = vec3f(0.0, 0.0, 2.0 * sp) + d(s, i, j + 1u) - d(s, i, j + N - 1u);
  let jac = (tx.x * tz.z - tx.z * tz.x) / (4.0 * sp * sp); // < 1 where crests fold
  let world = v.model * vec4f(p * v.scale, 1.0);
  var out: VOut;
  out.pos = v.proj * v.view * world;
  out.pos.z = (out.pos.z + out.pos.w) * 0.5; // GL style projection (WebXR) to WebGPU depth range
  out.world = world.xyz;
  out.normal = (v.model * vec4f(normalize(cross(tz, tx)), 0.0)).xyz;
  out.foam = clamp((0.75 - jac) * 2.0, 0.0, 1.0);
  out.height = field[s * N * N + j * N + i].x;
  return out;
}

@fragment
fn fs(in: VOut) -> @location(0) vec4f {
  let n = normalize(in.normal);
  let e = normalize(v.eye.xyz - in.world);
  let sun = normalize(vec3f(-0.3, 0.45, -0.85));
  let fres = 0.02 + 0.98 * pow(1.0 - max(dot(n, e), 0.0), 5.0);
  let r = reflect(-e, n);
  let sky = mix(vec3f(0.55, 0.66, 0.78), vec3f(0.16, 0.32, 0.55), clamp(r.y, 0.0, 1.0));
  let crest = smoothstep(-1.5, 2.0, in.height); // metres, lighter water on crests
  let deep = mix(vec3f(0.0, 0.06, 0.12), vec3f(0.03, 0.22, 0.28), crest) * (0.8 + 0.7 * max(dot(n, sun), 0.0));
  var col = mix(deep, sky, fres) + vec3f(1.0, 0.95, 0.85) * pow(max(dot(r, sun), 0.0), 400.0) * 0.6;
  col = mix(col, vec3f(0.92, 0.95, 0.97), in.foam);
  return vec4f(col, 1.0);
}
