# Ocean AR

An open source browser app that turns a real wave forecast into a live FFT ocean. It runs on WebGPU and can be placed on a table in augmented reality with WebXR.

Live demo https://cartterr.github.io/ocean-ar/

![Two forecast days side by side](media/compare.png)

Wave height, peak period and direction come from the free Open-Meteo Marine API (ECMWF WAM model) for a point off Valparaíso, Chile. Scrub through the next seven days hour by hour and put two forecast hours side by side to see how the sea changes.

## How it works

1. **Forecast.** The app asks Open-Meteo for hourly significant wave height Hs, peak period Tp and mean wave direction at the chosen point. No key is needed.
2. **Spectrum.** For each forecast hour it builds a directional JONSWAP spectrum (γ = 3.3) with cos²ˢ spreading (s = 10) around the direction the waves travel to. It samples that spectrum on an N × N wavenumber grid (N is 64, 128, 256 or 512) over a 1 km patch and draws Gaussian amplitudes with a fixed seed, so both days share the same random phases and only the sea state differs. The amplitudes are rescaled so 4√m₀ of the patch equals the forecast Hs exactly. Frequencies above 3 ωp are left out because they hold about 1% of the energy but turn into noise once heights are exaggerated for a tabletop view. This lives in [src/spectrum.js](src/spectrum.js).
3. **Simulation.** Every frame two WebGPU compute passes evolve the spectrum with deep water dispersion ω = √(gk) and run an inverse FFT, first along rows and then along columns. Each pass is a radix 2 Cooley Tukey transform with bit reversed loads, one workgroup per line, working in workgroup memory. Up to 256 threads per workgroup, so at 512 each thread handles two elements per stage. Height and the horizontal choppy displacement are packed into complex pairs so one FFT gives height, x and z displacement together. Both seas (A and B) run in the same dispatch. See [src/ocean.wgsl](src/ocean.wgsl).
4. **Rendering.** A grid mesh reads the displacement buffer in the vertex shader, gets normals from central differences of the periodic field and marks folding crests with the Jacobian for foam. Shading uses Fresnel sky reflection, a sun highlight and a lighter tint on crests.
5. **AR.** When the browser supports `immersive-ar`, an Enter AR button appears. Hit testing finds a surface and a tap fixes the ocean there. The page panel stays usable in AR through the DOM overlay. WebGPU draws each XR view into a canvas and a tiny WebGL pass copies it into the XR layer, which needs only WebGPU and WebXR, both shipping in Android Chrome today. The AR path has not yet been tried on a phone, so treat it as experimental. When Chrome ships the WebXR WebGPU binding by default the copy can go.

6. **Timing.** When the browser exposes `timestamp-query`, the app brackets the FFT compute pass and every render pass with GPU timestamps and shows the median GPU time per frame next to the frame interval. Otherwise it shows the frame interval only.

The 1 km patch is shown 50 cm wide, so real swell would look almost flat. The vertical exaggeration slider (default ×10) is always shown on screen so figures stay honest.

## Run it

```
npm install
npm run dev      # http://localhost:5173
npm test         # checks the spectrum energy and travel direction
npm run build    # static site in dist/
```

WebXR needs HTTPS, so for AR on a phone use the hosted demo or serve `dist/` over HTTPS. Desktop Chrome 121 or newer has WebGPU. On Android use Chrome with ARCore support.

URL options

* `?lat=-33.05&lon=-71.75` sets the forecast point (must be over the sea)
* `?n=128` sets the FFT size (64, 128 or 256). Phones default to 128, desktops to 256.

## Media for papers

* [media/compare.png](media/compare.png) two forecast days side by side
* [media/grid512.png](media/grid512.png) the 512 × 512 grid with the timing readout
* [media/closeup.png](media/closeup.png) a close view of one sea state
* [media/phone.png](media/phone.png) the same view in a phone sized window
* [media/demo.mp4](media/demo.mp4) short screen recording of scrubbing through the forecast

## Data and credits

Wave forecasts by Open-Meteo.com https://open-meteo.com/ under CC BY 4.0, from the ECMWF WAM model. The FFT ocean follows Tessendorf, Simulating Ocean Water (SIGGRAPH course notes, 2001). The JONSWAP form with Hs and Tp follows Goda, Random Seas and Design of Maritime Structures.

This is an independent personal project written from scratch by José Carter on his own time. It is not affiliated with any employer.

## License

MIT, see [LICENSE](LICENSE).
