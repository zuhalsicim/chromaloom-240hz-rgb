# ChromaLoom 240Hz — OpenCL 64-Zone Perceptual RGB Bias-Light, Adalight WS2812B & Spare-Tablet Holiday Halo

Built in December 2026 for the **Hackster.io Junk Drawer Competition** (**Light It Up** category).

- **45s Spoken & Hardware Demo Video (YouTube):** https://youtu.be/X9mhc2eWQAw
- **GitHub Repository (MIT):** https://github.com/zuhalsicim/chromaloom-240hz-rgb

Commercial 4K 240Hz HDMI Ambilight sync boxes cost `$250+`, while most makers already have leftover **WS2812B NeoPixel strips + a dusty Arduino/ESP8266**, an **old spare tablet/second monitor**, and **RGB mechanical keyboards (`Logitech G815` / `Razer`)** sitting on or inside their desk drawer.

**ChromaLoom 240Hz** runs a **64-zone perceptual sRGB-to-linear photon perimeter integrator in OpenCL** on an **AMD Radeon RX 6950 XT (`gfx1030`)** (with automatic vectorized NumPy fallback for any laptop/Raspberry Pi), outputting:
1. **Industry-standard 198-byte Adalight UART frames (`'A','d','a', 0x00, 0x3F, 0x6A` + 192 RGB bytes @ 115,200 baud)** for any junk-drawer Arduino/ESP8266 + WS2812B strip.
2. **64-byte USB HID Feature Reports** (`Report 0x07`) summarizing 16 macro desk-underglow zones.
3. **Zero-Strip Fullscreen Canvas/WebGL Second-Screen & Spare-Tablet Wall-Wash Halo (`web/index.html`)** with Cyber Holiday Aurora, Fireplace Ember, and Synthwave presets!

![ChromaLoom 240Hz Cover](./assets/chromaloom_cover_4x3.png)

![ChromaLoom 240Hz Hardware & Protocol Schematic](./assets/chromaloom_schematic.png)

## Quick Start

```bash
pip install numpy pillow pyopencl
python test_chromaloom.py -v
python chromaloom_opencl.py
start web/index.html
```

## License

MIT — see [`LICENSE`](./LICENSE).
