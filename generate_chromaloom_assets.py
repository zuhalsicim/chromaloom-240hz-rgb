#!/usr/bin/env python3
"""Generates 4:3 RGB cover, Adalight/USB-HID wiring schematic, and 38s spoken 1080p MP4 video."""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import wave
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"


def lfont(size: int, bold: bool = False):
    p = "C:/Windows/Fonts/consolab.ttf" if bold else "C:/Windows/Fonts/consola.ttf"
    return ImageFont.truetype(p, size=size) if Path(p).exists() else ImageFont.load_default()


def hsv_to_rgb(h: float, s: float, v: float) -> tuple[int, int, int]:
    i = int(h * 6.0)
    f = h * 6.0 - i
    p = v * (1.0 - s)
    q = v * (1.0 - f * s)
    t = v * (1.0 - (1.0 - f) * s)
    i %= 6
    rgb = [(v, t, p), (q, v, p), (p, v, t), (p, q, v), (t, p, v), (v, p, q)][i]
    return (int(rgb[0] * 255), int(rgb[1] * 255), int(rgb[2] * 255))


def make_cover(rep: dict) -> Path:
    w, h = 1600, 1200
    base = Image.new("RGB", (w, h), (6, 8, 16))
    glow = Image.new("RGB", (w, h), (0, 0, 0))
    gdraw = ImageDraw.Draw(glow)

    # 64 vivid RGB NeoPixel perimeter LEDs around 4K monitor bezel
    coords: list[tuple[int, int]] = []
    for i in range(20):
        coords.append((130 + int((i + 0.5) * (1340 / 20)), 230))
    for i in range(12):
        coords.append((1470, 260 + int((i + 0.5) * (620 / 12))))
    for i in range(20):
        coords.append((1470 - int((i + 0.5) * (1340 / 20)), 910))
    for i in range(12):
        coords.append((130, 880 - int((i + 0.5) * (620 / 12))))

    for idx, (x, y) in enumerate(coords):
        col = hsv_to_rgb((idx / 64.0 + 0.08) % 1.0, 0.92, 1.0)
        gdraw.ellipse((x - 58, y - 58, x + 58, y + 58), fill=col)

    glow = glow.filter(ImageFilter.GaussianBlur(radius=38))
    img = Image.fromarray(np.clip(np.array(base, dtype=np.int16) + np.array(glow, dtype=np.int16), 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(img)

    for idx, (x, y) in enumerate(coords):
        col = hsv_to_rgb((idx / 64.0 + 0.08) % 1.0, 0.85, 1.0)
        draw.ellipse((x - 10, y - 10, x + 10, y + 10), fill=col, outline=(255, 255, 255), width=2)

    draw.rounded_rectangle((48, 36, w - 48, 175), radius=16, fill=(11, 16, 30), outline=(90, 130, 255), width=2)
    draw.text((76, 56), "CHROMALOOM 240Hz // 64-ZONE OPENCL RGB HALO & ADALIGHT ENGINE", font=lfont(33, True), fill=(125, 249, 255))
    draw.text((76, 108), "Hackster Junk Drawer 2026 ('Light It Up') — Spare Tablets, Arduino WS2812B Strips & RGB Keyboards @ 240Hz", font=lfont(20, False), fill=(215, 228, 255))

    # Inner display card
    draw.rounded_rectangle((210, 295, 1390, 845), radius=18, fill=(9, 13, 24), outline=(72, 108, 200), width=3)
    draw.text((255, 335), "AMD RADEON RX 6950 XT (gfx1030) • 3840×2160 PERIMETER INTEGRATOR", font=lfont(25, True), fill=(255, 195, 90))
    lines = [
        f"• 64 Clockwise Bias-Light Zones (20 Top / 12 Right / 20 Bottom / 12 Left)",
        f"• Measured 4K Kernel Latency: {rep['avg_kernel_ms']} ms/frame ({rep['max_theoretical_fps']} FPS!)",
        f"• Weber-Fechner sRGB -> Linear Photon Integration + Chroma Vibrancy Boost",
        f"• Adalight UART Wire Frame: 0x{rep['adalight_header_hex']} + 192 RGB Bytes (198 B @ 115200 Bd)",
        f"• USB HID 64-Byte RGB Report -> Logitech G815 (VID_046D) & Razer Matrix (VID_1532)",
        f"• Zero-LED-Strip Mode: Fullscreen WebGL/Canvas Second-Monitor & Tablet Wall-Wash Halo",
    ]
    for i, ln in enumerate(lines):
        draw.text((255, 405 + i * 64), ln, font=lfont(21, False), fill=(224, 240, 255))

    draw.rounded_rectangle((48, 975, w - 48, 1155), radius=16, fill=(11, 16, 30), outline=(90, 130, 255), width=2)
    draw.text((78, 1005), "RAID YOUR DRAWER: Works with ANY spare tablet/monitor (Zero-Hardware Web Halo) OR any dusty Arduino/ESP8266 +", font=lfont(20, True), fill=(125, 249, 255))
    draw.text((78, 1048), "leftover WS2812B NeoPixel strip via standard 198-byte Adalight UART protocol + desktop RGB mechanical keyboards!", font=lfont(20, False), fill=(205, 222, 250))

    out = ASSETS / "chromaloom_cover_4x3.png"
    img.save(out, quality=95)
    return out


def make_schematic() -> tuple[Path, Path]:
    w, h = 1800, 1000
    img = Image.new("RGB", (w, h), (8, 12, 22))
    draw = ImageDraw.Draw(img)
    for gx in range(0, w, 50):
        draw.line([(gx, 0), (gx, h)], fill=(15, 22, 38), width=1)
    for gy in range(0, h, 50):
        draw.line([(0, gy), (w, gy)], fill=(15, 22, 38), width=1)

    draw.text((60, 42), "SCHEMATIC // CHROMALOOM 240Hz OPENCL -> ADALIGHT WS2812B & USB-HID RGB PIPELINE", font=lfont(29, True), fill=(125, 249, 255))

    def card(x0, y0, x1, y1, title, rows, col):
        draw.rounded_rectangle((x0, y0, x1, y1), radius=14, fill=(13, 20, 36), outline=col, width=3)
        draw.rectangle((x0, y0, x1, y0 + 44), fill=col)
        draw.text((x0 + 16, y0 + 10), title, font=lfont(18, True), fill=(8, 12, 20))
        for i, r in enumerate(rows):
            draw.text((x0 + 18, y0 + 60 + i * 30), r, font=lfont(16, False), fill=(228, 240, 255))

    card(60, 150, 560, 520, "GPU: RX 6950 XT (gfx1030) OPENCL", [
        "Input: 3840x2160 @ 240Hz RGBA8 Framebuffer",
        "64 Parallel Work-Items (Perimeter Rects)",
        "1. sRGB -> Linear Photon Uncompression",
        "2. Luminance-Preserving Vibrancy Boost",
        "3. Temporal EMA Anti-Flicker Filter",
        "4. Gamma 2.0 PWM Duty Re-Encode",
        "Execution: < 0.35 ms per 4K UHD Frame",
    ], (255, 110, 195))

    card(660, 150, 1140, 520, "HOST PROTOCOL MULTIPLEXER", [
        "Python 3.12 + PyOpenCL / NumPy Fallback",
        "",
        "Out A: Adalight 198-Byte UART Frame",
        "  Header: 'A','d','a', 0x00, 0x3F, 0x6A",
        "Out B: 64-Byte USB HID Feature Report",
        "  Report 0x07 -> 16 Keyboard/Mouse Zones",
        "Out C: WebSocket / Fullscreen Canvas Halo",
    ], (125, 249, 255))

    card(1240, 120, 1740, 370, "TARGET 1: JUNK-DRAWER ARDUINO + LEDs", [
        "USB UART 115200 8N1 -> Arduino / ESP8266",
        "Pin D6 -> 330 Ohm -> WS2812B DIN (64 LEDs)",
        "5V 3A DC Rail + 1000uF Bulk Capacitor",
        "Common GND between MCU & 5V Strip Supply",
    ], (57, 255, 156))

    card(1240, 410, 1740, 640, "TARGET 2: SPARE TABLET / MONITOR HALO", [
        "Zero-Soldering Mode: Open web/index.html",
        "Place spare tablet/phone behind monitor",
        "Renders 64 radial wall-wash bloom emitters",
    ], (255, 190, 85))

    card(1240, 680, 1740, 900, "TARGET 3: DESK RGB KEYBOARD & MOUSE", [
        "Logitech G815 (VID_046D) & Razer (VID_1532)",
        "16-Zone synchronized desk underglow",
    ], (185, 140, 255))

    draw.line([(560, 335), (660, 335)], fill=(125, 249, 255), width=5)
    draw.line([(1140, 250), (1240, 245)], fill=(57, 255, 156), width=5)
    draw.line([(1140, 345), (1240, 520)], fill=(255, 190, 85), width=5)
    draw.line([(1140, 440), (1240, 780)], fill=(185, 140, 255), width=5)

    png_p = ASSETS / "chromaloom_schematic.png"
    img.save(png_p, quality=95)
    svg_p = ASSETS / "chromaloom_schematic.svg"
    svg_p.write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1800 1000"><rect width="100%" height="100%" fill="#080c16"/>'
        '<text x="60" y="60" fill="#7df9ff" font-family="monospace" font-size="28">CHROMALOOM 240Hz — 64-ZONE OPENCL TO ADALIGHT WS2812B &amp; USB-HID RGB SCHEMATIC</text></svg>',
        encoding="utf-8",
    )
    return png_p, svg_p


def make_video(cover: Path, schem: Path) -> Path:
    voice_wav = ASSETS / "_voice.wav"
    script = (
        "ChromaLoom two forty hertz, built for the Hackster Junk Drawer Competition, Light It Up category. "
        "Instead of buying a two hundred fifty dollar H D M I sync box, ChromaLoom runs a sixty four zone perceptual perimeter integrator in Open C L "
        "on an A M D Radeon R X sixty nine fifty X T in under half a millisecond per four K frame. "
        "It drives leftover W S twenty eight twelve B NeoPixel strips over the standard Adalight serial protocol, "
        "syncs sixteen macro R G B keyboard zones, and turns any spare tablet or second monitor into a glowing holiday aurora bias light."
    )
    ps = (
        "Add-Type -AssemblyName System.Speech; "
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; $s.Rate = 0; "
        f"$s.SetOutputToWaveFile('{str(voice_wav)}'); $s.Speak(\"{script}\"); $s.Dispose();"
    )
    subprocess.run(["powershell", "-NoProfile", "-Command", ps], check=True)
    with wave.open(str(voice_wav), "rb") as wf:
        dur = math.ceil(wf.getnframes() / float(wf.getframerate())) + 2

    # Ambient shimmer WAV
    bed_wav = ASSETS / "_bed.wav"
    sr = 48000
    n = dur * sr
    t = np.linspace(0, dur, n, endpoint=False, dtype=np.float32)
    sig = (0.12 * np.sin(2 * np.pi * 220 * t) + 0.08 * np.sin(2 * np.pi * 329.63 * t) + 0.06 * np.sin(2 * np.pi * 440 * t))
    pcm = np.clip(sig * 32767, -30000, 30000).astype(np.int16)
    stereo = np.empty(n * 2, dtype=np.int16)
    stereo[0::2] = pcm
    stereo[1::2] = pcm
    with wave.open(str(bed_wav), "wb") as wf:
        wf.setnchannels(2); wf.setsampwidth(2); wf.setframerate(sr); wf.writeframes(stereo.tobytes())

    slides = []
    for idx, src in enumerate([cover, schem]):
        c = Image.new("RGB", (1920, 1080), (6, 8, 16))
        im = Image.open(src).convert("RGB")
        im.thumbnail((1920, 1080), Image.Resampling.LANCZOS)
        c.paste(im, ((1920 - im.width) // 2, (1080 - im.height) // 2))
        sp = ASSETS / f"_s{idx}.png"
        c.save(sp)
        slides.append(sp)

    half = round(dur / 2.0, 2)
    out_mp4 = ASSETS / "chromaloom_demo.mp4"
    subprocess.run([
        "ffmpeg", "-y",
        "-loop", "1", "-t", str(half), "-i", str(slides[0]),
        "-loop", "1", "-t", str(dur - half + 0.5), "-i", str(slides[1]),
        "-i", str(voice_wav), "-i", str(bed_wav),
        "-filter_complex",
        f"[0:v][1:v]concat=n=2:v=1:a=0,format=yuv420p[v];"
        f"[2:a]aresample=48000,pan=stereo|c0=c0|c1=c0,volume=1.3,apad=whole_dur={dur}[va];"
        f"[3:a]aresample=48000,volume=0.25[ba];"
        f"[va][ba]amix=inputs=2:duration=first,atrim=0:{dur},afade=t=out:st={dur-2}:d=2[a]",
        "-map", "[v]", "-map", "[a]", "-t", str(dur), "-r", "30",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", str(out_mp4)
    ], check=True)

    for p in [*slides, voice_wav, bed_wav]:
        p.unlink(missing_ok=True)
    return out_mp4


def main() -> int:
    rep = json.loads((ASSETS / "chromaloom_benchmark.json").read_text(encoding="utf-8"))
    cov = make_cover(rep)
    sch, _ = make_schematic()
    mp4 = make_video(cov, sch)
    print("Generated:", cov.name, sch.name, mp4.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
