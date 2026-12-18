# Showcase

Games, demos, and interactive apps built with [Relic](README.md).

## Slidepark

<p align="center">
  <a href="https://protocol-works.github.io/slidepark/">
    <img src="demo/showcase-slidepark-greenhouse.jpg" alt="Slidepark's flooded Victorian greenhouse, with a waterslide coiling through the palm house over reflective water at golden hour" width="100%">
  </a>
</p>

A first-person walkthrough of a defunct 1930s water park built through four abandoned hillside
buildings — an observatory, a flooded greenhouse, an Art Deco cinema, and a tram depot — joined by
three waterslides and a tram. Runs natively and in the browser on WebGPU with baked lightmaps, a
[Rune](https://github.com/anomalyco/rune) HUD, and generated textures and sound.

**[Play in the browser](https://protocol-works.github.io/slidepark/)** ·
**[Source on GitHub](https://github.com/protocol-works/slidepark)**

## Decadence

<p align="center">
  <a href="https://brxs.github.io/decadence-rune/">
    <img src="demo/showcase-decadence.jpg" alt="Decadence's cyber-occult 3D host console rendered in WebGPU with glowing wide-line Atlantean Cross geometry, CRT post-processing, and a Rune HUD" width="100%">
  </a>
</p>

A multiplayer cyber-occult card divination game written in pure Rust, pairing a Relic 3D host console (`wide-lines` glowing Atlantean Cross, double-sided hologram shaders, and cinematic CRT post-FX) with a [Rune](https://github.com/anomalyco/rune) HUD and Iroh 1.7 peer-to-peer phone controllers over WebGPU.

**[Play in the browser](https://brxs.github.io/decadence-rune/)** ·
**[Source on GitHub](https://github.com/brxs/decadence-rune)**

---

## Add your project

Built a game, visualization, tool, or demo with Relic? Open a pull request adding it to this page:

1. Add a 16:9 screenshot at `demo/showcase-<your-project>.jpg` (around 1280×720 JPEG, under ~300 KB).
2. Add a section above with your project's name, screenshot, a 1–2 sentence description, and links to
   the source repository and live demo (if any).
3. Run `./scripts/check-hygiene.sh` and open a PR against `main`.
