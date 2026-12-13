#!/usr/bin/env python3
"""Regenerates the block-compressed fixtures used by `tests/ktx2.rs` and the WebP fixtures used by
`tests/webp.rs`.

Requires Pillow (>= 11.2, for DDS BC writing and BC7 reading) and the `zstd` CLI. Run from this
directory: `python3 generate.py`.

Each `<name>.blocks` file holds raw compressed blocks (mip levels concatenated, largest first) and
`<name>.rgba` holds the RGBA8 pixels an independent decoder produced for them:

* BC1 / BC3 / BC5 blocks are encoded *and* decoded by Pillow.
* BC7 blocks come from the small mode-6 encoder below and are decoded by Pillow.
* ASTC blocks come from the single-mode encoder below; no independent ASTC decoder is available
  here, so the expected pixels are computed from the specification's interpolation formula.

`poster-bc3-mips-zstd.ktx2` is a complete KTX2 file written by this script.

The `gradient-*.webp` files are encoded by Pillow (libwebp), and each lossy one's `.rgba` holds the
RGBA8 pixels Pillow decodes it to.
"""

import io
import struct
import subprocess

from PIL import Image


def gradient(width, height, alpha=True):
    img = Image.new("RGBA", (width, height))
    px = img.load()
    for y in range(height):
        for x in range(width):
            a = 255 - (x * 200 // max(width - 1, 1)) if alpha else 255
            px[x, y] = (x * 255 // max(width - 1, 1), y * 255 // max(height - 1, 1), 96, a)
    return img


def mip_sizes(width, height):
    sizes = [(width, height)]
    while sizes[-1] != (1, 1):
        w, h = sizes[-1]
        sizes.append((max(w // 2, 1), max(h // 2, 1)))
    return sizes


def blocks_len(width, height, block_bytes):
    return ((width + 3) // 4) * ((height + 3) // 4) * block_bytes


def pillow_bc(img, pixel_format, block_bytes):
    """Encodes `img` with Pillow's DDS writer; returns (blocks, RGBA pixels Pillow decodes)."""
    buf = io.BytesIO()
    img.save(buf, "DDS", pixel_format=pixel_format)
    dds = buf.getvalue()
    blocks = dds[len(dds) - blocks_len(img.width, img.height, block_bytes):]
    decoded = Image.open(io.BytesIO(dds))
    decoded.load()
    return blocks, decoded


def dds_dx10(width, height, dxgi_format, payload):
    """Wraps raw blocks in a DDS file with a DX10 header so Pillow can decode them."""
    pixel_format = struct.pack("<II4sIIIII", 32, 0x4, b"DX10", 0, 0, 0, 0, 0)
    header = struct.pack("<IIIIIII44x", 124, 0x1 | 0x2 | 0x4 | 0x1000 | 0x80000, height, width,
                         len(payload), 0, 1)
    header += pixel_format + struct.pack("<IIIII", 0x1000, 0, 0, 0, 0)
    assert len(header) == 124
    dx10 = struct.pack("<IIIII", dxgi_format, 3, 0, 1, 0)
    return b"DDS " + header + dx10 + payload


BC7_WEIGHTS4 = [0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64]


def bc7_mode6_block(texels):
    """Encodes sixteen RGBA texels as a BC7 mode-6 block (one subset, 7.7.7.7 + p-bit, 4-bit
    indices)."""
    luma = [r + g + b + a for r, g, b, a in texels]
    lo, hi = texels[luma.index(min(luma))], texels[luma.index(max(luma))]

    def quantize(color, pbit):
        return [min(max((c - pbit + 1) >> 1, 0), 127) for c in color]

    def pick_pbit(color):
        return 1 if sum(c & 1 for c in color) >= 2 else 0

    p = [pick_pbit(lo), pick_pbit(hi)]
    q = [quantize(lo, p[0]), quantize(hi, p[1])]

    def endpoints():
        return [[(c << 1) | p[i] for c in q[i]] for i in range(2)]

    def best_indices(e):
        out = []
        for t in texels:
            errors = []
            for w in BC7_WEIGHTS4:
                c = [((64 - w) * e[0][k] + w * e[1][k] + 32) >> 6 for k in range(4)]
                errors.append(sum((c[k] - t[k]) ** 2 for k in range(4)))
            out.append(errors.index(min(errors)))
        return out

    indices = best_indices(endpoints())
    if indices[0] >= 8:  # The anchor index stores three bits: its top bit must be zero.
        p.reverse()
        q.reverse()
        indices = [15 - i for i in indices]

    bits, n = 1 << 6, 7
    for channel in range(4):
        for e in range(2):
            bits |= q[e][channel] << n
            n += 7
    for e in range(2):
        bits |= p[e] << n
        n += 1
    for i, index in enumerate(indices):
        width = 3 if i == 0 else 4
        bits |= index << n
        n += width
    assert n == 128
    return bits.to_bytes(16, "little")


def block_texels(img, bx, by):
    px = img.load()
    return [px[min(bx * 4 + x, img.width - 1), min(by * 4 + y, img.height - 1)]
            for y in range(4) for x in range(4)]


ASTC_WEIGHTS2 = [0, 21, 43, 64]


def astc_4x4_block(e0, e1, weights):
    """Encodes a 4x4 ASTC LDR block: one partition, endpoint mode 8 (RGB direct, 8-bit endpoints),
    a 4x4 grid of 2-bit weights. Requires sum(e1) >= sum(e0) (no blue contraction)."""
    assert sum(e1) >= sum(e0) and len(weights) == 16
    bits = 0x42            # block mode: 4x4 weight grid, weight range 0..3, single plane
    bits |= 0 << 11        # one partition
    bits |= 8 << 13        # color endpoint mode 8
    n = 17
    for value in (e0[0], e1[0], e0[1], e1[1], e0[2], e1[2]):
        bits |= value << n
        n += 8
    for i, w in enumerate(weights):  # weights are stored bit-reversed from the top of the block
        for b in range(2):
            bits |= ((w >> b) & 1) << (127 - (2 * i + b))
    return bits.to_bytes(16, "little")


def astc_4x4_expected(e0, e1, weights):
    out = bytearray()
    for w in weights:
        f = ASTC_WEIGHTS2[w]
        for k in range(3):
            c0, c1 = e0[k] * 257, e1[k] * 257
            c = (c0 * (64 - f) + c1 * f + 32) >> 6
            out.append((c * 255 + 32767) // 65535)
        out.append(255)
    return bytes(out)


def ktx2_bc3_srgb(width, height, levels):
    """Assembles a complete KTX2 file from zstd-compressed BC3 levels (largest first)."""
    sample = lambda offset, channel: struct.pack("<HBB4xII", offset, 63, channel, 0, 0xFFFFFFFF)
    block = struct.pack("<IHH4B4B8B", 0, 2, 24 + 32, 130, 1, 2, 0, 3, 3, 0, 0,
                        16, 0, 0, 0, 0, 0, 0, 0) + sample(0, 15) + sample(64, 0)
    dfd = struct.pack("<I", 4 + len(block)) + block
    dfd_offset = 80 + 24 * len(levels)
    offsets, cursor = [0] * len(levels), dfd_offset + len(dfd)
    for i in reversed(range(len(levels))):  # levels are stored smallest first
        offsets[i] = cursor
        cursor += len(levels[i][0])
    out = bytes([0xAB, 0x4B, 0x54, 0x58, 0x20, 0x32, 0x30, 0xBB, 0x0D, 0x0A, 0x1A, 0x0A])
    out += struct.pack("<9I", 138, 1, width, height, 0, 0, 1, len(levels), 2)
    out += struct.pack("<IIIIQQ", dfd_offset, len(dfd), 0, 0, 0, 0)
    for (stored, raw_len), offset in zip(levels, offsets):
        out += struct.pack("<QQQ", offset, len(stored), raw_len)
    out += dfd
    for stored, _ in reversed(levels):
        out += stored
    return out


def write(name, data):
    with open(name, "wb") as f:
        f.write(data)
    print(f"{name}: {len(data)} bytes")


def webp(img, **options):
    buf = io.BytesIO()
    img.save(buf, "WEBP", **options)
    return buf.getvalue()


def webp_fixtures():
    opaque = Image.new("RGB", (16, 16))
    px = opaque.load()
    for y in range(16):
        for x in range(16):
            px[x, y] = (x * 16 + 8, y * 16 + 8, 128)
    alpha = gradient(22, 14)
    lossy = {"quality": 95, "method": 6}
    files = {
        "gradient-lossy": webp(opaque, **lossy),
        "gradient-lossless": webp(opaque, lossless=True),
        "gradient-alpha-lossy": webp(alpha, **lossy),
        "gradient-alpha-lossless": webp(alpha, lossless=True, exact=True),
        "gradient-animated": webp(opaque, save_all=True, duration=100, lossless=True,
                                  append_images=[Image.new("RGB", (16, 16), (200, 30, 30))]),
    }
    for name, data in files.items():
        write(f"{name}.webp", data)
    for name in ("gradient-lossy", "gradient-alpha-lossy"):
        decoded = Image.open(io.BytesIO(files[name]))
        decoded.load()
        write(f"{name}.rgba", decoded.convert("RGBA").tobytes())


def main():
    webp_fixtures()

    # BC1 (opaque) and BC5 (two channels), one level each.
    blocks, decoded = pillow_bc(gradient(22, 14, alpha=False).convert("RGB"), "DXT1", 8)
    write("bc1-22x14.blocks", blocks)
    write("bc1-22x14.rgba", decoded.convert("RGB").convert("RGBA").tobytes())

    blocks, decoded = pillow_bc(gradient(16, 8, alpha=False).convert("RGB"), "BC5", 16)
    r, g = decoded.convert("RGB").split()[:2]
    zero, full = Image.new("L", decoded.size, 0), Image.new("L", decoded.size, 255)
    write("bc5-16x8.blocks", blocks)
    write("bc5-16x8.rgba", Image.merge("RGBA", (r, g, zero, full)).tobytes())

    # BC3 with a full mip chain, plus level 0 compressed by the reference zstd implementation.
    source = gradient(22, 14)
    all_blocks, all_rgba = b"", b""
    for i, size in enumerate(mip_sizes(22, 14)):
        level = source if i == 0 else source.resize(size, Image.Resampling.BOX)
        blocks, decoded = pillow_bc(level, "DXT5", 16)
        all_blocks += blocks
        all_rgba += decoded.convert("RGBA").tobytes()
        if i == 0:
            zst = subprocess.run(["zstd", "-19", "--check", "-c"], input=blocks,
                                 capture_output=True, check=True).stdout
            write("bc3-22x14-level0.zst", zst)
    write("bc3-22x14-mips.blocks", all_blocks)
    write("bc3-22x14-mips.rgba", all_rgba)

    # A complete KTX2 file: the repository poster as BC3 with a full mip chain, every level
    # compressed by the reference zstd implementation.
    poster = Image.open("../../../../demo/relic-poster.png").convert("RGBA")
    poster = poster.resize((320, 180), Image.Resampling.LANCZOS)
    levels = []
    for i, size in enumerate(mip_sizes(320, 180)):
        level = poster if i == 0 else poster.resize(size, Image.Resampling.BOX)
        blocks, _ = pillow_bc(level, "DXT5", 16)
        zst = subprocess.run(["zstd", "-19", "--no-check", "-c"], input=blocks,
                             capture_output=True, check=True).stdout
        levels.append((zst, len(blocks)))
    write("poster-bc3-mips-zstd.ktx2", ktx2_bc3_srgb(320, 180, levels))

    # BC7 mode 6, decoded by Pillow. Mode 6 interpolates all four channels along one line, so the
    # source is a diagonal ramp the encoder can follow closely.
    source = Image.new("RGBA", (16, 16))
    px = source.load()
    for y in range(16):
        for x in range(16):
            t = (x + y) * 255 // 30
            px[x, y] = (t, 255 - t, 96, 255 - t // 2)
    blocks = b"".join(bc7_mode6_block(block_texels(source, bx, by))
                      for by in range(4) for bx in range(4))
    decoded = Image.open(io.BytesIO(dds_dx10(16, 16, 98, blocks)))
    decoded.load()
    worst = max(abs(a - b) for a, b in zip(decoded.convert("RGBA").tobytes(), source.tobytes()))
    assert worst <= 4, f"BC7 encoder drifted {worst} from its source"
    write("bc7-16x16.blocks", blocks)
    write("bc7-16x16.rgba", decoded.convert("RGBA").tobytes())

    # ASTC 4x4: four gradient blocks forming an 8x8 image.
    endpoints = [((10, 20, 30), (250, 200, 150)), ((0, 0, 0), (255, 255, 255)),
                 ((200, 16, 16), (210, 240, 32)), ((7, 99, 180), (64, 128, 255))]
    weight_sets = [[(x + y) % 4 for y in range(4) for x in range(4)],
                   [x for y in range(4) for x in range(4)],
                   [y for y in range(4) for x in range(4)],
                   [(x * y) % 4 for y in range(4) for x in range(4)]]
    blocks = b"".join(astc_4x4_block(e0, e1, w) for (e0, e1), w in zip(endpoints, weight_sets))
    image = bytearray(8 * 8 * 4)
    for i, ((e0, e1), w) in enumerate(zip(endpoints, weight_sets)):
        texels = astc_4x4_expected(e0, e1, w)
        bx, by = (i % 2) * 4, (i // 2) * 4
        for y in range(4):
            row = ((by + y) * 8 + bx) * 4
            image[row:row + 16] = texels[y * 16:y * 16 + 16]
    write("astc4x4-8x8.blocks", blocks)
    write("astc4x4-8x8.rgba", bytes(image))


if __name__ == "__main__":
    main()
