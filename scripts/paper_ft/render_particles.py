"""fig_particles (replot round 2): off-screen PyVista renders of the particles of one rollout, one PNG strip per row.

    python render_particles.py <input.npz> <out_dir>

input.npz (written by figures_v2.py): x_ref [K, N, 3], x_model [K, N, 3], labels [N], centroid [K, 3] (true pair
centroid per step), sigma (core size), width_in, dpi.  Each strip is one row of K renders side by side with small
white gaps and no text: <out_dir>/fig_particles_reference.png and fig_particles_model.png.

Rendering: every particle a sphere of radius 0.3 sigma coloured by ring (ring 1 #0072B2, ring 2 #D55E00), white
background, soft three-light lighting, parallel projection, camera 30 degrees above the plane of the rings (ring
axis z on screen vertical), focal point on the true pair centroid, the same zoom in all images.

Needs pyvista (and vtk) on sys.path; run in its own process (PYVISTA_PATH = a pip --target directory).
"""
from __future__ import annotations

import os
import sys

if os.environ.get("PYVISTA_PATH"):
    sys.path.insert(0, os.environ["PYVISTA_PATH"])

import numpy as np  # noqa: E402
import pyvista as pv  # noqa: E402

RING_COLORS = ("#0072B2", "#D55E00")
ELEVATION_DEG = 30.0
GAP_PX = 24


def render(x, labels, centre, sigma, scale, size, view_dir):
    p = pv.Plotter(off_screen=True, window_size=size, lighting="three lights")
    p.set_background("white")
    sph = pv.Sphere(radius=0.3 * sigma, theta_resolution=14, phi_resolution=14)
    for r in range(int(labels.max()) + 1):
        pts = pv.PolyData(np.ascontiguousarray(x[labels == r], dtype=np.float64))
        glyphs = pts.glyph(geom=sph, scale=False, orient=False)
        p.add_mesh(glyphs, color=RING_COLORS[r % 2], smooth_shading=True, ambient=0.25, diffuse=0.75,
                   specular=0.15, specular_power=20)
    p.enable_parallel_projection()
    p.camera.focal_point = tuple(centre)
    p.camera.position = tuple(centre + 20.0 * view_dir)
    p.camera.up = (0.0, 0.0, 1.0)
    p.camera.parallel_scale = scale
    p.enable_anti_aliasing("ssaa")
    img = p.screenshot(return_img=True, transparent_background=False)
    p.close()
    return img[..., :3]


def main():
    src, out = sys.argv[1], sys.argv[2]
    d = np.load(src)
    labels = d["labels"].astype(int)
    cen = d["centroid"]
    sigma = float(d["sigma"])
    K = len(cen)
    width_px = int(round(float(d["width_in"]) * int(d["dpi"])))
    w = (width_px - (K - 1) * GAP_PX) // K
    # elevation above the plane of the rings (x-y plane; ring axis z)
    el = np.radians(ELEVATION_DEG)
    view = np.array([np.cos(el), 0.0, np.sin(el)])
    # screen axes: horizontal = y (perpendicular to the view and to z), vertical = projection of z
    hvec = np.cross([0.0, 0.0, 1.0], view); hvec /= np.linalg.norm(hvec)
    vvec = np.cross(view, hvec)
    ext_h = ext_v = 0.0
    # camera extent: from the frames given for framing (frame_*; round 3 keeps the round-2 zoom), else the shown ones
    fkeys = ("frame_x_ref", "frame_x_model") if "frame_x_ref" in d.files else ("x_ref", "x_model")
    fcen = d["frame_centroid"] if "frame_centroid" in d.files else cen
    for key in fkeys:
        for k in range(len(fcen)):
            r = d[key][k] - fcen[k]
            r = r[np.isfinite(r).all(1)]
            ext_h = max(ext_h, np.abs(r @ hvec).max()); ext_v = max(ext_v, np.abs(r @ vvec).max())
    pad = 0.3 * sigma + 0.06
    ext_h += pad; ext_v += pad
    h = int(round(w * ext_v / ext_h))
    scale = ext_v                                   # parallel scale = half the view height (world units)
    for key, name in (("x_ref", "reference"), ("x_model", "model")):
        tiles = [render(d[key][k], labels, cen[k], sigma, scale, (w, h), view) for k in range(K)]
        strip = np.full((h, width_px, 3), 255, np.uint8)
        for k, t in enumerate(tiles):
            x0 = k * (w + GAP_PX)
            strip[:, x0:x0 + w] = t[:h, :w]
        path = os.path.join(out, f"fig_particles_{name}.png")
        _write_png(path, strip, int(d["dpi"]))
        print(f"[fig] {path}  ({width_px} x {h} px, {width_px / int(d['dpi']):.2f} in at {int(d['dpi'])} dpi)")


def _write_png(path, rgb, dpi):
    """PNG with the dpi recorded (pHYs), so that LaTeX places it at width_in without scaling."""
    import struct
    import zlib
    hgt, wid, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[i].tobytes() for i in range(hgt))

    def chunk(tag, data):
        c = struct.pack(">I", len(data)) + tag + data
        return c + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    ppm = int(round(dpi / 0.0254))
    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", wid, hgt, 8, 2, 0, 0, 0))
           + chunk(b"pHYs", struct.pack(">IIB", ppm, ppm, 1)) + chunk(b"IDAT", zlib.compress(raw, 6))
           + chunk(b"IEND", b""))
    with open(path, "wb") as f:
        f.write(png)


if __name__ == "__main__":
    main()
