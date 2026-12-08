"""Cut an object out of a clear-sky photo (flood-fills sky-coloured pixels from the borders).
usage: python tools/cutout_sky.py in.jpg out.png [rotate_degrees]"""
import sys
import numpy as np
from PIL import Image, ImageFilter
from scipy import ndimage

im = Image.open(sys.argv[1]).convert("RGB")
a = np.asarray(im).astype(int)
r, g, b = a[..., 0], a[..., 1], a[..., 2]
sky = (b - r > 28) & (b > 95) & (b >= g)
lab, n = ndimage.label(sky)
edge = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
bg = np.isin(lab, edge[edge > 0])
fg = ndimage.binary_opening(~bg, iterations=2)
lab2, n2 = ndimage.label(fg)
if n2 > 1:  # keep the biggest object only
    sizes = ndimage.sum(fg, lab2, range(1, n2 + 1))
    fg = lab2 == (1 + int(np.argmax(sizes)))
fg = ndimage.binary_fill_holes(fg)
fg = ndimage.binary_erosion(fg, iterations=1)
alpha = Image.fromarray((fg * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.2))
out = im.convert("RGBA"); out.putalpha(alpha)
out = out.crop(out.getbbox())
if len(sys.argv) > 3:
    out = out.rotate(float(sys.argv[3]), resample=Image.BICUBIC, expand=True)
    out = out.crop(out.getbbox())
out.save(sys.argv[2]); print("wrote", sys.argv[2], out.size)
