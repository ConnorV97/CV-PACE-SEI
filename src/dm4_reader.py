"""Minimal Gatan DM3/DM4 reader for spectrum images (NumPy only), so cubes open inside the twins' Python.

Returns the 3-D signal as (ny, nx, n_energy) with the energy axis in eV and the pixel size in nm. rosettasciio
(requirements.txt) reads far more of the format; this covers the STEM-Bank-26 EELS spectrum images.
"""
from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

# DM encoded type -> (numpy/struct code, bytes)
_SIMPLE = {2: ("i2", 2), 3: ("i4", 4), 4: ("u2", 2), 5: ("u4", 4), 6: ("f4", 4), 7: ("f8", 8), 8: ("u1", 1),
           9: ("i1", 1), 10: ("u1", 1), 11: ("i8", 8), 12: ("u8", 8)}
_STRUCT_CODE = {"i2": "h", "i4": "i", "u2": "H", "u4": "I", "f4": "f", "f8": "d", "u1": "B", "i1": "b",
                "i8": "q", "u8": "Q"}


class _Reader:
    def __init__(self, path):
        self.path = Path(path)
        self.f = open(path, "rb")
        self.version = struct.unpack(">I", self.f.read(4))[0]
        if self.version not in (3, 4):
            raise ValueError("%s is not a DM3/DM4 file" % path)
        self._size(); self.little = struct.unpack(">I", self.f.read(4))[0] == 1

    def _size(self):
        n = 8 if self.version == 4 else 4
        return struct.unpack(">Q" if n == 8 else ">I", self.f.read(n))[0]

    def group(self):
        self.f.read(2)                                                   # sorted, open
        out, unnamed = {}, 0
        for _ in range(self._size()):
            kind = self.f.read(1)[0]
            name = self.f.read(struct.unpack(">H", self.f.read(2))[0]).decode("latin-1")
            if not name:
                name, unnamed = str(unnamed), unnamed + 1
            if self.version == 4:
                self._size()                                             # byte length of the tag
            out[name] = self.group() if kind == 20 else self.data()
        return out

    def data(self):
        if self.f.read(4) != b"%%%%":
            raise ValueError("corrupt tag in %s" % self.path)
        info = [self._size() for _ in range(self._size())]
        end = "<" if self.little else ">"
        t = info[0]
        if t in _SIMPLE:
            code, n = _SIMPLE[t]
            return struct.unpack(end + _STRUCT_CODE[code], self.f.read(n))[0]
        if t == 15:                                                      # struct
            return tuple(self._scalar(info[4 + 2 * i], end) for i in range(info[2]))
        if t == 18:                                                      # string
            return self.f.read(info[1]).decode("utf-16-le" if self.little else "utf-16-be", "replace")
        if t == 20:                                                      # array
            elem, length = info[1], info[-1]
            if elem == 15:
                size = sum(_SIMPLE[info[5 + 2 * i]][1] for i in range(info[3]))
                self.f.seek(size * length, 1)
                return None
            code, n = _SIMPLE[elem]
            offset = self.f.tell()
            self.f.seek(n * length, 1)
            return ("array", offset, end + code, length)                 # read lazily
        raise ValueError("unsupported DM tag type %d" % t)

    def _scalar(self, t, end):
        code, n = _SIMPLE[t]
        return struct.unpack(end + _STRUCT_CODE[code], self.f.read(n))[0]

    def array(self, ref):
        _, offset, dtype, length = ref
        self.f.seek(offset)
        return np.frombuffer(self.f.read(length * np.dtype(dtype).itemsize), dtype=dtype, count=length)

    def text(self, value):
        if isinstance(value, tuple) and value and value[0] == "array":
            return "".join(chr(int(c)) for c in self.array(value))
        return value if isinstance(value, str) else ""


def _find(tags, name):
    """First value stored under `name` anywhere in the tag tree."""
    if isinstance(tags, dict):
        if name in tags:
            return tags[name]
        for v in tags.values():
            hit = _find(v, name)
            if hit is not None:
                return hit
    return None


def load_spectrum_image(path):
    """-> dict(cube=(ny, nx, ne) float32, energy=(ne,) eV, pixel_nm=float|None, dwell_s=float|None, tags=...)."""
    r = _Reader(path)
    try:
        root = r.group()
        for image in root.get("ImageList", {}).values():
            d = image.get("ImageData", {})
            dims = [int(v) for v in d.get("Dimensions", {}).values()]
            if len(dims) != 3:
                continue
            raw = r.array(d["Data"])
            cube = raw.reshape(dims[::-1])                               # file order: x fastest, then y, then energy
            cal = list(d.get("Calibrations", {}).get("Dimension", {}).values())
            units = [r.text(c.get("Units")).strip() for c in cal]
            e_dim = next((i for i, u in enumerate(units) if u.lower() in ("ev", "kev")), 2)
            cube = np.moveaxis(cube, 2 - e_dim, -1).astype(np.float32)
            c = cal[e_dim]
            scale = float(c.get("Scale", 1.0)) * (1000.0 if units[e_dim].lower() == "kev" else 1.0)
            energy = (np.arange(cube.shape[-1]) - float(c.get("Origin", 0.0))) * scale
            spatial = [i for i in range(3) if i != e_dim]
            to_nm = {"nm": 1.0, "µm": 1e3, "um": 1e3, "Å": 0.1, "a": 0.1}
            px = None
            if units[spatial[0]].lower() in to_nm:
                px = float(cal[spatial[0]].get("Scale", 0.0)) * to_nm[units[spatial[0]].lower()] or None
            tags = image.get("ImageTags", {})
            dwell = _find(tags, "Exposure (s)")
            return {"cube": cube, "energy": energy.astype(np.float64), "pixel_nm": px,
                    "dwell_s": float(dwell) if isinstance(dwell, float) else None, "units": units}
        raise ValueError("%s holds no 3-D spectrum image" % path)
    finally:
        r.f.close()


def plot(path):
    """Total-intensity image and summed spectrum of a spectrum image, saved under results/module_plots/."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from pathlib import Path
    d = load_spectrum_image(path)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    fig.colorbar(ax[0].imshow(d["cube"].sum(-1)), ax=ax[0])
    ax[0].set_title("total intensity")
    ax[1].plot(d["energy"], d["cube"].mean((0, 1)))
    ax[1].set_title("mean spectrum")
    ax[1].set_xlabel("energy loss (eV)")
    out = Path(__file__).resolve().parents[1] / "results" / "module_plots"
    out.mkdir(parents=True, exist_ok=True)
    out = out / ("dm4_%s.png" % Path(path).stem)
    fig.savefig(out, dpi=110)
    print(out)


if __name__ == "__main__":
    import glob
    import sys
    data = str(__import__("pathlib").Path(__file__).resolve().parents[1] / "data" / "*" / "id945_*.dm4")
    plot(sys.argv[1] if len(sys.argv) > 1 else sorted(glob.glob(data))[0])
