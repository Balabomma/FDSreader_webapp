"""
Smokeview-style 3-D viewer: data service for templates/smokeview.html (three.js).

Every frame payload is (meta dict, bytes). Bytes are little-endian arrays the browser uploads straight to
WebGL textures / buffers:
  - volumes (Smoke3D) and 2-D fields (slices, boundary faces): float16 normalised to [0, 1] by the run-wide
    range in meta ("vmin", "vmax"), x (or the first in-plane axis) fastest; NaN marks no data (solid / masked)
  - isosurfaces: float32 xyz vertices then uint32 triangle indices
  - particles: float32 xyz then (optional) float16 normalised colour values
Sample positions are given as the first and last coordinate along each axis; a texel/voxel centre sits on
each sample, so the browser maps texture coordinates as (u (n - 1) + 0.5) / n.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

import fds_utils
import fds_extra
from fds_extra import _try, _qname, _ext6, _floats


# per-simulation caches (keyed by id(sim)); small, bounded
_cache: dict = {}


def _cached(key, build, limit: int = 12):
    if key not in _cache:
        while len(_cache) >= limit:
            _cache.pop(next(iter(_cache)))
        _cache[key] = build()
    return _cache[key]


def _nearest(times, t: float) -> int:
    times = np.asarray(times, dtype=float)
    return int(np.abs(times - float(t)).argmin()) if times.size else 0


def _unit(q) -> str:
    return str(_try(lambda: q.unit, "") or "")


def _smoke_kind(name: str, k_ext: float = 0.0) -> str:
    """fire: HRRPUV; soot: drawn as smoke (needs a mass extinction coefficient); temp / other: colour volume.
    Other species (e.g. CARBON DIOXIDE DENSITY) have no extinction coefficient and are colour volumes."""
    n = name.upper()
    if n == "HRRPUV":
        return "fire"
    if "SOOT" in n or k_ext > 0:
        return "soot"
    if "TEMPERATURE" in n:
        return "temp"
    return "other"


def _f16(a: np.ndarray) -> bytes:
    return np.ascontiguousarray(a, dtype="<f2").tobytes()


NO_VALUE = -1.0     # normalised fields are 0..1; the viewer discards anything below -0.5


def _f16_field(a: np.ndarray) -> bytes:
    """A normalised (0..1) slice or boundary field for a linearly filtered texture. NaN (solid cells, faces
    without data, fire not arrived) becomes NO_VALUE: WebGL on ANGLE/Direct3D 11 (Windows) filters a NaN
    texel to 0, which drew every no-data cell in the lowest colour instead of leaving it out."""
    a = np.asarray(a, np.float32)
    return _f16(np.where(np.isnan(a), NO_VALUE, a))


def _resample_uniform(field: np.ndarray, cs: list) -> tuple:
    """Linear resample of a 3-D field onto a uniform grid with the same node count per axis (stretched
    meshes); textures need uniform spacing."""
    out = field
    ucs = []
    for a, c in enumerate(cs):
        c = np.asarray(c, dtype=float)
        u = np.linspace(c[0], c[-1], len(c)) if len(c) > 1 else c
        if len(c) > 1 and not np.allclose(np.diff(c), np.diff(c).mean(), rtol=1e-3, atol=1e-6):
            out = np.apply_along_axis(lambda v: np.interp(u, c, v), a, out)
        ucs.append(u)
    return out, ucs


# ─────────────────────────────────────────────────────────────────────────────
#  manifest
# ─────────────────────────────────────────────────────────────────────────────

def manifest(sim) -> dict:
    """Geometry, devices and the outputs this case has, for building the viewer."""
    meshes = []
    for m in _try(lambda: list(sim.meshes), []) or []:
        e = _ext6(m.extent)
        if e:
            meshes.append({"id": str(m.id), "box": e, "ijk": [int(v) for v in _try(lambda m=m: m.dimension.as_list(), [])] or None})
    if not meshes:
        raise ValueError("This case has no meshes")
    b = np.array([m["box"] for m in meshes], dtype=float)
    bounds = [float(b[:, 0].min()), float(b[:, 1].max()), float(b[:, 2].min()), float(b[:, 3].max()),
              float(b[:, 4].min()), float(b[:, 5].max())]

    # master time axis: the longest output time list in the case
    cands = [np.asarray(_try(lambda: s.times, []), float) for s in (_try(lambda: list(sim.smoke_3d), []) or [])]
    cands += [np.asarray(_try(lambda: s.times, []), float) for s in (_try(lambda: list(sim.slices), []) or [])]
    cands += [np.asarray(_try(lambda: o.times, []), float) for o in (_try(lambda: list(sim.obstructions), []) or [])[:5]]
    cands += [np.asarray(_try(lambda: sim.particles.times, []), float)]
    cands += [np.asarray(_try(lambda: g.times, []), float) for g in (_try(lambda: list(sim.geom_data), []) or [])]
    times = max(cands, key=len) if cands else np.array([0.0])
    if not len(times):
        times = np.array([0.0])

    obsts = []
    for o in _try(lambda: list(sim.obstructions), []) or []:
        e = _ext6(_try(lambda o=o: o.bounding_box))
        if not e:
            continue
        # pieces in their FDS colours: per box the six face colours (0xRRGGBB) in the viewer's face order
        # -z, +z, -y, +y, +x, -x; COLOR_INDICATOR -2 and INVISIBLE obstructions have no boxes (not drawn)
        boxes, colors, alpha = [], [], 1.0
        for se, cols, a in fds_extra.obstruction_pieces(o):
            boxes.append([round(v, 5) for v in se])
            colors.append([int(round(cols[f][0] * 255)) << 16 | int(round(cols[f][1] * 255)) << 8 | int(round(cols[f][2] * 255))
                           for f in (-3, 3, -2, 2, 1, -1)])
            alpha = min(alpha, a)
        vis = fds_extra.obstruction_visible(o, times)
        obsts.append({"id": str(o.id), "box": e, "boxes": boxes, "colors": colors, "alpha": round(alpha, 3),
                      "quantities": [_qname(q) for q in _try(lambda o=o: o.quantities, []) or []],
                      "visible": None if vis.all() else "".join("1" if v else "0" for v in vis)})

    devices = []
    for k, d in fds_utils.device_index(sim).items():
        pos = getattr(d, "position", None)
        if k == "Time" or pos is None:
            continue
        devices.append({"id": str(k), "xyz": [float(v) for v in pos],
                        "quantity": _qname(_try(lambda d=d: d.quantity, ""))})

    smokes = []
    for i, s in enumerate(_try(lambda: list(sim.smoke_3d), []) or []):
        name = _qname(s.quantity)
        sc = _try(lambda s=s: s.subsmokes[0]._s3d_scale, None) or {}
        k = _smoke_k(sim, s)
        smokes.append({"index": i, "quantity": name, "unit": _unit(s.quantity), "kind": _smoke_kind(name, k),
                       "n_t": len(s.times), "k_ext": k, "decoded": bool(sc)})

    slices = []
    for i, s in enumerate(_try(lambda: list(sim.slices), []) or []):
        dirs = list(getattr(s, "extent_dirs", []) or [])
        if len(dirs) == 3:
            # 3-D slice (&SLCF XB= over a volume): drawn as a plane the viewer moves through it
            e = s.extent
            ext = {d: [float(getattr(e, f"{d}_start")), float(getattr(e, f"{d}_end"))] for d in "xyz"}
            slices.append({"index": i, "quantity": _qname(s.quantity), "unit": _unit(s.quantity), "dirs": dirs,
                           "volume": True, "extent": ext, "cell_centered": bool(getattr(s, "cell_centered", False)),
                           "label": f"#{i} {_qname(s.quantity)} 3-D (cut plane)"})
            continue
        if len(dirs) != 2:
            continue
        normal = ({"x", "y", "z"} - set(dirs)).pop()
        pos = _try(lambda s=s, n=normal: float(np.asarray(s.get_coordinates()[n]).ravel()[0]))
        if pos is None:
            pos = _try(lambda s=s, n=normal: float(getattr(s.extent, f"{n}_start")))
        agl = fds_utils.slice_agl(sim, s)
        where = f"{agl:g} m above terrain" if agl is not None else (f"{normal}={pos:.3f}" if pos is not None else "")
        vec = _try(lambda s=s: fds_utils.slice_vector_info(s) is not None, False)
        slices.append({"index": i, "quantity": _qname(s.quantity), "unit": _unit(s.quantity), "dirs": dirs,
                       "normal": normal, "position": pos, "cell_centered": bool(getattr(s, "cell_centered", False)),
                       "agl": agl, "vectors": bool(vec),
                       "label": f"#{i} {_qname(s.quantity)} {where}{' (vectors)' if vec else ''}".rstrip()})

    # cut-cell (GEOM) slices: &SLCF SLICETYPE='INCLUDE_GEOM' (a plane with the cut-cell triangles) or 'CUT_CELLS'
    # (the cut cells themselves; FDS writes 0 for every value, so they are drawn as a grid)
    gslices = []
    for i, g in enumerate(_try(lambda: list(sim.geomslices), []) or []):
        st = _try(lambda i=i: fds_utils.geomslice_parts(sim, i)["type"], None)
        if st is None:
            continue
        cc = st == "CUT_CELLS"
        gslices.append({"index": i, "quantity": "cut cells" if cc else _qname(g.quantity), "unit": "" if cc else _unit(g.quantity),
                        "type": st, "label": f"#{i} " + ("cut-cell grid" if cc else f"{_qname(g.quantity)} ({st or 'GEOM'})")})

    bq = {}
    for o in _try(lambda: list(sim.obstructions), []) or []:
        for q in _try(lambda o=o: o.quantities, []) or []:
            bq.setdefault(_qname(q), _unit(q))
    isos = [{"index": i, "quantity": _qname(x.quantity), "levels": _floats(_try(lambda x=x: x.levels))}
            for i, x in enumerate(_try(lambda: list(sim.isosurfaces), []) or [])]
    parts = [{"index": i, "name": getattr(p, "class_name", None) or f"class {i}",
              "quantities": [_qname(q) for q in _try(lambda p=p: p.quantities, []) or []]}
             for i, p in enumerate(_try(lambda: list(sim.particles), []) or [])]

    hmax, tmin, tmax = 1200.0, 20.0, 2000.0
    for s in _try(lambda: list(sim.smoke_3d), []) or []:
        for ss in s.subsmokes[:1]:
            sc = getattr(ss, "_s3d_scale", None) or {}
            kind = _smoke_kind(_qname(s.quantity))
            if sc.get("kind") == "linear" and kind == "fire":
                hmax = sc["hi"]
            elif sc.get("kind") == "linear" and kind == "temp":     # not CO2 (0-0.1) of FDS <= 6.7.6
                tmin, tmax = sc["lo"], sc["hi"]
    return {"chid": _try(lambda: sim.chid, ""), "bounds": bounds, "meshes": meshes, "times": [round(float(t), 4) for t in times],
            "obstructions": obsts, "devices": devices, "smoke3d": smokes, "slices": slices, "geomslices": gslices,
            "boundary_quantities": [{"quantity": k, "unit": v} for k, v in sorted(bq.items())],
            "isosurfaces": isos, "particles": parts, "hrrpuv_max": hmax, "temp_minmax": [tmin, tmax],
            "geoms": [{"index": i, "quantity": _qname(g.quantity), "unit": _unit(g.quantity), "n_t": len(_try(lambda g=g: g.times, [])),
                       "mesh": _geom_mesh_index(sim, i)}
                      for i, g in enumerate(_try(lambda: list(sim.geom_data), []) or [])],
            # GEOM shapes (.ge) of a run with no GEOM boundary output (e.g. stopped before its first output):
            # still drawn, in their SURF colours, as Smokeview does
            "geom_shapes": bool(fds_extra.ge_files(sim))}


def _smoke_k(sim, smoke) -> float:
    """Mass extinction coefficient (m2/kg) from the SMOKF3D line of this quantity's first file."""
    import os

    def read():
        smv = getattr(sim, "smv_file_path", None) or fds_utils.resolve_case_path(sim.root_path)
        out = {}
        with open(smv, errors="replace") as f:
            lines = f.read().splitlines()
        for i, line in enumerate(lines):
            if line.startswith(("SMOKF3D", "SMOKG3D")) and i + 1 < len(lines):
                v = line.split()
                out[os.path.basename(lines[i + 1].strip()).lower()] = float(v[2]) if len(v) > 2 else 0.0
        return out
    sc = _try(lambda: smoke.subsmokes[0]._s3d_scale, None) or {}
    if sc.get("k"):                                       # FDS <= 6.7.6: K from the input / FDS default
        return float(sc["k"])
    ks = _cached(("kext", id(sim)), read)
    f = os.path.basename(_try(lambda: smoke.subsmokes[0]._file_path, "") or "").lower()
    return float(ks.get(f) or 0.0)


# ─────────────────────────────────────────────────────────────────────────────
#  frames
# ─────────────────────────────────────────────────────────────────────────────

def _smoke_range(smoke) -> tuple:
    vol = fds_utils.LazyVolume(smoke).whole()
    if vol is None:                                      # too large to merge: the meshes' own values
        parts = [s.data for s in smoke.subsmokes]
        lo = min(float(np.nanmin(p)) for p in parts)
        hi = max(float(np.nanmax(p)) for p in parts)
    else:
        lo, hi = float(np.nanmin(vol)), float(np.nanmax(vol))
    return float(max(0.0, lo)), hi if np.isfinite(hi) else 1.0


def smoke_frame(sim, index: int, time: float, max_voxels: int = 2_000_000) -> tuple:
    smoke = sim.smoke_3d[int(index)]
    vol = fds_utils.LazyVolume(smoke)                    # only this frame is merged
    coords = vol.coords
    times = np.asarray(smoke.times, dtype=float)[:vol.shape[0]]
    if not len(times):
        raise ValueError(f"Smoke3D {_qname(smoke.quantity)} has no output frames: the run ended before its first "
                         "Smoke3D output")
    it = _nearest(times, time)
    field = np.nan_to_num(np.asarray(vol[it], dtype=np.float32), nan=0.0)
    cs = []
    for a, d in enumerate("xyz"):
        c = np.asarray(coords[d], float).ravel() if isinstance(coords, dict) and d in coords else np.array([])
        if len(c) != field.shape[a]:
            raise ValueError("Smoke3D grid coordinates unavailable")
        cs.append(c)
    f = 1
    if field.size > max_voxels:
        field, cs, fac = fds_extra._block_max(field, cs, max_voxels)
        f = int(np.max(fac))
    field, cs = _resample_uniform(field, cs)
    dmin, vmax = _cached(("srange", id(sim), int(index)), lambda: _smoke_range(smoke))
    vmin = 0.0                                           # data are value / vmax
    data = np.clip(field / (vmax if vmax > 0 else 1.0), 0, 1).astype(np.float32)
    meta = {"shape": [int(n) for n in data.shape], "lo": [float(c[0]) for c in cs], "hi": [float(c[-1]) for c in cs],
            "time": float(times[it]), "it": it, "vmin": vmin, "vmax": vmax, "data_min": dmin, "frame_max": float(field.max()),
            "block": f, "quantity": _qname(smoke.quantity), "unit": _unit(smoke.quantity)}
    return meta, _f16(data.transpose(2, 1, 0))           # x fastest


def _slice3d_data(sim, index: int, axis: str, value) -> dict:
    """A cut through a 3-D slice for every output time; colour range over the whole 3-D slice and run, so the
    colours do not change as the plane moves."""
    slc = fds_utils._resolve_slice(sim, int(index))
    rng = _cached(("s3drange", id(sim), int(index)), lambda: fds_utils.slice3d_range(slc))
    key = ("slice3d", id(sim), int(index), str(axis), None if value is None else round(float(value), 6))

    def build():
        data, ca, cb, da, db, pos = fds_utils.slice3d_cut(slc, axis, value)
        return {"data": data, "ca": np.asarray(ca, float), "cb": np.asarray(cb, float), "dirs": [da, db],
                "times": np.asarray(slc.times, float)[:data.shape[0]], "vmin": rng[0], "vmax": rng[1],
                "position": pos, "normal": str(axis).lower()}
    return _cached(key, build)


def _slice_data(sim, index: int):
    def build():
        slc = fds_utils._resolve_slice(sim, int(index))      # range and no-frames checks
        data, ca, cb, da, db, _ = fds_extra.slice_frames(slc)
        data = np.asarray(data, dtype=np.float32)
        fin = data[np.isfinite(data)]
        return {"data": data, "ca": np.asarray(ca, float), "cb": np.asarray(cb, float), "dirs": [da, db],
                "times": np.asarray(slc.times, float)[:data.shape[0]],
                "vmin": float(fin.min()) if fin.size else 0.0, "vmax": float(fin.max()) if fin.size else 1.0}
    return _cached(("slice", id(sim), int(index)), build)


def slice_frame(sim, index: int, time: float, axis: Optional[str] = None, value: Optional[float] = None) -> tuple:
    slc = fds_utils._resolve_slice(sim, int(index))
    volume = len(list(getattr(slc, "extent_dirs", []) or [])) == 3
    s = _slice3d_data(sim, index, axis or "z", value) if volume else _slice_data(sim, index)
    it = _nearest(s["times"], time)
    dirs = s["dirs"]
    normal = ({"x", "y", "z"} - set(dirs)).pop()
    if volume:
        pos = s["position"]
    else:
        pos = _try(lambda: float(np.asarray(slc.get_coordinates()[normal]).ravel()[0]))
        if pos is None:
            pos = float(getattr(slc.extent, f"{normal}_start"))
    field = s["data"][it]
    data = (field - s["vmin"]) / ((s["vmax"] - s["vmin"]) or 1.0)
    meta = {"shape": [len(s["ca"]), len(s["cb"])], "dirs": dirs, "normal": normal, "position": pos,
            "a": [float(s["ca"][0]), float(s["ca"][-1])], "b": [float(s["cb"][0]), float(s["cb"][-1])],
            "time": float(s["times"][it]), "it": it, "vmin": s["vmin"], "vmax": s["vmax"],
            "quantity": _qname(slc.quantity), "unit": _unit(slc.quantity), "agl": None, "volume": volume}
    body = _f16_field(np.asarray(data, np.float32).T)    # first in-plane axis fastest
    z = fds_utils.agl_heights(sim, slc, s["ca"], s["cb"]) if list(dirs) == ["x", "y"] and not volume else None
    if z is not None:
        # terrain-following slice: per-node heights (float32, same order) after the field, 4-byte aligned
        meta["agl"] = fds_utils.slice_agl(sim, slc)
        body += b"\0" * (-len(body) % 4) + np.nan_to_num(z, nan=pos).astype(np.float32).T.tobytes()
    return meta, body


def vector_frame(sim, index: int, time: float, stride: Optional[int] = None) -> tuple:
    """Velocity vectors of a 2-D slice written with VECTOR=T at the nearest output time, every `stride`-th
    point (None: about 60 arrows along the longer side). Body: float32 u, v, w (the components FDS wrote; NaN =
    no value), first in-plane axis fastest; then, for an AGL slice, the per-point heights."""
    slc = fds_utils._resolve_slice(sim, int(index))
    info = _cached(("vecinfo", id(sim), int(index)), lambda: fds_utils.slice_vector_info(slc), limit=16)
    if info is None:
        raise ValueError(f"Slice {index} has no U/V/W-VELOCITY companions: add VECTOR=T to its &SLCF line")
    smax = _cached(("vecmax", id(sim), int(index)), lambda: fds_utils.slice_vector_speed_max(info), limit=16)
    it = _nearest(info["times"], time)
    comps, ca, cb = fds_utils.slice_vector_frame(info, it)
    s = int(stride) if stride else max(1, int(np.ceil(max(len(ca), len(cb)) / 60)))
    ca, cb = ca[::s], cb[::s]
    dirs = info["dirs"]
    normal = ({"x", "y", "z"} - set(dirs)).pop()
    pos = _try(lambda: float(np.asarray(slc.get_coordinates()[normal]).ravel()[0]))
    if pos is None:
        pos = float(getattr(slc.extent, f"{normal}_start"))
    meta = {"shape": [len(ca), len(cb)], "dirs": dirs, "normal": normal, "position": pos, "stride": s,
            "a": [float(v) for v in ca], "b": [float(v) for v in cb], "keys": info["keys"], "speed_max": smax,
            "time": float(info["times"][it]), "it": it, "unit": "m/s", "agl": None}
    body = b"".join(np.ascontiguousarray(comps[k][::s, ::s].T, np.float32).tobytes() for k in info["keys"])
    z = fds_utils.agl_heights(sim, slc, ca, cb) if list(dirs) == ["x", "y"] else None
    if z is not None:
        meta["agl"] = fds_utils.slice_agl(sim, slc)
        body += np.nan_to_num(z, nan=pos).astype(np.float32).T.tobytes()
    return meta, body


def _surface_rgb(sim, si, nf) -> tuple:
    """Per-face RGB (uint8) from each face's SURF index, and the SURF names used."""
    si = np.asarray(si if si is not None else [], int)
    if len(si) != nf:
        return np.full((nf, 3), 176, np.uint8), []
    surfaces = _try(lambda: list(sim.surfaces), []) or []
    rgb = np.full((nf, 3), 176, np.uint8)
    names = []
    for k in np.unique(si):
        s = surfaces[k] if 0 <= k < len(surfaces) else None
        c = _floats(getattr(s, "rgb", None)) if s is not None else []
        if c and max(c) <= 1:
            c = [v * 255 for v in c]
        if c:
            rgb[si == k] = np.clip(np.round(c[:3]), 0, 255).astype(np.uint8)
        names.append(getattr(s, "name", f"SURF {k}") if s is not None else f"SURF {k}")
    return rgb, names


def _geom_surface_rgb(sim, gb) -> tuple:
    """Per-face RGB (uint8) from the SURF each GEOM face belongs to, and the SURF names used."""
    return _surface_rgb(sim, _try(lambda: gb.surf_ind, None), len(np.asarray(gb.faces)))


def _geom_mesh_index(sim, index: int) -> int:
    """First GEOM boundary output read from the same geometry files (.gcf/.gbf per mesh) as `index`: FIRE ARRIVAL
    TIME and LS SPREAD RATE of a WUI terrain share one 2.27 M-face mesh, so it is built and sent once."""
    def build():
        keys = [tuple(sorted(_try(lambda g=g: g.file_paths_gbf.items(), []) or [])) for g in sim.geom_data]
        return [next(j for j, k in enumerate(keys) if k == key and key) if key else i for i, key in enumerate(keys)]
    first = _cached(("geommeshidx", id(sim)), build, limit=8)
    return first[int(index)] if 0 <= int(index) < len(first) else int(index)


def geom_mesh(sim, index: int) -> tuple:
    """Triangles of a GEOM boundary output (terrain, complex geometry): float32 vertices, uint32 faces
    and per-face SURF colours. Sent once; geom_frame then sends only the face values. index -1: the GEOM
    shapes from the .ge files, for a run without GEOM boundary output."""
    if int(index) < 0:
        def build_ge():
            gs = fds_extra.GeomShapes(sim)
            rgb, names = _geom_surface_rgb(sim, gs)
            return gs.vertices.astype(np.float32), gs.faces.astype(np.uint32), rgb, names
        V, F, rgb, names = _cached(("geomshape", id(sim)), build_ge, limit=4)
        meta = {"n_verts": int(len(V)), "n_faces": int(len(F)), "quantity": None, "unit": "", "surfaces": names}
        c = rgb.tobytes()
        return meta, V.tobytes() + F.tobytes() + c + b"\0" * (-len(c) % 4)
    index = _geom_mesh_index(sim, index)
    gb = sim.geom_data[int(index)]

    def build():
        V = np.asarray(gb.vertices, np.float32)
        F = np.asarray(gb.faces, np.uint32)
        rgb, names = _geom_surface_rgb(sim, gb)
        return V, F, rgb, names
    V, F, rgb, names = _cached(("geommesh", id(sim), int(index)), build, limit=4)
    meta = {"n_verts": int(len(V)), "n_faces": int(len(F)), "quantity": _qname(gb.quantity),
            "unit": _unit(gb.quantity), "surfaces": names}
    body = V.tobytes() + F.tobytes()
    c = rgb.tobytes()
    return meta, body + c + b"\0" * (-len(c) % 4)


def _geom_range(gb) -> tuple:
    """Whole-run (min, max) of a GEOM quantity, read frame by frame (undetermined values left out)."""
    def build():
        lo, hi = np.inf, -np.inf
        for it in range(len(gb.times)):
            v = fds_utils.undetermined_to_nan(gb.quantity, gb.frame(it))
            v = v[np.isfinite(v)]
            if v.size:
                lo, hi = min(lo, float(v.min())), max(hi, float(v.max()))
        return (lo, hi) if np.isfinite(lo) else (0.0, 1.0)
    return _cached(("geomrange", id(gb)), build, limit=16)


def geom_frame(sim, index: int, time: float) -> tuple:
    """Values of every GEOM face (float32, NaN = no value, e.g. fire not arrived) at the nearest output time."""
    gb = sim.geom_data[int(index)]
    times = np.asarray(gb.times, float)
    if not len(times):
        raise ValueError(f"GEOM boundary {_qname(gb.quantity)} has no output frames")
    it = _nearest(times, time)
    vals = np.asarray(fds_utils.undetermined_to_nan(gb.quantity, gb.frame(it)), np.float32)
    lo, hi = _geom_range(gb)
    meta = {"time": float(times[it]), "it": int(it), "vmin": lo, "vmax": hi, "quantity": _qname(gb.quantity),
            "unit": _unit(gb.quantity), "n_nan": int(np.isnan(vals).sum())}
    return meta, vals.tobytes()


def _gsl(sim, index: int) -> dict:
    return _cached(("gsl", id(sim), int(index)), lambda: fds_utils.geomslice_parts(sim, index), limit=16)


def gslice_mesh(sim, index: int) -> tuple:
    """Triangles of a cut-cell (GEOM) slice over all its meshes: float32 vertices then uint32 faces. Sent once;
    gslice_frame then sends only the values (per vertex, or per face for CELL_CENTERED)."""
    G = _gsl(sim, index)
    V = np.asarray(G["V"], np.float32)
    F = np.asarray(G["F"], np.uint32)
    meta = {"n_verts": int(len(V)), "n_faces": int(len(F)), "per": G["per"], "type": G["type"],
            "meshes": [p["mesh"] for p in G["parts"]]}
    return meta, V.tobytes() + F.tobytes()


def gslice_frame(sim, index: int, time: float) -> tuple:
    """Float32 values of a cut-cell slice (NaN = mesh without that frame) at the nearest output time; the colour
    range is the whole run's."""
    G = _gsl(sim, index)
    if not len(G["times"]):
        raise ValueError(f"Cut-cell slice {index} has no output frames")
    vals, t_used = fds_utils.geomslice_frame(G, time)
    lo, hi = _cached(("gslrange", id(sim), int(index)), lambda: fds_utils.geomslice_range(G), limit=16)
    cc = G["type"] == "CUT_CELLS"
    meta = {"time": t_used, "vmin": lo, "vmax": hi, "per": G["per"], "type": G["type"], "n": int(len(vals)),
            "quantity": "cut cells" if cc else _qname(G["quantity"]), "unit": "" if cc else _unit(G["quantity"])}
    return meta, np.asarray(vals, np.float32).tobytes()


def _boundary_faces(sim, quantity: str) -> dict:
    def build():
        faces, lo, hi = [], np.inf, -np.inf
        for o in sim.obstructions:
            if quantity not in [_qname(q) for q in _try(lambda o=o: o.quantities, []) or []]:
                continue
            bb = _ext6(_try(lambda o=o: o.bounding_box))
            for orient in (-1, 1, -2, 2, -3, 3):
                try:
                    arr = np.asarray(fds_utils._get_bndf_arr(o, quantity, orient), dtype=np.float32)
                    gc = fds_utils._bndf_coords(o, quantity, orient)
                except Exception:
                    continue
                if arr.ndim != 3 or not arr.size:
                    continue
                a = abs(orient) - 1
                plane = bb[2 * a + (1 if orient > 0 else 0)] if bb else None
                fin = arr[np.isfinite(arr)]
                if fin.size:
                    lo, hi = min(lo, float(fin.min())), max(hi, float(fin.max()))
                faces.append({"obst": str(o.id), "orient": orient, "plane": plane,
                              "dirs": [d for d in "xyz" if d != "xyz"[a]],
                              "ca": np.asarray(gc[0], float), "cb": np.asarray(gc[1], float),
                              "data": arr, "times": np.asarray(o.times, float)[:arr.shape[0]]})
        if not faces:
            raise ValueError(f"No boundary data for '{quantity}'")
        return {"faces": faces, "vmin": lo if np.isfinite(lo) else 0.0, "vmax": hi if np.isfinite(hi) else 1.0}
    return _cached(("bndf", id(sim), quantity), build, limit=12)


def boundary_frame(sim, quantity: str, time: float) -> tuple:
    B = _boundary_faces(sim, quantity)
    vmin, vmax = B["vmin"], B["vmax"]
    span = (vmax - vmin) or 1.0
    parts, faces, off, t_used = [], [], 0, None
    for f in B["faces"]:
        it = _nearest(f["times"], time)
        t_used = float(f["times"][it]) if len(f["times"]) else t_used
        d = (f["data"][it] - vmin) / span
        na, nb = d.shape
        faces.append({"obst": f["obst"], "orient": f["orient"], "plane": f["plane"], "dirs": f["dirs"],
                      "a": [float(f["ca"][0]), float(f["ca"][-1])], "b": [float(f["cb"][0]), float(f["cb"][-1])],
                      "shape": [na, nb], "offset": off})
        parts.append(_f16_field(np.asarray(d, np.float32).T))
        off += na * nb
    meta = {"faces": faces, "vmin": vmin, "vmax": vmax, "time": t_used, "quantity": quantity,
            "unit": next((_unit(q) for o in sim.obstructions for q in (_try(lambda o=o: o.quantities, []) or [])
                          if _qname(q) == quantity), "")}
    return meta, b"".join(parts)


def iso_frame(sim, index: int, time: float, level: Optional[int] = None, max_triangles: int = 1_500_000) -> tuple:
    iso = sim.isosurfaces[int(index)]
    n = fds_utils.iso_frame_count(iso)
    times = np.asarray(iso.times, dtype=float)[:n]
    it = _nearest(times, time)
    verts, tris, _colors = iso.to_global(it)
    V = np.asarray(verts, dtype=np.float32).reshape(-1, 3)
    levels = _floats(_try(lambda: iso.levels)) or []
    groups, T = [], []
    start = 0
    for li, tri in enumerate(tris):
        if level is not None and li != int(level):
            continue
        tri = np.asarray(tri, dtype=np.uint32).reshape(-1, 3)
        if len(tri) > max_triangles:
            tri = tri[:: int(np.ceil(len(tri) / max_triangles))]
        T.append(tri)
        groups.append({"level": li, "value": levels[li] if li < len(levels) else li, "start": start * 3, "count": len(tri) * 3})
        start += len(tri)
    T = np.concatenate(T) if T else np.zeros((0, 3), np.uint32)
    meta = {"n_vertices": int(len(V)), "n_indices": int(T.size), "groups": groups, "time": float(times[it]) if n else 0.0,
            "quantity": _qname(iso.quantity), "unit": _unit(iso.quantity)}
    return meta, np.ascontiguousarray(V, "<f4").tobytes() + np.ascontiguousarray(T, "<u4").tobytes()


def particle_frame(sim, index: int, time: float, quantity: Optional[str] = None, max_points: int = 200_000) -> tuple:
    part = sim.particles[int(index)]
    times = np.asarray(_try(lambda: sim.particles.times, []), dtype=float)
    it = _nearest(times, time) if len(times) else 0
    P = np.asarray(part.positions[it], dtype=np.float32).reshape(-1, 3)
    step = int(np.ceil(len(P) / max_points)) if len(P) > max_points else 1
    P = P[::step]
    meta = {"n": int(len(P)), "time": float(times[it]) if len(times) else 0.0, "has_values": False, "step": step}
    out = np.ascontiguousarray(P, "<f4").tobytes()
    if quantity:
        def rng():
            vals = [np.asarray(v, float) for v in part.data[quantity] if len(v)]
            allv = np.concatenate(vals) if vals else np.array([0.0, 1.0])
            return float(np.nanmin(allv)), float(np.nanmax(allv))
        vmin, vmax = _cached(("prange", id(sim), int(index), quantity), rng)
        v = np.asarray(part.data[quantity][it], dtype=np.float32)[::step]
        if len(v) == len(P):
            meta.update({"has_values": True, "vmin": vmin, "vmax": vmax, "quantity": quantity,
                         "label": fds_utils._part_label(part, quantity)})       # with the unit
            out += _f16((v - vmin) / ((vmax - vmin) or 1.0))
    return meta, out
