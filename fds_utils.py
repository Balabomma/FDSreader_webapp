"""
FDS Viewer — fdsreader Helper Functions
========================================
All fdsreader data-access and matplotlib rendering logic lives here,
keeping app.py thin (routes only).
"""

from __future__ import annotations

import io
import os
import base64
import textwrap
import traceback
import warnings
from typing import Any, Optional

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import fdsreader

# ── fdsreader boundary-loader fix ───────────────────────────────────────────
# FDS writes the boundary patch of an obstruction face that lies on a mesh interface into the
# mesh that holds the gas cell, but numbers the obstruction as in the neighbouring mesh.
# fdsreader looks the number up in the wrong mesh: numbers beyond that mesh's list raise
# IndexError and the whole .bf file is skipped (Simulation.load_errors); numbers that happen to
# exist attach the patch to an unrelated obstruction without any warning. Measured on
# a large multi-mesh case: 30 of 50 .bf files lost, 1415 of 76165 patches on the wrong obstruction.
# The loader below checks each patch against the face of its obstruction, moves it to the
# obstruction with the same number in a neighbouring mesh when that is where it lies, and drops
# only the patches it cannot place. Counts are kept in sim._bndf_fix.

def _patch_on_face(patch, sub, tol: float) -> bool:
    e, s = patch.extent, sub.extent
    o = int(patch.orientation)
    if o == 0:
        return False
    ax = "xyz"[abs(o) - 1]
    face = getattr(s, f"{ax}_end") if o > 0 else getattr(s, f"{ax}_start")
    if abs(getattr(e, f"{ax}_start") - face) > tol:
        return False
    return all(getattr(e, f"{a}_start") >= getattr(s, f"{a}_start") - tol and
               getattr(e, f"{a}_end") <= getattr(s, f"{a}_end") + tol for a in "xyz" if a != ax)


def _assign_boundary_patches(sim, mesh, patches: dict) -> dict:
    """{obstruction number: [patches]} → {id(subobstruction): (subobstruction, [patches])}."""
    import numpy as _np
    stats = sim.__dict__.setdefault("_bndf_fix", {"kept": 0, "moved": 0, "dropped": 0})
    tol = max(float(_np.max(_np.diff(_np.asarray(mesh.coordinates[a], float)))) for a in "xyz") + 1e-6
    out: dict = {}
    for k, plist in patches.items():
        own = sim._subobstructions[mesh.id]
        for p in plist:
            target = own[k] if k < len(own) and _patch_on_face(p, own[k], tol) else None
            if target is not None:
                stats["kept"] += 1
            else:
                for mid, subs in sim._subobstructions.items():
                    if mid != mesh.id and k < len(subs) and _patch_on_face(p, subs[k], tol):
                        target = subs[k]
                        stats["moved"] += 1
                        break
            if target is None:
                stats["dropped"] += 1
                continue
            out.setdefault(id(target), (target, []))[1].append(p)
    return out


def _add_patches_merged(sub, bid, cell_centered, quantity, short_name, unit, plist, times, lower, upper):
    """SubObstruction._add_patches ignores a second call for the same quantity; merge instead."""
    b = sub._boundary_data.get(bid)
    if b is None:
        sub._add_patches(bid, cell_centered, quantity, short_name, unit, plist, times, lower, upper)
        return
    have = {p.orientation for p in b._patches}
    for p in plist:
        if p.orientation not in have:      # one patch per face; the obstruction's own patch wins
            b._patches.append(p)
            p._boundary_parent = b


def _install_boundary_loader_fix() -> bool:
    import inspect
    import textwrap
    import fdsreader.simulation as _fsim
    try:
        inner = _fsim.Simulation._load_boundary_data.__wrapped__
        src = textwrap.dedent(inspect.getsource(inner))
    except (AttributeError, OSError, TypeError):
        return False
    old = """    for obst_index, p in patches.items():
        for patch in p:
            patch._post_init(patch_offset)

        self._subobstructions[mesh.id][obst_index]._add_patches(
            bid, cell_centered, quantity, short_name, unit, p, times, lower_bounds, upper_bounds
        )"""
    new = """    for obst_index, p in patches.items():
        for patch in p:
            patch._post_init(patch_offset)
    for _sub, p in _assign_boundary_patches(self, mesh, patches).values():
        _add_patches_merged(_sub, bid, cell_centered, quantity, short_name, unit, p, times, lower_bounds, upper_bounds)"""
    if src.count(old) != 1:
        return False                          # fdsreader changed: keep its own loader
    ns = dict(vars(_fsim))
    ns.update(_assign_boundary_patches=_assign_boundary_patches, _add_patches_merged=_add_patches_merged)
    exec(compile(src.replace(old, new), _fsim.__file__, "exec"), ns)
    _fsim.Simulation._load_boundary_data = ns["_load_boundary_data"]
    return True


BNDF_LOADER_FIXED = _install_boundary_loader_fix()


def _install_mask_fix() -> bool:
    """Mesh.get_obstruction_mask marks only the first sub-obstruction an obstruction has in a mesh
    (obst[self]); an obstruction with several there (MULT copies, hole fragments, see
    regroup_obstructions) would leave the others unmasked. Mark all of them."""
    import inspect
    import textwrap
    import fdsreader.fds_classes.mesh as _fmesh
    try:
        src = textwrap.dedent(inspect.getsource(_fmesh.Mesh.get_obstruction_mask))
    except (AttributeError, OSError, TypeError):
        return False
    old = "    for obst in self.obstructions:\n        subobst = obst[self]\n"
    new = "    for subobst in [so for obst in self.obstructions for so in obst._subobstructions.get(self.id, [])]:\n"
    if src.count(old) != 1:
        return False
    ns = dict(vars(_fmesh))
    exec(compile(src.replace(old, new), _fmesh.__file__, "exec"), ns)
    _fmesh.Mesh.get_obstruction_mask = ns["get_obstruction_mask"]
    return True


MASK_FIXED = _install_mask_fix()


def _install_steps_fix() -> bool:
    """FDS writes '**********' when a CHID_steps.csv value overflows its field (CPU Time of a long
    run); np.loadtxt then fails and fdsreader drops the whole file (gc_3_3: 4 of 62 rows starred,
    Performance page empty). Read the starred fields as NaN instead."""
    import io
    import re
    from fdsreader.simulation import Simulation
    from fdsreader.utils.misc import log_error
    if getattr(Simulation, "_steps_fixed", False):
        return True

    @log_error("csv")                                  # as fdsreader: a bad file never stops the case loading
    def _load_step_data(self, file_path: str):
        with open(file_path) as f:
            f.readline()
            header = f.readline()
            body = re.sub(r"(?<=,)\s*\*+\s*(?=,|$)", "nan", f.read(), flags=re.M)
        keys = [n.replace('"', "").strip() for n in header.split(",")][2:]
        timesteps = np.loadtxt(io.StringIO(body), dtype=np.dtype("datetime64[ms]"), delimiter=",", ndmin=1, usecols=1)
        values = np.loadtxt(io.StringIO(body), delimiter=",", usecols=range(2, len(keys) + 2), ndmin=2)
        data = self._transform_csv_data(keys, values)
        data["Time Step"] = timesteps
        return data
    Simulation._load_step_data = _load_step_data
    Simulation._steps_fixed = True
    return True


STEPS_FIXED = _install_steps_fix()


def _install_patch_read_fix() -> bool:
    """Patch.data reads the whole .bf file to pick out one patch (the other patches' bytes are dtype
    padding), so a file with N boundary faces is read N times by anything that touches every face
    (boundary colour ranges, Smokeview boundary layer, raw export): a large case read ~1 GB/s for minutes.
    Read each file once into a small LRU of raw timestep blocks and slice every patch out of it."""
    import os
    import threading
    from collections import OrderedDict
    import fdsreader.bndf.obstruction as _fob
    import fdsreader.utils.fortran_data as _fdtype
    prop = getattr(_fob.Patch, "data", None)
    if not isinstance(prop, property) or getattr(prop.fget, "_shared_read", False):
        return False
    raw_get = prop.fget
    budget = int(os.environ.get("FDSVIEWER_BNDF_CACHE_MB", "1024")) * 2 ** 20
    cache: OrderedDict = OrderedDict()
    lock = threading.Lock()

    def rows_of(path, offset, step, n_t):
        st = os.stat(path)
        if step <= 0 or n_t <= 0 or step * n_t > budget or offset + step * n_t > st.st_size:
            return None
        key = (path, offset, step, n_t, st.st_size, st.st_mtime_ns)
        with lock:
            if key in cache:
                cache.move_to_end(key)
                return cache[key]
            with open(path, "rb") as f:
                f.seek(offset)
                rows = np.fromfile(f, dtype=np.uint8, count=step * n_t).reshape(n_t, step)
            cache[key] = rows
            while sum(r.nbytes for r in cache.values()) > budget:
                cache.popitem(last=False)
            return rows

    def data(self):
        if hasattr(self, "_data"):
            return self._data
        if self._n_t == -1:
            self._n_t = (os.stat(self.file_path).st_size - self._initial_offset) // self._time_offset
        n_t = self.n_t(count_duplicates=True)
        rows = rows_of(self.file_path, self._initial_offset, self._time_offset, n_t)
        if rows is None:
            return raw_get(self)
        rec = _fdtype.new((("f", self.dimension.size(cell_centered=False)),))
        start = self._patch_offset
        block = np.ascontiguousarray(rows[:, start:start + rec.itemsize]).view(rec).reshape(n_t)
        shape = self.dimension.shape(cell_centered=False)
        full = block["f1"].reshape((n_t,) + shape, order="F")
        if self.cell_centered:
            full = full[:, :-1, :-1]
        unique_times_indices = np.unique(self._boundary_parent.times, return_index=True)[1]
        self._data = full[unique_times_indices].astype(np.float64)
        return self._data
    data._shared_read = True
    _fob.Patch.data = property(data, doc=prop.__doc__)
    _fob._bndf_rows_cache = cache
    return True


PATCH_READ_FIXED = _install_patch_read_fix()


def _install_dtype_cache() -> bool:
    """fortran_data.new parses a dtype string for every boundary patch header (a large case: 105752 calls,
    4.9 of 8.9 s of the case load) although only a few distinct layouts occur. Cache by format string."""
    import functools
    import fdsreader.utils.fortran_data as _fd
    if getattr(_fd.new, "_cached", False):
        return False
    make = functools.lru_cache(maxsize=4096)(np.dtype)

    def new(data_structure):
        return make(_fd._BASE_FORMAT.format(_fd.new_raw(data_structure)))
    new.__doc__ = _fd.new.__doc__
    new._cached = True
    _fd.new = new
    return True


DTYPE_CACHED = _install_dtype_cache()


def _install_devc_fix() -> bool:
    """_load_DEVC_data indexes np.genfromtxt(...)[:, k], which is 1-D when CHID_devc.csv has one data row
    and empty when it has none (a run stopped at its first output, or a T_END=0 geometry check):
    every Device.data then raises and the Devices page fails. Keep the values 2-D."""
    import inspect
    import textwrap
    import fdsreader.simulation as _fsim
    try:
        src = textwrap.dedent(inspect.getsource(_fsim.Simulation._load_DEVC_data))
    except (AttributeError, OSError, TypeError):
        return False
    old = '        values = np.genfromtxt(infile, delimiter=",", dtype=np.float32, autostrip=True)\n'
    new = old + '        values = values.reshape(-1, len(names)) if values.size else np.empty((0, len(names)), np.float32)\n'
    # A set-up-only run (STOP: Set-up only) lists its devices in the .smv but never writes CHID_devc.csv:
    # give every device an empty series instead of a FileNotFoundError on the Devices page
    head = '    with open(self.devc_path) as infile:\n'
    guard = ('    if not os.path.isfile(self.devc_path):\n'
             '        for _d in self.devices:\n'
             '            for _p in (_d if isinstance(_d, list) else [_d]):\n'
             '                _p._data = np.empty(0, np.float32)\n'
             '        return\n')
    if src.count(old) != 1 or src.count(head) != 1:
        return False
    ns = dict(vars(_fsim))
    exec(compile(src.replace(old, new).replace(head, guard + head), _fsim.__file__, "exec"), ns)
    _fsim.Simulation._load_DEVC_data = ns["_load_DEVC_data"]
    return True


DEVC_FIXED = _install_devc_fix()


def _install_profile_fix() -> bool:
    """_load_profiles takes the profile ID from line 2 of CHID_prof_n.csv, as newer FDS writes it ("ID, IOR,
    face center ..." header, then the ID line). Older FDS writes the ID on line 1 and the "Time(s), Npoints, ..."
    header on line 2, so every such profile was called "Time(s)" and, with several &PROF, all but the last were
    lost (same dictionary key). Read the ID from line 1 when that line is not the "ID, ..." header."""
    import inspect
    import re
    import textwrap
    import fdsreader.simulation as _fsim
    try:
        src = textwrap.dedent(inspect.getsource(_fsim.Simulation._load_profiles))
    except (AttributeError, OSError, TypeError):
        return False
    m = re.search(r"\n( +)infile\.readline\(\)  # Skip \"ID, IOR.*\n\1profile_id = infile\.readline\(\)\.split\(\",\"\)\[0\]\.strip\(\)\n", src)
    if not m:
        return False
    ind = m.group(1)
    new = ("\n" + ind + "_first = infile.readline()\n"
           + ind + "if _first.split(\",\")[0].strip().upper() == \"ID\":\n"
           + ind + "    profile_id = infile.readline().split(\",\")[0].strip()\n"
           + ind + "else:  # older FDS: ID on line 1, then the Time(s) header (skipped below)\n"
           + ind + "    profile_id = _first.split(\",\")[0].strip()\n")
    ns = dict(vars(_fsim))
    exec(compile(src[:m.start()] + new + src[m.end():], _fsim.__file__, "exec"), ns)
    _fsim.Simulation._load_profiles = ns["_load_profiles"]
    return True


PROFILE_FIXED = _install_profile_fix()


def _install_keep_pickle_fix() -> bool:
    """With ENABLE_CACHING off (the app's default), Simulation.__new__ deletes any CHID.pickle already in
    the case folder, so just opening a case here threw away the cache the user's own fdsreader scripts
    had written. Leave the file alone when caching is off; the reload button's clear_persistent still
    removes it on request."""
    import inspect
    import textwrap
    import fdsreader.simulation as _fsim
    try:
        src = textwrap.dedent(inspect.getsource(_fsim.Simulation.__new__))
    except (AttributeError, OSError, TypeError):
        return False
    old = ('    else:\n'
           '        if os.path.isfile(pickle_file_path):\n'
           '            os.remove(pickle_file_path)\n')
    if src.count(old) != 1 or src.count("super().__new__(cls)") != 1:
        return False
    # exec'd code has no __class__ cell for zero-argument super(); Simulation derives from object
    src = src.replace(old, "").replace("super().__new__(cls)", "object.__new__(cls)")
    ns = dict(vars(_fsim))
    exec(compile(src, _fsim.__file__, "exec"), ns)
    _fsim.Simulation.__new__ = staticmethod(ns["__new__"])
    return True


KEEP_PICKLE_FIXED = _install_keep_pickle_fix()


def _install_geom_boundary_fix() -> bool:
    """GeomBoundary (GEOM boundary data, CHID_<mesh>_<n>.be) loads every frame of every mesh even when only
    the vertices or faces are asked for, reads the .be one frame at a time, and .data builds a new copy of the
    whole series on every call. A WUI terrain run (1.5 GB per quantity) then needs several GB
    to draw one frame. Geometry now loads on its own, frame(it) reads one frame from disk, and the full series
    is read in one pass per file and kept once (read-only).
    .be layout (dump.f90 DUMP_SLICE_GEOM_DATA): INTEGER_ONE, VERSION; per frame STIME, (0,0,NVALS,0 | 0,0,0,NVALS),
    then NVALS floats when the mesh has faces."""
    from fdsreader.geom.geometry import GeomBoundary as _GB
    if getattr(_GB, "_lazy_frames", False):
        return False
    head, rec_t, rec_meta = 24, 12, 24

    def load_geometry(self):
        if getattr(self, "_geom_loaded", False):
            return
        V, F, N, S, G = {}, {}, {}, {}, {}
        for mesh in self.file_paths_be:
            load = self._load_gcf if self.file_paths_is_gcf[mesh] else self._load_gbf
            V[mesh], F[mesh], N[mesh], S[mesh], G[mesh] = load(self.file_paths_gbf[mesh])
        self._vertices, self._faces, self._n_faces, self._surf_ind, self._geom_ind = V, F, N, S, G
        self._geom_loaded = True

    def layout(path, n):
        frame = rec_t + rec_meta + (8 + 4 * n if n > 0 else 0)
        return frame, max(0, (os.path.getsize(path) - head) // frame)

    def load_data(self):
        load_geometry(self)
        total = sum(int(n) for n in self._n_faces.values())
        ret = np.full((self.n_t, total), np.nan, np.float32)
        parts, c = {}, 0
        for mesh, path in self.file_paths_be.items():
            n = int(self._n_faces[mesh])
            if n:
                frame, nf = layout(path, n)
                k = min(nf, self.n_t)
                raw = np.fromfile(path, np.uint8, count=head + k * frame)[head:].reshape(k, frame)
                nv = raw[:, rec_t + 4:rec_t + 20].copy().view("<i4")
                if k and not np.all(nv[:, 2] + nv[:, 3] == n):
                    raise ValueError(f"{os.path.basename(path)}: face count changes between frames")
                o = rec_t + rec_meta + 4
                ret[:k, c:c + n] = raw[:, o:o + 4 * n].copy().view("<f4")
            parts[mesh] = ret[:, c:c + n]
            c += n
        ret.flags.writeable = False
        self._data, self._data_all = parts, ret

    def frame(self, it: int) -> np.ndarray:
        """Values of every face (same order as faces) at time index it, read from disk unless cached."""
        load_geometry(self)
        it = int(it)
        if hasattr(self, "_data_all"):
            return self._data_all[it]
        out = []
        for mesh, path in self.file_paths_be.items():
            n = int(self._n_faces[mesh])
            if not n:
                continue
            frame, nf = layout(path, n)
            vals = np.full(n, np.nan, np.float32)
            if 0 <= it < nf:
                with open(path, "rb") as f:
                    f.seek(head + it * frame + rec_t)
                    nv = np.fromfile(f, "<i4", 6)
                    if nv[3] + nv[4] != n:
                        raise ValueError(f"{os.path.basename(path)}: frame {it} has {nv[3] + nv[4]} values, "
                                         f"the geometry has {n} faces")
                    f.seek(4, 1)
                    vals = np.fromfile(f, "<f4", n)
            out.append(vals)
        return np.concatenate(out) if out else np.empty(0, np.float32)

    def geometry_prop(name):
        def get(self):
            load_geometry(self)
            return getattr(_GB, "_orig_" + name).fget(self)
        return property(get)

    for name in ("vertices", "faces", "surf_ind", "geom_ind"):
        setattr(_GB, "_orig_" + name, getattr(_GB, name))
        setattr(_GB, name, geometry_prop(name))

    def data(self):
        if not hasattr(self, "_data_all"):
            load_data(self)
        return self._data_all

    # FDS 6.10+ rewrites CHID_<mesh>_<n>.be.bnd as ONE line (time of the last bound change, running min, max),
    # but fdsreader takes it as the frame list: n_t = 1, so only frame 0 was read, labelled with that time
    # (a WUI run: 181 frames 0-10800 s served as one frame "t = 6060 s" holding the t = 0 values).
    # The frame times are the STIME records in the .be itself.
    def be_times(self):
        if getattr(self, "_be_times", None) is None:
            best = None
            for path in self.file_paths_be.values():
                try:
                    with open(path, "rb") as f:
                        f.seek(head + rec_t)
                        nv = np.fromfile(f, "<i4", 6)
                        if len(nv) < 6:
                            continue
                        frame, nf = layout(path, int(nv[3] + nv[4]))
                        t = np.empty(nf)
                        for k in range(nf):
                            f.seek(head + k * frame + 4)
                            t[k] = np.fromfile(f, "<f4", 1)[0]
                except (OSError, IndexError, ValueError):
                    continue
                if best is None or len(t) > len(best):
                    best = t
            self._be_times = best if best is not None else np.asarray(self.__dict__.get("_bnd_times", []), float)
        return self._be_times

    def set_times(self, v):
        self.__dict__["_bnd_times"] = v
        self._be_times = None

    orig_add = _GB._add_data

    def add_data(self, *a, **k):
        orig_add(self, *a, **k)
        self._be_times = None

    _GB.times = property(be_times, set_times)
    _GB.n_t = property(lambda self: len(be_times(self)), lambda self, v: None)
    _GB._add_data = add_data
    _GB._load_data = load_data
    _GB.data = property(data)
    _GB.frame = frame
    _GB._lazy_frames = True
    return True


GEOM_BOUNDARY_FIXED = _install_geom_boundary_fix()


def _install_smoke3d_fix() -> bool:
    """SubSmoke3D.data returns the raw 0-254 bytes of the .s3d file (and leaves frames with no bytes as
    uninitialised memory). Decode to physical values the way FDS encoded them (see set_smoke3d_scales);
    the decoding is attached to each subsmoke as _s3d_scale. clear_cache drops _data, so a reload decodes again."""
    import fdsreader.smoke3d.smoke3d as _fs3d
    prop = getattr(_fs3d.SubSmoke3D, "data", None)
    if not isinstance(prop, property) or getattr(prop.fget, "_physical", False):
        return False
    raw_get = prop.fget

    def data(self):
        scale = getattr(self, "_s3d_scale", None)
        if scale is None:
            return raw_get(self)
        if not hasattr(self, "_data"):
            src = scale.get("density_file") or self._file_path
            self._data = _smoke3d_decode(_read_s3d_bytes(src, self.times.size, _fs3d._decode_rle), scale)
        return self._data
    data._physical = True
    _fs3d.SubSmoke3D.data = property(data, doc=prop.__doc__)
    return True


def _read_s3d_bytes(path: str, n_t: int, decode_rle) -> np.ndarray:
    """(n_t, nx+1, ny+1, nz+1) uint8 from a .s3d / .s3dd file: header (1, 0, 0, ibar, 0, jbar, 0, kbar), then
    per frame time / (n_in, n_out) / RLE bytes, as Fortran records. Frames with no bytes stay 0."""
    import struct
    with open(path, "rb") as f:
        buf = f.read()

    def rec(p):
        n = struct.unpack_from("<i", buf, p)[0]
        return p + 4, n, p + 8 + n
    p0, n, p = rec(0)
    h = struct.unpack_from("<8i", buf, p0)
    shape = (h[3] - h[2] + 1, h[5] - h[4] + 1, h[7] - h[6] + 1)
    size = shape[0] * shape[1] * shape[2]
    out = np.zeros((n_t,) + shape, dtype=np.uint8)
    for t in range(n_t):
        if p + 4 > len(buf):
            break
        _, _, p = rec(p)                                   # time
        q, _, p = rec(p)
        nout = struct.unpack_from("<2i", buf, q)[1]
        q, n, p = rec(p)
        if nout > 0:
            out[t] = decode_rle(np.frombuffer(buf, np.uint8, n, q), nout, size)[:size].reshape(shape, order="F")
    return out


def _smoke3d_decode(raw: np.ndarray, scale: dict) -> np.ndarray:
    """Bytes -> physical values; scale from set_smoke3d_scales. mid=True: FDS truncated (INT) the value,
    so a byte b stands for [b, b+1) steps and is decoded to b+0.5 (b=0 and b=254, the clipped ends, stay put)."""
    b = np.asarray(raw, dtype=np.float32)
    kind = scale["kind"]
    if kind in ("density", "max"):                         # byte/254 * per-frame max (.sz column)
        ub = np.asarray(scale["maxima"], dtype=np.float32).ravel()
        n = b.shape[0]
        ub = ub[:n] if len(ub) >= n else np.concatenate([ub, np.zeros(n - len(ub), np.float32)])
        return b / np.float32(254) * np.maximum(ub, 0).reshape((n,) + (1,) * (b.ndim - 1))
    if kind == "opacity":                                  # 254 (1 - exp(-K rho DX)), NINT; 254 = opaque
        a = np.minimum(b, np.float32(253.5)) / np.float32(254)
        return (-np.log1p(-a) / np.float32(scale["k_dx"])).astype(np.float32)
    lo, hi = scale["lo"], scale["hi"]
    if scale.get("mid"):
        b = np.where((b > 0) & (b < 254), b + np.float32(0.5), b)
    return np.float32(lo) + b / np.float32(254) * np.float32(hi - lo)


SMOKE3D_FIXED = _install_smoke3d_fix()


def _input_mass_extinction(folder: str) -> tuple:
    """(K, source) for soot opacity of FDS <= 6.7.6, which does not write K to the .smv: a single
    MASS_EXTINCTION_COEFFICIENT in the case's .fds input, else the FDS default 8700 m2/kg."""
    import glob
    import os
    import re
    vals = set()
    for f in glob.glob(os.path.join(folder, "*.fds")):
        try:
            txt = open(f, errors="replace").read()
        except OSError:
            continue
        txt = "\n".join(line.split("!")[0] for line in txt.splitlines())
        vals.update(float(v.replace("d", "e").replace("D", "e"))
                    for v in re.findall(r"MASS_EXTINCTION_COEFFICIENT\s*=\s*([0-9.eEdD+-]+)", txt, re.I))
    if len(vals) == 1:
        return vals.pop(), "input file"
    return 8700.0, "FDS default (not in the .smv)"


def set_smoke3d_scales(sim) -> int:
    """Attach the decoding of every subsmoke's bytes, as FDS smvv.f90 SMOKE3D_TO_FILE wrote them.
    Display type as read.f90 sets it: species quantities (SPEC_ID; soot: mass extinction coefficient > 0
    on the SMOKF3D line) GAS, HRRPUV FIRE, everything else TEMPERATURE.
    - .sz header 0 (FDS <= 6.10): GAS bytes are opacity 254 (1 - exp(-K rho DX(1))); FDS 6.10 also writes the
      density to CHID_m_n.s3dd as byte/254 * .sz column 6, used when present. FIRE / TEMPERATURE bytes are
      truncated: lo + byte/254 (hi - lo).
    - .sz header 1 (newer FDS): GAS bytes are byte/254 * .sz column 4 (per-frame max); others rounded.
    - FDS <= 6.7.6 (no K on the SMOKF3D line): the type is the file number N of CHID_m_N.s3d: 1 soot opacity
      (K = the &SPEC MASS_EXTINCTION_COEFFICIENT, FDS default 8700 m2/kg), 2 HRRPUV, 3 temperature
      (20 C to TEMP_MAX_SMV), 4 CO2 (0 to 0.1); all but soot truncated."""
    import os
    smv = getattr(sim, "smv_file_path", None) or resolve_case_path(sim.root_path)
    hmax, tmin, tmax = 1200.0, 20.0, 2000.0          # FDS defaults (cons.f90)
    ext = {}
    with open(smv, errors="replace") as f:
        lines = f.read().splitlines()
    for i, line in enumerate(lines):
        s = line.strip()
        try:
            if s == "HRRPUV_MINMAX":
                hmax = float(lines[i + 1].split()[1])
            elif s == "TEMP_MINMAX":
                tmin, tmax = (float(v) for v in lines[i + 1].split()[:2])
            elif s.startswith(("SMOKF3D", "SMOKG3D")):
                v = s.split()
                ext[os.path.basename(lines[i + 1].strip()).lower()] = float(v[2]) if len(v) > 2 else None
        except (IndexError, ValueError):
            continue
    n = 0
    k_input = None                                         # FDS <= 6.7.6 does not write K: read it from the input
    for smoke in getattr(sim, "smoke_3d", None) or []:
        name = str(getattr(smoke.quantity, "name", smoke.quantity)).upper()
        for s in smoke.subsmokes:
            path = getattr(s, "_file_path", "")
            k = ext.get(os.path.basename(path).lower(), 0.0)
            try:
                with open(path + ".sz") as f:
                    version = int(float(f.readline().split()[0]))
                    rows = [r.split() for r in f if r.strip()]
            except (OSError, ValueError, IndexError):
                continue                                   # no .sz: leave the raw bytes
            if k is None and version == 0:
                try:
                    ftype = int(os.path.splitext(os.path.basename(path))[0].rsplit("_", 1)[1])
                except (IndexError, ValueError):
                    continue
                if ftype == 1:
                    if k_input is None:
                        k_input = _input_mass_extinction(os.path.dirname(smv))
                    dx = float(np.diff(np.asarray(s.mesh.coordinates["x"], float)[:2])[0])
                    scale = {"kind": "opacity", "k_dx": k_input[0] * dx, "k": k_input[0], "k_source": k_input[1]}
                elif ftype == 2:
                    scale = {"kind": "linear", "lo": 0.0, "hi": hmax, "mid": True}
                elif ftype == 3:
                    scale = {"kind": "linear", "lo": 20.0, "hi": tmax, "mid": True}
                elif ftype == 4:
                    scale = {"kind": "linear", "lo": 0.0, "hi": 0.1, "mid": True}
                else:
                    continue
            elif name == "HRRPUV":
                scale = {"kind": "linear", "lo": 0.0, "hi": hmax, "mid": version == 0}
            elif k > 0 or "DENSITY" in name or "FRACTION" in name:
                dens = path[:-4] + ".s3dd" if path.lower().endswith(".s3d") else path + "d"
                if version >= 1:
                    scale = {"kind": "max", "maxima": [float(r[3]) for r in rows]}
                elif os.path.isfile(dens) and rows and len(rows[0]) >= 6:
                    scale = {"kind": "density", "maxima": [float(r[5]) for r in rows], "density_file": dens}
                elif k:
                    dx = float(np.diff(np.asarray(s.mesh.coordinates["x"], float)[:2])[0])
                    scale = {"kind": "opacity", "k_dx": k * dx}
                else:
                    continue                               # opacity bytes without K: not invertible
            else:
                scale = {"kind": "linear", "lo": tmin, "hi": tmax, "mid": version == 0}
            if hasattr(s, "_data"):
                del s._data                                # decoded again on next access
            s._s3d_scale = scale
            n += 1
    return n


# ── simulation cache ────────────────────────────────────────────────────────
_sim_cache: dict[str, fdsreader.Simulation] = {}


class SimulationPathError(ValueError):
    """The given path is not a loadable FDS case. ``candidates``: .smv files or case folders the user may have meant."""

    def __init__(self, msg, candidates=None):
        super().__init__(msg)
        self.candidates = candidates or []


_SKIP_DIRS = {"venv", ".venv", "env", ".git", "node_modules", "__pycache__", "site-packages", "$recycle.bin"}


def find_cases(root: str, max_depth: int = 3, limit: int = 40, max_dirs: int = 3000) -> list[str]:
    """.smv files under ``root`` (breadth-first, ``max_depth`` folders down), for 'did you mean' hints."""
    import os
    found, queue, seen = [], [(root, 0)], 0
    while queue and len(found) < limit and seen < max_dirs:
        d, depth = queue.pop(0)
        seen += 1
        try:
            entries = sorted(os.scandir(d), key=lambda e: e.name.lower())
        except OSError:
            continue
        for e in entries:
            try:
                if e.is_file() and e.name.lower().endswith(".smv"):
                    found.append(e.path)
                elif (e.is_dir() and depth < max_depth and not e.name.startswith(".")
                      and e.name.lower() not in _SKIP_DIRS):
                    queue.append((e.path, depth + 1))
            except OSError:
                continue
    return found[:limit]


def normalise_case_path(path: str) -> str:
    """Strip whitespace and the quotes Windows "Copy as path" adds; normalise separators."""
    import os
    p = (path or "").strip().strip('"').strip("'").strip()
    return os.path.normpath(p) if p else ""


def _cache_key(path: str) -> str:
    import os
    return os.path.normcase(os.path.abspath(normalise_case_path(path)))


def resolve_case_path(path: str) -> str:
    """The CHID.smv a user-given path stands for: the file itself, the one .smv in a folder,
    or the only case in its sub-folders. Raises SimulationPathError (with candidates) otherwise."""
    import os
    p = normalise_case_path(path)
    if not p:
        raise SimulationPathError("No simulation path given")
    if os.path.isfile(p):
        if p.lower().endswith(".smv"):
            return p
        stem = os.path.splitext(p)[0]
        if p.lower().endswith((".zip", ".7z", ".tar", ".gz", ".tgz", ".rar")):
            near = [d for d in (stem, stem[:-4] if stem.lower().endswith(".tar") else None) if d and os.path.isdir(d)]
            raise SimulationPathError(f"{p} is an archive: unzip it and open the folder"
                                      + (". Already unpacked here:" if near else ""), near or None)
        # any other file of a case (CHID.fds, .out, a CSV): the one .smv beside it
        smvs = sorted(f for f in os.listdir(os.path.dirname(p)) if f.lower().endswith(".smv"))
        if len(smvs) == 1:
            return os.path.join(os.path.dirname(p), smvs[0])
        near = ([os.path.join(os.path.dirname(p), f) for f in smvs] if smvs else
                [stem] if os.path.isdir(stem) and find_cases(stem) else None)
        raise SimulationPathError(f"Not an .smv file: {p} (give the case folder or its CHID.smv)"
                                  + (". Case folder of that name:" if near else ""), near)
    elif os.path.isdir(p):
        smvs = sorted(f for f in os.listdir(p) if f.lower().endswith(".smv"))
        if not smvs:
            found = find_cases(p)
            if len(found) == 1:
                return found[0]          # e.g. case/rundir/CHID.smv: nothing to choose
            if found:
                raise SimulationPathError(
                    f"No .smv file directly in {p}, but {len(found)}{'+' if len(found) >= 40 else ''} "
                    f"case(s) in its sub-folders. Pick one:", found)
            raise SimulationPathError(f"No .smv file in {p} or its sub-folders (point to the folder FDS wrote its output to)")
        if len(smvs) > 1:
            raise SimulationPathError(f"{len(smvs)} cases in {p}. Pick one:",
                                      [os.path.join(p, f) for f in smvs])
        # fdsreader searches folders recursively (despite its docstring), so a case folder with
        # a sub-folder holding another .smv (e.g. _check/) fails as "multiple simulations":
        # hand it the one .smv of this folder directly.
        p = os.path.join(p, smvs[0])
    else:
        raise SimulationPathError(f"Path not found: {p}")
    return p


def load_simulation(path: str) -> fdsreader.Simulation:
    """Load (or return cached) fdsreader.Simulation from a case folder or a CHID.smv file.

    One cache entry per case, however the path is spelled. Raises SimulationPathError.
    """
    p = resolve_case_path(path)
    key = _cache_key(p)
    if key not in _sim_cache:
        sim = fdsreader.Simulation(p)
        try:
            regroup_obstructions(sim)
        except Exception:
            traceback.print_exc()                  # keep fdsreader's grouping
        try:
            snap_obstructions_to_grid(sim)         # after the regroup: it pairs OBST lines by the input XB
        except Exception:
            traceback.print_exc()
        try:
            set_smoke3d_scales(sim)
        except Exception:
            traceback.print_exc()                  # Smoke3D then stays in raw 0-254 bytes
        _sim_cache[key] = sim
    return _sim_cache[key]


def snap_obstructions_to_grid(sim) -> int:
    """Give every sub-obstruction the extent FDS actually used.

    FDS moves each obstruction face to the nearest grid line; the .smv OBST line keeps both the
    input XB and those grid indices. fdsreader 1.13.0 stores the input XB as SubObstruction.extent
    (and Obstruction.bounding_box is built from it), so off-grid obstructions are drawn up to half
    a cell away from where FDS put them and from their boundary data. On a large case: 73 of
    3168 sub-obstructions, up to 5 cm. The input extent is kept as `extent_input`. Returns the
    number of sub-obstructions moved.
    """
    from fdsreader.utils import Extent
    if getattr(sim, "_obst_snapped", False):
        return 0
    moved = 0
    seen = set()
    for o in sim.obstructions:
        for so in o._all_subobstructions:
            if id(so) in seen:
                continue
            seen.add(id(so))
            bi, m = so.bound_indices, so.mesh
            try:
                v = []
                for d in "xyz":
                    c = np.asarray(m.coordinates[d], float)
                    v += [float(c[bi[d][0]]), float(c[bi[d][1]])]
            except (IndexError, KeyError, TypeError, AttributeError):
                continue
            e = so.extent
            old = [e.x_start, e.x_end, e.y_start, e.y_end, e.z_start, e.z_end]
            if max(abs(a - b) for a, b in zip(old, v)) > 1e-6:
                so.extent_input = e
                so.extent = Extent(*v)
                moved += 1
    sim._obst_snapped = True
    sim._obst_snap_moved = moved
    return moved


def _smv_obst_blocks(smv_path: str) -> list[list[tuple]]:
    """Per mesh in .smv order, one (name, |ordinal|, (i1, i2, j1, j2, k1, k2), xb) per OBST line. The
    ordinal is the number of the &OBST input line (MULT copies share it; hole fragments carry it negated)."""
    blocks = []
    with open(smv_path, errors="replace") as f:
        lines = iter(f)
        for line in lines:
            if line.strip() != "OBST":
                continue
            n = int(next(lines).split()[0])
            heads = []
            for _ in range(n):
                head, _, name = next(lines).partition("!")
                v = head.split()
                ordinal = abs(int(float(v[6])))
                heads.append((name.strip() or str(ordinal), ordinal, tuple(round(float(x), 4) for x in v[:6])))
            block = []
            for name, ordinal, xb in heads:
                ijk = tuple(int(float(x)) for x in next(lines).split()[:6])
                block.append((name, ordinal, ijk, xb))
            blocks.append(block)
    return blocks


def regroup_obstructions(sim) -> bool:
    """One Obstruction per &OBST input line.

    fdsreader 1.13.0 takes a name repeated within a mesh for hole fragments, renames the copies
    NAME_from-hole-1, -2, … per mesh, and then joins obstructions of different meshes by that
    renamed ID. Separate &OBST lines that share a name (e.g. a wall built from many blocks
    called Wall_Strip) are therefore merged with unrelated blocks in other meshes. This regroups
    the sub-obstructions by (name, ordinal); a name used by several lines becomes "NAME #ordinal".
    Sub-obstruction objects, their order per mesh and their boundary data are left untouched.
    """
    import glob as _glob
    import os as _os
    from collections import Counter
    from fdsreader.bndf.obstruction import Obstruction
    from fdsreader.bndf.obstruction_collection import ObstructionCollection
    if getattr(sim, "_obst_regrouped", False):
        return True
    smv = _glob.glob(_os.path.join(sim.root_path, f"{sim.chid}.smv")) or _glob.glob(_os.path.join(sim.root_path, "*.smv"))
    blocks = _smv_obst_blocks(smv[0])
    meshes = list(sim.meshes)
    if len(blocks) != len(meshes):
        return False
    # fdsreader drops its per-mesh sub-obstruction lists after loading: pair each sub-obstruction
    # with its OBST line by grid indices and XB, both read from that line
    pool: dict = {}
    for o in sim.obstructions:
        for mid, lst in o._subobstructions.items():
            for so in lst:
                bi = so.bound_indices
                key = (mid, bi["x"][0], bi["x"][1], bi["y"][0], bi["y"][1], bi["z"][0], bi["z"][1],
                       tuple(round(float(v), 4) for v in (so.extent.x_start, so.extent.x_end, so.extent.y_start,
                                                         so.extent.y_end, so.extent.z_start, so.extent.z_end)))
                pool.setdefault(key, []).append(so)
    groups: dict = {}
    for mesh, block in zip(meshes, blocks):
        for name, ordinal, ijk, xb in block:
            cand = pool.get((mesh.id,) + ijk + (xb,))
            if not cand:
                return False
            groups.setdefault((name, ordinal), []).append((mesh, cand.pop(0)))
    if any(pool.values()):
        return False
    names = Counter(k[0] for k in groups)
    old_of = {id(so): o for o in sim.obstructions for lst in o._subobstructions.values() for so in lst}
    new = []
    for (name, ordinal), items in groups.items():
        old = old_of.get(id(items[0][1]))
        if old is None:
            return False
        ob = Obstruction(name if names[name] == 1 else f"{name} #{ordinal}", old.color_index, old.block_type,
                         old.texture_origin, getattr(old, "rgba", ()))
        for mesh, so in items:
            ob._subobstructions.setdefault(mesh.id, []).append(so)
        new.append(ob)
    sim.obstructions = ObstructionCollection(new)
    for mesh in meshes:
        mesh.obstructions = [ob for ob in new if mesh.id in ob._subobstructions]
    sim._obst_regrouped = True
    return True


# ── dark theme ──────────────────────────────────────────────────────────────
def _imshow(ax, data, **kw):
    """ax.imshow with cmap="auto": a zero-centred diverging map when the values cross zero
    (velocities, net fluxes), otherwise jet — the rule of fdsreader.explorer.data.color_limits."""
    if kw.get("cmap") == "auto":
        vmin, vmax = kw.get("vmin"), kw.get("vmax")
        if vmin is None or vmax is None:
            arr = np.asarray(np.ma.filled(np.ma.masked_invalid(data), np.nan), dtype=float)
            finite = arr[np.isfinite(arr)]
            lo, hi = (float(finite.min()), float(finite.max())) if finite.size else (0.0, 1.0)
            vmin = lo if vmin is None else vmin
            vmax = hi if vmax is None else vmax
        if vmin < 0 < vmax:
            bound = max(abs(vmin), abs(vmax)) or 1.0
            kw.update(cmap="RdBu_r", vmin=-bound, vmax=bound)
        else:
            kw["cmap"] = "jet"
    return ax.imshow(data, **kw)


def _apply_dark_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "#1a1a2e",
        "axes.facecolor": "#16213e",
        "axes.edgecolor": "#334466",
        "axes.labelcolor": "#d0d0e0",
        "text.color": "#d0d0e0",
        "xtick.color": "#8899aa",
        "ytick.color": "#8899aa",
        "grid.color": "#223355",
        "grid.alpha": 0.5,
        "legend.facecolor": "#16213e",
        "legend.edgecolor": "#445577",
        "legend.labelcolor": "#d0d0e0",
        "figure.figsize": (10, 7),
        "font.size": 11,
    })

def _apply_uniform_axes(ax, ext: list, xdir: str, ydir: str) -> None:
    """Force axes to real-world physical extents (metres) so all plots are uniform."""
    if ext and len(ext) >= 4:
        ax.set_xlim(ext[0], ext[1])
        ax.set_ylim(ext[2], ext[3])

    # Equal aspect: 1 metre in x == 1 metre in y visually
    ax.set_aspect('equal', adjustable='box')

    ax.set_xlabel(f'{xdir} (m)', fontsize=11)
    ax.set_ylabel(f'{ydir} (m)', fontsize=11)

    # Consistent tick formatting across all axes
    ax.tick_params(labelsize=9)
    # decimals follow the tick spacing (a fixed '%.1f' printed 0.35 and 0.40 both as 0.4 on small faces)
    ax.xaxis.set_major_formatter(plt.ScalarFormatter(useOffset=False))
    ax.yaxis.set_major_formatter(plt.ScalarFormatter(useOffset=False))


def _resolve_extent_and_dirs(ext_full: list, xdir: str, ydir: str) -> list:
    """
    Given the full extent list and two axis direction labels (e.g. 'x', 'z'),
    extract the correct [min, max, min, max] for the 2D plot.

    fdsreader extent format: [x_min, x_max, y_min, y_max, z_min, z_max]
    Plane XY (normal Z): ext2d = [x_min, x_max, y_min, y_max]
    Plane XZ (normal Y): ext2d = [x_min, x_max, z_min, z_max]
    Plane YZ (normal X): ext2d = [y_min, y_max, z_min, z_max]
    """
    axis_map = {'x': (0, 1), 'y': (2, 3), 'z': (4, 5)}
    if ext_full and len(ext_full) >= 6:
        d1 = xdir.lower()
        d2 = ydir.lower()
        i0, i1 = axis_map.get(d1, (0, 1))
        i2, i3 = axis_map.get(d2, (4, 5))
        return [ext_full[i0], ext_full[i1], ext_full[i2], ext_full[i3]]
    # Fallback: return ext as-is if already 4-element
    return ext_full if ext_full and len(ext_full) == 4 else []


# Orientation → axis directions for boundary plots
_ORIENT_DIRS = {
    1: ('y', 'z'), -1: ('y', 'z'),
    2: ('x', 'z'), -2: ('x', 'z'),
    3: ('x', 'y'), -3: ('x', 'y'),
}


def _pixel_extent(samples: list, img) -> list:
    """imshow extent that centres each pixel on its sample: samples = [first a, last a, first b, last b]
    of an image shaped (n_b, n_a). Passing the first/last samples directly stretches n values edge to
    edge and moves each node-based value up to half a cell."""
    a0, a1, b0, b1 = (float(v) for v in samples)
    nb, na = np.shape(img)[:2]
    ha = (a1 - a0) / (na - 1) / 2 if na > 1 else 0.0
    hb = (b1 - b0) / (nb - 1) / 2 if nb > 1 else 0.0
    return [a0 - ha, a1 + ha, b0 - hb, b1 + hb]


def _slice_extent(slc, ext2d: list, img) -> tuple[list, list]:
    """(imshow extent, axis limits) of a slice frame whose ext2d holds its first/last sample coordinates.
    Node-based data are clipped to the node range; cell-centred data fill it."""
    if not ext2d or len(ext2d) < 4:
        return ext2d, ext2d
    px = _pixel_extent(ext2d[:4], img)
    return px, (px if getattr(slc, "cell_centered", False) else ext2d)


def _face_extent(obst, quantity: str, orientation: int, fallback: list):
    """imshow extent of a boundary face from its patch coordinates (the face array may cover less
    than the obstruction's bounding box, e.g. where another obstruction hides part of it)."""
    try:
        ca, cb = _bndf_coords(obst, quantity, orientation)
        return _pixel_extent([ca[0], ca[-1], cb[0], cb[-1]], (len(cb), len(ca)))
    except Exception:
        return fallback or None


def _frame_count(n) -> int:
    """Animation / sequence frame count: at least 1, at most 1000 (frames repeat beyond the outputs anyway)."""
    try:
        n = int(n)
    except (TypeError, ValueError):
        raise ValueError(f"Number of frames must be a whole number, got {n!r}") from None
    if n < 1:
        raise ValueError("Number of frames must be at least 1")
    return min(n, 1000)


def _tidy_colorbars(fig) -> None:
    """Colour-bar ticks that do not collide: values below 1e-3 or above 1e5 (soot density 2e-4 kg/m3 printed
    as 0.000025, 0.000050, ... ran into each other) get a x10^n offset, and long bars at most 7 ticks."""
    from matplotlib.ticker import MaxNLocator, ScalarFormatter
    for ax in fig.axes:
        cb = getattr(ax, "_colorbar", None)
        if cb is None or not isinstance(cb.formatter, ScalarFormatter):
            continue
        try:
            lo, hi = float(np.nanmin(cb.vmin)), float(np.nanmax(cb.vmax))
        except (TypeError, ValueError):
            continue
        big = max(abs(lo), abs(hi))
        if 0 < big < 1e-3 or big >= 1e5:
            f = ScalarFormatter(useMathText=True)
            f.set_powerlimits((0, 0))
            cb.formatter = f
            cb.locator = MaxNLocator(nbins=6)
            cb.update_ticks()


# ── figure → base64 ────────────────────────────────────────────────────────
def fig_to_base64(fig: plt.Figure, dpi: int = 120) -> str:
    """Convert a matplotlib Figure to a data-URI base64 PNG string."""
    _tidy_colorbars(fig)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight",
                facecolor=fig.get_facecolor(), edgecolor="none")
    buf.seek(0)
    b64 = base64.b64encode(buf.read()).decode()
    plt.close(fig)
    return f"data:image/png;base64,{b64}"


def _fig_to_raw_bytes(fig: plt.Figure, dpi: int = 150) -> io.BytesIO:
    """Render figure to PNG bytes (high-res for download)."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight",
                facecolor=fig.get_facecolor(), edgecolor="none")
    buf.seek(0)
    plt.close(fig)
    return buf


# ── helpers ─────────────────────────────────────────────────────────────────
def _safe(val: Any, default: Any = None) -> Any:
    return val if val is not None and val != "" else default


_ORIENT_MAP = {
    -3: "Z\u2212 (bottom)", 3: "Z+ (top)",
    -2: "Y\u2212 (front)",  2: "Y+ (back)",
    -1: "X\u2212 (left)",   1: "X+ (right)",
}


def _orient_label(o: int) -> str:
    return _ORIENT_MAP.get(o, str(o))


# Plot colour cycle for multi-line charts
COLORS = ['#e94560', '#53d8fb', '#f5a623', '#7ed321',
          '#bd10e0', '#50e3c2', '#ff6b6b', '#c49cff',
          '#ffd93d', '#6bcb77', '#4d96ff', '#ff6b81']


def _series_colors(n: int) -> list:
    """COLORS for up to 12 lines; beyond that tab20 so no two neighbours share a colour."""
    if n <= len(COLORS):
        return COLORS
    cmap = plt.get_cmap("tab20")
    return [matplotlib.colors.to_hex(cmap(i % 20)) for i in range(n)]


def _time_mask(t: np.ndarray, time_range: Optional[list] = None) -> np.ndarray:
    """Samples inside [t0, t1]; either end may be None (open). Raises when nothing is left."""
    t = np.asarray(t, dtype=float)
    mask = np.ones(len(t), dtype=bool)
    if time_range and len(time_range) == 2:
        t0, t1 = time_range
        if t0 is not None:
            mask &= t >= float(t0)
        if t1 is not None:
            mask &= t <= float(t1)
        if len(t) and not mask.any():
            fmt = lambda v: "…" if v is None or abs(float(v)) >= 1e29 else f"{float(v):g}"
            raise ValueError(f"No samples between {fmt(t0)} and {fmt(t1)} s: the data covers "
                             f"{t[0]:g}–{t[-1]:g} s")
    return mask


def csv_units(sim: fdsreader.Simulation, suffix: str) -> dict:
    """Column → unit from the first (units) row of CHID_<suffix>.csv; fdsreader drops this row."""
    path = os.path.join(getattr(sim, "root_path", ""), f"{sim.chid}_{suffix}.csv")
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            units = [u.strip().strip('"') for u in fh.readline().split(",")]
            names = [c.strip().strip('"') for c in fh.readline().split(",")]
        return dict(zip(names, units))
    except OSError:
        return {}


def _plot_by_unit(series: list, title: str, show_grid: bool = True, xlabel: str = "Time (s)", side=None):
    """Line plot that never puts two units on one axis.

    *series* = [(label, t, y, unit, quantity)]. One unit → one axis labelled "quantity (unit)";
    several units → one panel per unit, sharing the time axis. *side(ax)* draws an extra
    panel to the right spanning all rows (line-device profiles).
    """
    groups: dict = {}
    for s in series:
        groups.setdefault(s[3] or "", []).append(s)
    n = len(groups)
    colors = _series_colors(len(series))
    many = len(series) > 8
    h = 6 if n == 1 else (3.2 if n <= 3 else 2.6) * n + 0.8
    if side is None:
        fig, axes = plt.subplots(n, 1, figsize=(13 if many else 12, h), sharex=True, squeeze=False)
    else:
        fig = plt.figure(figsize=(17, h))
        gs = fig.add_gridspec(n, 2, width_ratios=[2, 1], wspace=0.35 if many else 0.2)
        axes = np.empty((n, 1), dtype=object)
        for r in range(n):
            axes[r, 0] = fig.add_subplot(gs[r, 0], sharex=axes[0, 0] if r else None)
        side(fig.add_subplot(gs[:, 1]))
    k = 0
    for ax, (unit, items) in zip(axes[:, 0], groups.items()):
        status = unit == "status"               # CHID_ctrl.csv: -1 = false, +1 = true
        for label, t, y, _, _ in items:
            ax.plot(t, y, color=colors[k % len(colors)], lw=1.5, label=label,
                    marker="o" if len(t) <= 30 else None, ms=3, drawstyle="steps-post" if status else "default")
            k += 1
        if status:
            ax.set_yticks([-1, 1], ["F (−1)", "T (+1)"])
            ax.set_ylim(-1.3, 1.3)
        qs = list(dict.fromkeys(str(q) for *_, q in items if q))
        name = qs[0] if len(qs) == 1 else ("" if not qs else f"{qs[0]} + {len(qs) - 1} more")
        ylabel = f"{name} ({unit})" if name and unit else (name or unit or "value")
        ax.set_ylabel("\n".join(textwrap.wrap(ylabel, 26)) or ylabel, fontsize=10 if n > 2 else None)
        if len(items) > 40:                     # a 200-entry legend squeezes the plot to nothing
            ax.text(0.01, 0.98, f"{len(items)} series (legend hidden: filter by quantity or select fewer)",
                    transform=ax.transAxes, va="top", fontsize=9, color="#d0d0e0",
                    bbox=dict(facecolor="#16213e", edgecolor="#53d8fb", alpha=0.85))
        elif len(items) > 8:
            ax.legend(framealpha=0.7, fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0),
                      ncol=1 + len(items) // 20)
        else:
            ax.legend(framealpha=0.7, fontsize=9 if n > 1 else 10)
        if show_grid:
            ax.grid(True, alpha=0.3)
    for ax in axes[:-1, 0]:
        ax.tick_params(labelbottom=False)
    axes[-1, 0].set_xlabel(xlabel)
    axes[0, 0].set_title(title, fontsize=14, color="#e94560")
    return fig, axes[:, 0]


# ═════════════════════════════════════════════════════════════════════════════
#  DEVICE (DEVC) METADATA & RENDERING
# ═════════════════════════════════════════════════════════════════════════════

_device_index_cache: dict[int, dict] = {}


def device_index(sim: fdsreader.Simulation) -> dict:
    """Map device ID → Device, flattening line devices.

    fdsreader returns a line device (``&DEVC XB=..., POINTS=n``) as a list of
    Devices sharing one ID; each point is exposed here as ``ID[k]`` (k = 1..n).
    """
    key = id(sim)
    if key not in _device_index_cache:
        idx: dict = {}
        for dv in getattr(sim, "devices", None) or []:
            if isinstance(dv, list):
                for k, pt in enumerate(dv, start=1):
                    idx[f"{getattr(pt, 'id', 'LINE')}[{k}]"] = pt
            else:
                idx[getattr(dv, "id", "?")] = dv
        _device_index_cache[key] = idx
    return _device_index_cache[key]


def get_device(sim: fdsreader.Simulation, device_id: str):
    try:
        return device_index(sim)[device_id]
    except KeyError:
        raise ValueError(f'Device "{device_id}" not found') from None


def _require_devc_rows(sim: fdsreader.Simulation) -> None:
    devc_path = getattr(sim, "devc_path", None)
    if devc_path and not os.path.isfile(devc_path) and device_index(sim):
        raise ValueError(f"{os.path.basename(devc_path)} was not written: the run stopped before its first "
                         "device output (a set-up-only run, or T_END = 0)")
    t = getattr(device_index(sim).get("Time"), "data", None)
    if t is not None and np.size(t) == 0:
        raise ValueError(f"{sim.chid}_devc.csv has no data rows: the run ended before its first device output "
                         "(T_END / DT_DEVC)")


def get_device_metadata(sim: fdsreader.Simulation) -> list[dict]:
    """Return JSON-serialisable metadata for every device (line-device points included)."""
    result: list[dict] = []
    for did, dv in device_index(sim).items():
        if did == "Time":
            continue
        pos = getattr(dv, "position", None)
        data = getattr(dv, "data", None)
        has_data = data is not None and np.size(data) > 0
        result.append({
            "id": did,
            "quantity": getattr(dv, "quantity_name", str(getattr(dv, "quantity", ""))),
            "unit": getattr(dv, "unit", ""),
            "position": [float(v) for v in pos] if pos is not None else [],
            "n_points": int(np.size(data)) if has_data else 0,
            "line": bool(has_data and np.ndim(data) == 0),
            # Control devices (e.g. QUANTITY='TIME' with SETPOINT) are not written to CHID_devc.csv
            "has_data": bool(has_data),
        })
    return result


def render_devices(
    sim: fdsreader.Simulation,
    device_ids: list[str],
    time_range: Optional[list[float]] = None,
    show_grid: bool = True,
) -> dict:
    """Plot selected device time-series → { image_b64 }.

    Points of line devices (``POINTS=``, written to CHID_line.csv) hold one
    end-of-run value each; when only such points are selected they are drawn
    as profiles instead.
    """
    device_ids = [d for d in device_ids if d != "Time"]
    if not device_ids:
        raise ValueError("Select at least one device")
    no_data, line_ids, ts_ids = [], [], []
    for d in device_ids:
        data = getattr(get_device(sim, d), "data", None)
        if data is None or np.size(data) == 0:
            no_data.append(d)
        elif np.ndim(data) == 0:
            line_ids.append(d)
        else:
            ts_ids.append(d)
    if not line_ids and not ts_ids:
        _require_devc_rows(sim)
        raise ValueError("No output data for " + ", ".join(no_data[:5]) +
                         " — control devices (e.g. QUANTITY='TIME' with a SETPOINT) are not written to CHID_devc.csv")
    if not ts_ids:
        return render_line_profiles(sim, line_ids, show_grid)
    _apply_dark_style()
    time = np.asarray(device_index(sim)["Time"].data, dtype=float)
    mask = _time_mask(time, time_range)
    series = _device_series(sim, ts_ids, time, mask)
    title = f"Devices ({sim.chid}_devc.csv)"
    if no_data:
        title += f"  —  no data: {', '.join(no_data[:3])}{'…' if len(no_data) > 3 else ''}"
    # Mixed selection: time-series on the left, end-of-run line profiles on the right
    side = (lambda ax: _draw_line_profiles(ax, sim, line_ids, show_grid)) if line_ids else None
    fig, _ = _plot_by_unit(series, title, show_grid, side=side)
    return {"image_b64": fig_to_base64(fig)}


def _device_series(sim, ids, time, mask) -> list:
    """[(label, t, y, unit, quantity)] for time-series devices; rejects line points and empty devices."""
    out, line, empty = [], [], []
    for did in ids:
        dv = get_device(sim, did)
        data = getattr(dv, "data", None)
        if data is None or np.size(data) == 0:
            empty.append(did)
        elif np.ndim(data) != 1 or len(data) != len(time):
            line.append(did)
        else:
            out.append((did, time[mask], np.asarray(data, dtype=float)[mask],
                        str(getattr(dv, "unit", "") or "").strip(), str(getattr(dv, "quantity_name", "") or "")))
    names = lambda v: ", ".join(v[:5]) + ("…" if len(v) > 5 else "")
    if line:
        raise ValueError(f"{names(line)}: line-device points hold one end-of-run value, not a time series "
                         "(plot them on their own as a profile)")
    if empty:
        raise ValueError(f"{names(empty)}: not written to {sim.chid}_devc.csv (control devices, e.g. "
                         "QUANTITY='TIME' with a SETPOINT; see Activation events)")
    return out


def render_line_profiles(sim: fdsreader.Simulation, device_ids: list[str], show_grid: bool = True) -> dict:
    """Plot line-device points as profiles (value vs position along the line)."""
    _apply_dark_style()
    fig, ax = plt.subplots(figsize=(10, 7))
    pad = _draw_line_profiles(ax, sim, device_ids, show_grid)
    ax.set_title(f"Line device profiles (end of run, {sim.chid}_line.csv)", fontsize=14, color="#e94560", pad=pad)
    return {"image_b64": fig_to_base64(fig)}


def _draw_line_profiles(ax, sim: fdsreader.Simulation, device_ids: list[str], show_grid: bool = True) -> float:
    groups: dict[str, list] = {}
    for did in device_ids:
        base = did.split("[")[0]
        groups.setdefault(base, []).append(get_device(sim, did))
    lines = []
    for base, pts in groups.items():
        pos = np.array([p.position for p in pts], dtype=float)
        vals = np.array([float(p.data) for p in pts])
        axis = int(np.argmax(np.ptp(pos, axis=0))) if len(pts) > 1 else 2
        order = np.argsort(pos[:, axis])
        unit = str(getattr(pts[0], "unit", "") or "").strip(" ,")
        lines.append((base, axis, pos[order, axis], vals[order], unit, str(pts[0].quantity_name)))
    vertical = all(a == 2 for _, a, *_ in lines)
    units = list(dict.fromkeys(u for *_, u, _ in lines))
    # Values in a second unit (e.g. velocity next to temperature) get their own axis; never one shared scale
    twin = (ax.twiny() if vertical else ax.twinx()) if len(units) > 1 else None
    axes_labels: dict = {}
    for i, (base, axis, coord, vals, unit, qty) in enumerate(lines):
        a = ax if unit == units[0] else twin
        style = "o-" if a is ax else "s--"
        lbl = base if vertical else f"{base} (along {'xyz'[axis]})"
        if a is twin:
            lbl += f" [{unit}]"
        if vertical:
            a.plot(vals, coord, style, color=COLORS[i % len(COLORS)], lw=1.5, ms=4, label=lbl)
        else:
            a.plot(coord, vals, style, color=COLORS[i % len(COLORS)], lw=1.5, ms=4, label=lbl)
        axes_labels.setdefault(id(a), []).append(f"{qty} ({unit})" if unit else qty)
    for a in (ax, twin):
        if a is None:
            continue
        names = list(dict.fromkeys(axes_labels.get(id(a), [])))
        text = names[0] if len(names) == 1 else "; ".join(names)
        (a.set_xlabel if vertical else a.set_ylabel)(text)
    if vertical:
        ax.set_ylabel("z (m)")
    else:
        ax.set_xlabel("Position along line (m)")
    handles, labels = ax.get_legend_handles_labels()
    if twin is not None:
        h2, l2 = twin.get_legend_handles_labels()
        handles, labels = handles + h2, labels + l2
    ax.legend(handles, labels, framealpha=0.7)
    if show_grid:
        ax.grid(True, alpha=0.3)
    ax.set_title("Line devices (end of run)", fontsize=12, color="#e94560", pad=30 if twin is not None and vertical else 6)
    return 30 if twin is not None and vertical else 6


def render_device_comparison(
    sim: fdsreader.Simulation,
    device_ids_left: list[str],
    device_ids_right: list[str],
    time_range: Optional[list[float]] = None,
) -> dict:
    """Dual-axis plot: left-axis devices vs right-axis devices → { image_b64 }."""
    if not device_ids_left or not device_ids_right:
        raise ValueError("Select devices for both the left and the right axis")
    _apply_dark_style()
    time = np.asarray(device_index(sim)["Time"].data, dtype=float)
    mask = _time_mask(time, time_range)
    left = _device_series(sim, device_ids_left, time, mask)
    right = _device_series(sim, device_ids_right, time, mask)
    colors = _series_colors(len(left) + len(right))

    fig, ax1 = plt.subplots(figsize=(12, 6))
    ax2 = ax1.twinx()

    def axis_label(items):
        lbl = list(dict.fromkeys(f"{q} ({u})" if u else q for _, _, _, u, q in items))
        return lbl[0] if len(lbl) == 1 else "; ".join(lbl[:2]) + ("…" if len(lbl) > 2 else "")

    for i, (did, t, y, u, _) in enumerate(left):
        ax1.plot(t, y, label=f"{did} [{u}]" if u else did, color=colors[i % len(colors)], lw=1.5)
    for i, (did, t, y, u, _) in enumerate(right):
        ax2.plot(t, y, label=f"{did} [{u}]  (right)" if u else f"{did}  (right)",
                 color=colors[(i + len(left)) % len(colors)], lw=1.5, linestyle="--")

    c_l, c_r = colors[0], colors[len(left) % len(colors)]
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel(axis_label(left), color=c_l)
    ax2.set_ylabel(axis_label(right), color=c_r)
    ax1.tick_params(axis="y", labelcolor=c_l)
    ax2.tick_params(axis="y", labelcolor=c_r)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, framealpha=0.7, loc="upper left",
               **({"bbox_to_anchor": (1.08, 1.0), "fontsize": 8} if len(labels1 + labels2) > 8 else {}))
    ax1.grid(True, alpha=0.3)
    ax1.set_title("Device comparison: solid = left axis, dashed = right axis", fontsize=14, color="#e94560")
    return {"image_b64": fig_to_base64(fig)}


# ═════════════════════════════════════════════════════════════════════════════
#  HRR METADATA & RENDERING
# ═════════════════════════════════════════════════════════════════════════════

def get_hrr_metadata(sim: fdsreader.Simulation) -> dict:
    """Return HRR column names + time range."""
    hrr = getattr(sim, "hrr", None)
    if not hrr:
        return {"columns": [], "t_start": 0, "t_end": 0, "n_points": 0}
    cols = list(hrr.keys())
    time = hrr.get("Time", np.array([]))
    units = csv_units(sim, "hrr")
    return {
        "columns": cols,
        "units": {c: units.get(c, "") for c in cols},
        "t_start": float(time[0]) if len(time) > 0 else 0.0,
        "t_end": float(time[-1]) if len(time) > 0 else 0.0,
        "n_points": len(time),
    }


def render_hrr(
    sim: fdsreader.Simulation,
    columns: list[str],
    time_range: Optional[list[float]] = None,
    show_grid: bool = True,
) -> dict:
    """Plot selected HRR columns → { image_b64 }."""
    hrr = getattr(sim, "hrr", None)
    if not hrr or "Time" not in hrr:
        raise ValueError(f"{sim.chid}_hrr.csv was not written by this run")
    return _render_csv_columns(sim, hrr, "hrr", columns, time_range, show_grid,
                               f"Energy budget ({sim.chid}_hrr.csv)")


def _render_csv_columns(sim, table: dict, suffix: str, columns: list, time_range, show_grid: bool, title: str) -> dict:
    """Plot columns of a CHID_<suffix>.csv table, one panel per unit (kW and kg/s never share an axis)."""
    time = np.asarray(table["Time"], dtype=float)
    mask = _time_mask(time, time_range)
    units = csv_units(sim, suffix)
    series = [(c, time[mask], np.asarray(table[c], dtype=float)[mask], units.get(c, ""), "")
              for c in columns if c != "Time" and c in table]
    if not series:
        raise ValueError(f"No valid columns of {sim.chid}_{suffix}.csv selected")
    _apply_dark_style()
    fig, _ = _plot_by_unit(series, title, show_grid)
    return {"image_b64": fig_to_base64(fig)}


# ═════════════════════════════════════════════════════════════════════════════
#  SLICE METADATA
# ═════════════════════════════════════════════════════════════════════════════

def get_slice_metadata(sim: fdsreader.Simulation) -> list[dict]:
    """Return JSON-serialisable metadata for every slice."""
    result: list[dict] = []
    for idx, slc in enumerate(sim.slices or []):
        sid = getattr(slc, "id", "") or ""
        q_name = slc.quantity.name if hasattr(slc.quantity, "name") else str(slc.quantity)
        q_unit = slc.quantity.unit if hasattr(slc.quantity, "unit") else ""

        # per-mesh sub-slice info
        meshes_info: list[dict] = []
        for mi in range(len(slc)):
            try:
                ss = slc[mi]
                meshes_info.append({
                    "mesh_index": mi,
                    "shape": list(ss.data.shape[1:]) if hasattr(ss, "data") else [],
                    "extent": ss.extent.as_list() if hasattr(ss, "extent") and hasattr(ss.extent, "as_list") else [],
                })
            except Exception:
                meshes_info.append({"mesh_index": mi, "shape": [], "extent": []})

        times = slc.times if hasattr(slc, "times") else np.array([])
        position = None                     # the plane FDS actually wrote (PBX=1.55 cell-centred → 1.5625)
        ax = {1: "x", 2: "y", 3: "z"}.get(int(getattr(slc, "orientation", 0) or 0))
        if ax:
            try:
                position = round(float(getattr(slc.extent, f"{ax}_start")), 4)
            except Exception:
                position = None
        result.append({
            "index": idx,
            "id": sid,
            "type": getattr(slc, "type", "?"),
            "quantity": q_name,
            "unit": q_unit,
            "orientation": getattr(slc, "orientation", 0),
            "cell_centered": getattr(slc, "cell_centered", False),
            "extent": slc.extent.as_list() if hasattr(slc.extent, "as_list") else [],
            "extent_dirs": list(getattr(slc, "extent_dirs", [])),
            "normal": ax,
            "position": position,
            "n_timesteps": len(times),
            "t_start": float(times[0]) if len(times) > 0 else 0.0,
            "t_end": float(times[-1]) if len(times) > 0 else 0.0,
            "times": [round(float(t), 3) for t in times],
            "n_meshes": len(slc),
            "meshes": meshes_info,
            "agl": slice_agl(sim, slc),
        })
    return result


# ── Terrain-following slices (&SLCF AGL_SLICE) ──
# FDS writes these as SLCT entries whose k bounds are only a placeholder; the values sit AGL metres above the
# terrain, which FDS writes per mesh to CHID_<mesh>.ter (dump.f90: ZS_MIN-1; IBP1,JBP1; XPLT; YPLT; Z(I,J) at nodes).
_smv_terrain_cache: dict = {}


def _smv_terrain(sim) -> dict:
    smv = getattr(sim, "smv_file_path", "")
    try:
        key = (smv, os.path.getmtime(smv))
    except OSError:
        return {"agl": {}, "ter": []}
    hit = _smv_terrain_cache.get(key)
    if hit is None:
        agl, ter = {}, []
        with open(smv, errors="replace") as f:
            lines = f.read().splitlines()
        for i, line in enumerate(lines[:-1]):
            tok = line.split()
            if not tok:
                continue
            if tok[0] == "SLCT" and len(tok) > 2:
                try:
                    agl[os.path.basename(lines[i + 1].strip()).lower()] = float(tok[2])
                except ValueError:
                    pass
            elif tok[0] == "TERRAIN":
                ter.append(os.path.join(os.path.dirname(smv), os.path.basename(lines[i + 1].strip())))
        hit = _smv_terrain_cache[key] = {"agl": agl, "ter": ter, "grids": None}
    return hit


def slice_agl(sim, slc) -> Optional[float]:
    """Height above terrain of an AGL_SLICE slice, or None for an ordinary planar slice."""
    agl = _smv_terrain(sim)["agl"]
    if not agl:
        return None
    for sub in getattr(slc, "_subslices", {}).values():
        v = agl.get(os.path.basename(str(getattr(sub, "filename", ""))).lower())
        if v is not None:
            return v
    return None


def _read_ter(path: str):
    def rec(f):
        n = int(np.fromfile(f, np.int32, 1)[0])
        b = f.read(n)
        f.read(4)
        return b
    with open(path, "rb") as f:
        zfloor = float(np.frombuffer(rec(f), np.float32)[0])
        ib, jb = (int(v) for v in np.frombuffer(rec(f), np.int32)[:2])
        x = np.frombuffer(rec(f), np.float32).astype(float)
        y = np.frombuffer(rec(f), np.float32).astype(float)
        z = np.frombuffer(rec(f), np.float32).astype(float).reshape(ib, jb)
    z[z < zfloor] = np.nan       # FDS marks nodes whose terrain is outside this mesh with ZS_MIN-2
    return x, y, z


def terrain_height(sim, xs, ys) -> Optional[np.ndarray]:
    """Terrain elevation (len(xs), len(ys)) from the CHID_<mesh>.ter files, bilinear within each mesh;
    NaN where no mesh holds terrain. None when the case wrote no terrain files."""
    T = _smv_terrain(sim)
    if T["grids"] is None:
        grids = []
        for p in T["ter"]:
            try:
                grids.append(_read_ter(p))
            except (OSError, ValueError, IndexError):
                continue
        T["grids"] = grids
    if not T["grids"]:
        return None
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    out = np.full((len(xs), len(ys)), np.nan)
    for gx, gy, gz in T["grids"]:
        ix = np.where((xs >= gx[0] - 1e-3) & (xs <= gx[-1] + 1e-3))[0]
        iy = np.where((ys >= gy[0] - 1e-3) & (ys <= gy[-1] + 1e-3))[0]
        if not len(ix) or not len(iy):
            continue
        fx = np.interp(xs[ix], gx, np.arange(len(gx)))
        fy = np.interp(ys[iy], gy, np.arange(len(gy)))
        i0 = np.minimum(fx.astype(int), len(gx) - 2); wx = (fx - i0)[:, None]
        j0 = np.minimum(fy.astype(int), len(gy) - 2); wy = (fy - j0)[None, :]
        I, J = i0[:, None], j0[None, :]
        z = (gz[I, J] * (1 - wx) * (1 - wy) + gz[I + 1, J] * wx * (1 - wy)
             + gz[I, J + 1] * (1 - wx) * wy + gz[I + 1, J + 1] * wx * wy)
        blk = out[np.ix_(ix, iy)]
        out[np.ix_(ix, iy)] = np.where(np.isnan(blk), z, blk)
    return out


def agl_heights(sim, slc, ca, cb) -> Optional[np.ndarray]:
    """z of an AGL slice's (x, y) grid points: terrain + AGL, or None for a planar slice."""
    agl = slice_agl(sim, slc)
    if agl is None:
        return None
    ca, cb = np.asarray(ca, float), np.asarray(cb, float)
    z = terrain_height(sim, ca, cb)
    if z is None:
        return None
    # highest terrain within half a sample spacing: on a stepped (OBST) terrain a sheet interpolated between
    # nodes dipped under the higher block's edge wherever a step exceeds the AGL, striping the slice with
    # terrain; FDS stores the slice a cell layer above each terrain column, so it never cuts the terrain
    ha = float(np.median(np.diff(ca))) / 2 if len(ca) > 1 else 0.0
    hb = float(np.median(np.diff(cb))) / 2 if len(cb) > 1 else 0.0
    for sa in (-ha, 0.0, ha):
        for sb in (-hb, 0.0, hb):
            if sa or sb:
                zn = terrain_height(sim, ca + sa, cb + sb)
                z = np.fmax(z, zn)
    # OBST terrain: FDS puts the slice AGL above the highest upward solid face of each cell column (init.f90,
    # IOR=3 wall cells) and averages the 4 columns round a node (dump.f90): the .ter heights left 7.5 % of
    # the nodes of an OBST-terrain case up to 20 m under a block top. Highest obstruction top touching each node
    # (blocks on another grid than the slice's: within half a node spacing, so a block edge lying between two
    # nodes does not poke through the sheet between them)
    z = np.fmax(z, _obst_top_grid(sim, ca, cb, ha + 1e-3, hb + 1e-3))
    return z + agl


def _obst_top_grid(sim, ca, cb, tol_a: float = 1e-3, tol_b: float = 1e-3) -> np.ndarray:
    """Highest obstruction top whose x-y box is within (tol_a, tol_b) of each (ca, cb) node; NaN where none."""
    key = ("obsttop", id(sim), len(ca), float(ca[0]), float(ca[-1]), len(cb), float(cb[0]), float(cb[-1]), tol_a, tol_b)
    if key in _global_cache:
        return _global_cache[key]
    top = np.full((len(ca), len(cb)), np.nan)
    for o in getattr(sim, "obstructions", []) or []:
        try:
            bb = o.bounding_box
            x0, x1, y0, y1, zt = bb.x_start, bb.x_end, bb.y_start, bb.y_end, bb.z_end
        except Exception:
            continue
        i0, i1 = np.searchsorted(ca, x0 - tol_a), np.searchsorted(ca, x1 + tol_a, side="right")
        j0, j1 = np.searchsorted(cb, y0 - tol_b), np.searchsorted(cb, y1 + tol_b, side="right")
        if i1 > i0 and j1 > j0:
            blk = top[i0:i1, j0:j1]
            top[i0:i1, j0:j1] = np.fmax(blk, zt)
    _cache_put(key, top)
    return top


# ═════════════════════════════════════════════════════════════════════════════
#  SLICE DATA ACCESS
# ═════════════════════════════════════════════════════════════════════════════

def _resolve_slice(sim: fdsreader.Simulation, slice_id: int | str) -> Any:
    """Resolve a slice by integer index or string ID."""
    slc = None
    if isinstance(slice_id, str):
        slc = next((s for s in sim.slices if str(getattr(s, "id", "")) == slice_id), None)
        if slc is None and not slice_id.isdigit():
            raise ValueError(f'Slice ID "{slice_id}" not found')
    if slc is None:
        idx = int(slice_id)
        n = len(sim.slices or [])
        if not n:
            raise ValueError("This case has no slice output (no &SLCF lines in the input)")
        if not 0 <= idx < n:
            raise ValueError(f"Slice {slice_id} not found (this case has {n} slices, 0-{n - 1})")
        slc = sim.slices[idx]
    if getattr(slc, "times", None) is not None and not len(slc.times):
        raise ValueError(f"Slice {slice_id} ({_qlabel(slc)}) has no output frames: the run ended before its first "
                         "slice output (T_END / DT_SLCF)")
    return slc


def _qlabel(obj) -> str:
    q = getattr(obj, "quantity", None)
    return str(getattr(q, "name", None) or q or "?")


# ── global slice assembly that also handles stretched meshes ────────────────
# fdsreader's Slice.to_global takes coordinates[1] - coordinates[0] as the spacing of every
# mesh, so a mesh with a stretched grid (TRNX/TRNZ, e.g. refined around a façade cavity)
# cannot be placed and to_global raises. slice_to_global keeps fdsreader's result whenever all
# meshes are uniform and otherwise interpolates each mesh linearly onto one uniform grid with
# the finest spacing found (grid nodes that coincide are copied exactly).

_global_cache: dict = {}
# merged arrays can be GBs (a 14-mesh Smoke3D run: 623 x 157 x 157 x 70 float32 = 4 GB); keep the cache bounded
_GLOBAL_CACHE_BYTES = int(__import__("os").environ.get("FDSVIEWER_GLOBAL_CACHE_MB", "2048")) * 2 ** 20


def _nbytes(v) -> int:
    if isinstance(v, np.ndarray):
        return v.nbytes
    if isinstance(v, (tuple, list)):
        return sum(_nbytes(x) for x in v)
    if isinstance(v, dict):
        return sum(_nbytes(x) for x in v.values())
    return 0


def _cache_put(key, value) -> None:
    """Store in _global_cache unless larger than the budget; evict oldest entries beyond 7 or the budget."""
    if _nbytes(value) > _GLOBAL_CACHE_BYTES:
        return
    _global_cache[key] = value
    while len(_global_cache) > 7 or (len(_global_cache) > 1 and
                                     sum(_nbytes(v) for v in _global_cache.values()) > _GLOBAL_CACHE_BYTES):
        _global_cache.pop(next(iter(_global_cache)))


def _is_uniform(c) -> bool:
    d = np.diff(np.asarray(c, float))
    return d.size == 0 or float(d.max() - d.min()) <= 1e-6 * max(1.0, float(abs(d).max()))


def _one_uniform_grid(meshes, dirs) -> bool:
    """Every mesh uniform AND all meshes the same cell size: fdsreader's to_global needs both. With mixed
    resolutions (12.5 mm box meshes inside 25 mm room meshes) it silently returned only the meshes
    matching the first one's cell size."""
    for d in dirs:
        steps = []
        for m in meshes:
            c = np.asarray(m.coordinates[d], float)
            if not _is_uniform(c):
                return False
            if len(c) > 1:
                steps.append(float(c[1] - c[0]))
        if steps and max(steps) - min(steps) > 1e-4 * max(steps):
            return False
    return True


def _interp_axis(data: np.ndarray, axis: int, src, dst, nearest: bool = False) -> np.ndarray:
    """Linear interpolation of `data` along `axis` from coordinates src to dst (both increasing).
    nearest=True: the value of the cell holding each dst point (cell-centred data is constant per cell)."""
    src = np.asarray(src, float)
    dst = np.asarray(dst, float)
    if len(src) == 1:
        return np.repeat(data, len(dst), axis=axis)
    if nearest:
        return np.take(data, np.searchsorted((src[:-1] + src[1:]) / 2, dst), axis=axis)
    hi = np.clip(np.searchsorted(src, dst), 1, len(src) - 1)
    lo = hi - 1
    w = (dst - src[lo]) / (src[hi] - src[lo])
    shape = [1] * data.ndim
    shape[axis] = len(dst)
    w = np.clip(w, 0.0, 1.0)
    w = np.where(w < 1e-3, 0.0, np.where(w > 1 - 1e-3, 1.0, w))           # coincident nodes: copy
    if np.all((w == 0.0) | (w == 1.0)):     # grids line up (uniform meshes): a plain copy, no NaN * 0
        return np.take(data, np.where(w == 1.0, hi, lo), axis=axis)
    w = w.reshape(shape)
    return np.take(data, lo, axis=axis) * (1 - w) + np.take(data, hi, axis=axis) * w


def slice_to_global(slc, masked: bool = False, fill: float = np.nan, return_coordinates: bool = False):
    """Slice.to_global that also works for stretched / mixed-resolution meshes (see above)."""
    key = (id(slc), bool(masked), return_coordinates)
    if key in _global_cache:
        return _global_cache[key]
    subs = list(slc.subslices)
    dirs = list(getattr(slc, "extent_dirs", ())) or ["x", "y", "z"]
    uniform = _one_uniform_grid([ss.mesh for ss in subs], dirs)
    result = None
    if uniform:
        try:
            r = slc.to_global(masked=masked, fill=fill, return_coordinates=return_coordinates)
            if return_coordinates:
                data, coords = r
                if isinstance(data, tuple):
                    data, coords = data[0], coords[0]
                data = np.asarray(data, float)
                if getattr(slc, "cell_centered", False):
                    # to_global returns linspace(first node, last node, n cells) for cell-centred data,
                    # up to half a cell off; the values sit at the cell centres
                    coords = dict(coords)
                    for k, d in enumerate(dirs):
                        n = data.shape[k + 1]
                        c = np.asarray(coords[d], float)
                        if n > 1 and len(c) == n:
                            coords[d] = c[0] + (np.arange(n) + 0.5) * (c[-1] - c[0]) / n
                result = (data, coords)
            else:
                result = np.asarray(r[0] if isinstance(r, tuple) else r, float)
        except Exception:
            result = None                           # fall through to the general assembly
    if result is None:
        result = _assemble_slice(slc, subs, dirs, masked, fill, return_coordinates)
    _cache_put(key, result)
    return result


def slice3d_cut(slc, axis: str, value: Optional[float] = None) -> tuple:
    """Plane `axis` = value of a 3-D slice (&SLCF XB= over a volume) for every output time →
    (data (n_t, na, nb) float32, coord_a, coord_b, dir_a, dir_b, position). Each mesh contributes its own plane
    nearest the position and only those 2-D pieces are merged (the whole merged 4-D slice of a large run is GBs).
    value None = middle of the slice."""
    axis = (axis or "z").lower()
    if axis not in "xyz":
        raise ValueError(f"cut axis must be x, y or z, not {axis!r}")
    k = "xyz".index(axis)
    dirs = [d for d in "xyz" if d != axis]
    cc = bool(getattr(slc, "cell_centered", False))
    subs = []
    for ss in slc.subslices:
        shape = tuple(int(n) for n in np.shape(ss.data)[1:])
        if len(shape) != 3:
            raise ValueError("Not a 3-D slice")
        c = ss.get_coordinates()
        cs = []
        for j, d in enumerate("xyz"):
            cj = np.asarray(c[d], float)
            if len(cj) != shape[j]:                        # e.g. cell-centred without ghost cells
                e = ss.extent
                cj = np.linspace(getattr(e, f"{d}_start"), getattr(e, f"{d}_end"), shape[j])
            cs.append(cj)
        subs.append((ss, cs))
    if not subs:
        raise ValueError("This slice has no data")
    lo = min(cs[k][0] for _, cs in subs)
    hi = max(cs[k][-1] for _, cs in subs)
    target = (lo + hi) / 2 if value is None else min(max(float(value), lo), hi)
    # the position: the plane nearest the target among the meshes that span it (the finest one wins ties)
    cand = []
    for _, cs in subs:
        ck = cs[k]
        h = (ck[1] - ck[0]) / 2 if len(ck) > 1 else 0.0
        if ck[0] - h - 1e-9 <= target <= ck[-1] + h + 1e-9:
            j = int(np.abs(ck - target).argmin())
            cand.append((abs(ck[j] - target), h, float(ck[j])))
    pos = min(cand)[2] if cand else float(target)
    pieces = []
    for ss, cs in subs:
        ck = cs[k]
        h = (ck[1] - ck[0]) / 2 if len(ck) > 1 else 0.0
        j = int(np.abs(ck - pos).argmin())
        if abs(ck[j] - pos) > h + 1e-6 + 1e-3 * h:         # this mesh does not reach the plane
            continue
        data = np.take(np.asarray(ss.data), j, axis=k + 1).astype(np.float32)   # (n_t, a, b)
        pcs = [cs["xyz".index(d)] for d in dirs]
        bounds = None
        if cc:
            bounds = [(c[0] - (c[1] - c[0]) / 2, c[-1] + (c[-1] - c[-2]) / 2) if len(c) > 1 else (c[0], c[0])
                      for c in pcs]
        pieces.append((data, pcs, None, bounds))
    if not pieces:
        raise ValueError(f"No mesh of this slice reaches {axis} = {pos:.3f} m")
    n_t = min(p[0].shape[0] for p in pieces)
    pieces = [(p[0][:n_t],) + p[1:] for p in pieces]
    grid, gc = _assemble_pieces(pieces, 2, dtype=np.float32)
    return grid, gc[0], gc[1], dirs[0], dirs[1], float(pos)


def slice3d_range(slc) -> tuple:
    """(min, max) over the whole 3-D slice and run, so a moving cut keeps one colour scale."""
    lo, hi = np.inf, -np.inf
    for ss in slc.subslices:
        d = np.asarray(ss.data, dtype=np.float32)
        f = d[np.isfinite(d)]
        if f.size:
            lo, hi = min(lo, float(f.min())), max(hi, float(f.max()))
    return (lo, hi) if lo <= hi else (0.0, 1.0)


# ── vector slices: the U/V/W-VELOCITY files FDS writes beside a 2-D &SLCF with VECTOR=T ──
# fdsreader folds them into SubSlice.vector_data, which loads every frame of every component of every mesh;
# here one frame is read at a time through a memory map of the .sf records and merged over the meshes with the
# same assembly as the scalar slices (_assemble_pieces: mixed resolution, cell-centred bounds).

def _sf_frames(path: str, offset: int, n: int):
    """Memory map of a slice file's frames after the header: records (time) and (n floats)."""
    rec = np.dtype([("m0", "<i4"), ("t", "<f4"), ("m1", "<i4"), ("m2", "<i4"), ("v", "<f4", (n,)), ("m3", "<i4")])
    nt = (os.path.getsize(path) - offset) // rec.itemsize
    return np.memmap(path, dtype=rec, mode="r", offset=offset, shape=(nt,)) if nt > 0 else None


def slice_vector_info(slc) -> Optional[dict]:
    """The vector components of a 2-D slice ('u', 'v', 'w' that every mesh has; the two in-plane ones are
    required) and per mesh where to read them. None when the slice was not written with VECTOR=T."""
    dirs = list(getattr(slc, "extent_dirs", ()) or ())
    subs = list(slc.subslices)
    if len(dirs) != 2 or not subs:
        return None
    keys = [k for k in "uvw" if all(k in (getattr(ss, "vector_filenames", None) or {}) for ss in subs)]
    if not all({"x": "u", "y": "v", "z": "w"}[d] in keys for d in dirs):
        return None
    cc = bool(getattr(slc, "cell_centered", False))
    parts = []
    for ss in subs:
        shape = tuple(int(v) for v in ss.dimension.shape(cell_centered=False))   # as written (2-D)
        n = int(np.prod(shape))
        c = ss.get_coordinates()
        cs = []
        for k, d in enumerate(dirs):
            ck = np.asarray(c[d], float)
            want = int(ss.shape[k])                         # without the ghost row of cell-centred data
            if len(ck) != want:
                e = ss.extent
                ck = np.linspace(getattr(e, f"{d}_start"), getattr(e, f"{d}_end"), want)
            cs.append(ck)
        bounds = ([(c_[0] - (c_[1] - c_[0]) / 2, c_[-1] + (c_[-1] - c_[-2]) / 2) if len(c_) > 1 else (c_[0], c_[0])
                   for c_ in cs] if cc else None)
        files = {k: os.path.join(slc._root_path, ss.vector_filenames[k]) for k in keys}
        parts.append({"shape": shape, "n": n, "offset": int(ss._offset), "cs": cs, "bounds": bounds, "files": files})
    return {"keys": keys, "dirs": dirs, "cc": cc, "parts": parts, "times": np.asarray(slc.times, float)}


def _vec_plane(part: dict, key: str, it: int, cc: bool) -> np.ndarray:
    mm = _sf_frames(part["files"][key], part["offset"], part["n"])
    if mm is None or it >= len(mm):
        return np.full([len(c) for c in part["cs"]], np.nan, np.float32)
    full = np.asarray(mm[it]["v"]).reshape(part["shape"], order="F")
    if cc:                                             # ghost points on every axis, as SubSlice._load_data
        full = full[(slice(1, None),) * full.ndim]
    return full.reshape([len(c) for c in part["cs"]]).astype(np.float32)


def slice_vector_frame(info: dict, it: int) -> tuple:
    """({component: (na, nb) float32}, coord_a, coord_b) of output frame `it`, merged over the meshes."""
    out, gc = {}, None
    for k in info["keys"]:
        pieces = [(_vec_plane(p, k, it, info["cc"])[None], p["cs"], None, p["bounds"]) for p in info["parts"]]
        grid, gc = _assemble_pieces(pieces, 2, np.nan, dtype=np.float32)
        out[k] = grid[0]
    return out, np.asarray(gc[0], float), np.asarray(gc[1], float)


def slice_vector_speed_max(info: dict) -> float:
    """Largest speed over every frame and mesh (streamed one frame at a time)."""
    best = 0.0
    for p in info["parts"]:
        mms = {k: _sf_frames(p["files"][k], p["offset"], p["n"]) for k in info["keys"]}
        nt = min((len(m) for m in mms.values() if m is not None), default=0)
        for it in range(nt):
            s2 = sum(np.asarray(mms[k][it]["v"], np.float64) ** 2 for k in info["keys"])
            s2 = s2[np.isfinite(s2)]
            if s2.size:
                best = max(best, float(np.sqrt(s2.max())))
    return best or 1.0


# ── cut-cell (GEOM) slices: &SLCF SLICETYPE='INCLUDE_GEOM' / 'CUT_CELLS' (BNDS in the .smv) ──
# Read from the files FDS writes (dump.f90 DUMP_SLICE_GEOM / DUMP_SLICE_GEOM_DATA), not through fdsreader 1.13:
# it takes the times from the one-line .sf.bnd bounds file (1 frame) and reads n_faces values per frame where a
# node-centred slice holds one value per vertex, so frames after the first are misaligned.

def _fortran_records(path: str) -> list:
    """(offset, nbytes) of each complete Fortran unformatted record; a record still being written is left out."""
    import struct
    out, size = [], os.path.getsize(path)
    with open(path, "rb") as f:
        o = 0
        while o + 4 <= size:
            f.seek(o)
            n = struct.unpack("<i", f.read(4))[0]
            if n < 0 or o + 8 + n > size:
                break
            out.append((o + 4, n))
            o += 8 + n
    return out


def _read_rec(path: str, rec: tuple, dtype: str) -> np.ndarray:
    return np.fromfile(path, dtype=dtype, count=rec[1] // np.dtype(dtype).itemsize, offset=rec[0])


_GSL_CACHE: dict = {}


def _gsl_types(sim) -> dict:
    """Slice file name -> SLICETYPE (INCLUDE_GEOM, CUT_CELLS, ...) from the BNDS lines of the .smv."""
    out = {}
    try:
        with open(sim.smv_file_path, errors="replace") as f:
            prev = None
            for line in f:
                if prev is not None:
                    out[line.strip()] = prev
                    prev = None
                if line.startswith("BNDS"):
                    prev = line.split("#")[1].split("&")[0].split("%")[0].strip() if "#" in line else ""
    except OSError:
        pass
    return out


def _gsl_part(sub) -> dict:
    """Geometry (static: FDS writes it at the first output) and the frame index of one mesh's cut-cell slice."""
    key = (sub.file_path, os.path.getsize(sub.file_path) if os.path.exists(sub.file_path) else -1)
    if key in _GSL_CACHE:
        return _GSL_CACHE[key]
    V, F = np.zeros((0, 3), np.float32), np.zeros((0, 3), np.int64)
    if os.path.exists(sub.geom_file_path):
        g = _fortran_records(sub.geom_file_path)
        if len(g) > 4:
            nv, nf = (int(v) for v in _read_rec(sub.geom_file_path, g[4], "<i4")[:2])
            if nv > 0 and nf > 0 and len(g) > 6:
                V = _read_rec(sub.geom_file_path, g[5], "<f4").reshape(-1, 3)
                F = _read_rec(sub.geom_file_path, g[6], "<i4").reshape(-1, 3).astype(np.int64) - 1
    times, offs, per = [], [], None
    if os.path.exists(sub.file_path):
        r = _fortran_records(sub.file_path)[2:]          # INTEGER_ONE, VERSION
        i = 0
        while i + 1 < len(r):
            t = float(_read_rec(sub.file_path, r[i], "<f4")[0])
            ints = _read_rec(sub.file_path, r[i + 1], "<i4")
            n_node, n_cell = int(ints[2]), int(ints[3])  # one of the two is the value count
            n = n_node + n_cell
            if n:
                if i + 2 >= len(r) or r[i + 2][1] != 4 * n:
                    break
                per = "face" if n_cell else "vertex"
                times.append(t)
                offs.append((r[i + 2][0], n))
                i += 3
            else:
                times.append(t)
                offs.append(None)
                i += 2
    part = {"V": np.asarray(V, np.float32), "F": F, "times": np.asarray(times, float), "offs": offs, "per": per,
            "path": sub.file_path, "mesh": str(sub.mesh.id)}
    if len(_GSL_CACHE) > 64:
        _GSL_CACHE.pop(next(iter(_GSL_CACHE)))
    _GSL_CACHE[key] = part
    return part


def geomslice_parts(sim, index: int) -> dict:
    """A cut-cell slice over all its meshes: merged vertices/faces, the values' location ('vertex' or 'face'),
    the output times, SLICETYPE and the per-mesh parts."""
    gs = sim.geomslices[int(index)]
    parts = [_gsl_part(s) for s in gs._subgeomslices.values()]
    parts = [p for p in parts if len(p["F"])]
    if not parts:
        raise ValueError(f"Cut-cell slice {index} has no triangles (no cut cells in its meshes)")
    vo = np.cumsum([0] + [len(p["V"]) for p in parts])
    V = np.concatenate([p["V"] for p in parts])
    F = np.concatenate([p["F"] + vo[k] for k, p in enumerate(parts)])
    pers = {p["per"] for p in parts if p["per"]}
    per = pers.pop() if len(pers) == 1 else "face"
    times = max((p["times"] for p in parts), key=len)
    types = _gsl_types(sim)
    stype = next((types[os.path.basename(p["path"])] for p in parts if os.path.basename(p["path"]) in types), "")
    return {"V": V, "F": F, "per": per, "times": times, "type": stype, "parts": parts, "vo": vo,
            "quantity": gs.quantity}


def _part_values(part: dict, it: int, per: str) -> np.ndarray:
    n_out = len(part["V"]) if per == "vertex" else len(part["F"])
    o = part["offs"][it] if 0 <= it < len(part["offs"]) else None
    if o is None:
        return np.full(n_out, np.nan, np.float32)
    v = np.fromfile(part["path"], dtype="<f4", count=o[1], offset=o[0]).astype(np.float32)
    if part["per"] == "vertex" and per == "face":       # mixed meshes: face means
        v = v[part["F"]].mean(axis=1)
    return v if len(v) == n_out else np.full(n_out, np.nan, np.float32)


def geomslice_frame(G: dict, time: float) -> tuple:
    """(values per vertex or per face over all meshes, time used) at the output time nearest `time`."""
    vals, t_used = [], None
    for p in G["parts"]:
        it = int(np.abs(p["times"] - time).argmin()) if len(p["times"]) else -1
        if it >= 0 and t_used is None:
            t_used = float(p["times"][it])
        vals.append(_part_values(p, it, G["per"]))
    return np.concatenate(vals), t_used


def geomslice_range(G: dict) -> tuple:
    """(min, max) over every frame of every mesh."""
    lo, hi = np.inf, -np.inf
    for p in G["parts"]:
        for it in range(len(p["offs"])):
            v = _part_values(p, it, G["per"])
            v = v[np.isfinite(v)]
            if v.size:
                lo, hi = min(lo, float(v.min())), max(hi, float(v.max()))
    return (lo, hi) if lo <= hi else (0.0, 1.0)


def _assemble_slice(slc, subs, dirs, masked, fill, return_coordinates):
    pieces = []
    for ss in subs:
        data = np.asarray(ss.data, float)                  # (n_t, a, b) or (n_t, nx, ny, nz)
        c = ss.get_coordinates()
        cs = []
        for k, d in enumerate(dirs):
            ck = np.asarray(c[d], float)
            if len(ck) != data.shape[k + 1]:               # e.g. cell-centred without ghost cells
                e = ss.extent
                ck = np.linspace(getattr(e, f"{d}_start"), getattr(e, f"{d}_end"), data.shape[k + 1])
            cs.append(ck)
        mask = None
        if masked:
            m = _try_mask(ss, data.shape)
            mask = m
        bounds = None
        if getattr(slc, "cell_centered", False):
            # a cell value holds up to the cell faces: without this, every mesh interface left a NaN line
            # (half a cell from each side), 6 rows deep where a 44 mm mesh meets a 92 mm one
            bounds = [(c[0] - (c[1] - c[0]) / 2, c[-1] + (c[-1] - c[-2]) / 2) if len(c) > 1 else (c[0], c[0])
                      for c in cs]
        pieces.append((data, cs, mask, bounds))
    grid, gcoords = _assemble_pieces(pieces, len(dirs), fill)
    if not return_coordinates:
        return grid
    coords = {d: gcoords[k] for k, d in enumerate(dirs)}
    for d in "xyz":
        if d not in coords:                                # slice-normal direction
            e = slc.extent
            coords[d] = np.array([float(getattr(e, f"{d}_start"))])
    return grid, coords


def _assemble_pieces(pieces, ndim: int, fill=np.nan, dtype=float):
    """[(data (n_t, ...), [coords per axis], mask or None[, [(lo, hi) per axis]])] → (grid on a uniform
    finest-step grid, [global coords per axis]). Shared interface nodes come from the piece further along.
    The optional bounds let a piece fill past its outer coordinates (cell-centred data: to the cell faces),
    holding the edge value. Interpolates a few time steps at a time so temporaries stay small next to the grid."""
    n_t = min(p[0].shape[0] for p in pieces)
    pieces = [(p[0][:n_t], p[1], None if p[2] is None else p[2][:n_t], p[3] if len(p) > 3 else None)
              for p in pieces]
    step = []
    lo = []
    hi = []
    for k in range(ndim):
        diffs = [np.diff(p[1][k]) for p in pieces if len(p[1][k]) > 1]
        step.append(min(float(d[d > 1e-9].min()) for d in diffs) if diffs else 1.0)
        lo.append(min(float(p[1][k][0]) for p in pieces))
        hi.append(max(float(p[1][k][-1]) for p in pieces))
    # Grid nodes on the finest mesh's own coordinates: started from a coarse mesh's first cell centre they sat
    # half a fine cell off, and the 12.5 mm data were averaged pairwise (a 1439 C flame cell drawn as 1384 C).
    # n steps spanning the range exactly (a float32 step accumulates drift over many nodes).
    gcoords = []
    for k in range(ndim):
        fine = [p for p in pieces if len(p[1][k]) > 1]
        fine = min(fine, key=lambda p: float(np.diff(p[1][k]).min()), default=None)
        if fine is None or hi[k] <= lo[k]:
            n = max(int(round((hi[k] - lo[k]) / step[k])), 0)
            gcoords.append(np.linspace(lo[k], hi[k], n + 1))
            continue
        ref = float(fine[1][k][0])
        n0 = int(np.floor((ref - lo[k]) / step[k] + 1e-3))
        n1 = int(np.floor((hi[k] - ref) / step[k] + 1e-3))
        gcoords.append(np.linspace(ref - n0 * step[k], ref + n1 * step[k], n0 + n1 + 1))
    grid = np.full((n_t,) + tuple(len(g) for g in gcoords), np.nan, dtype=dtype)
    tol = [1e-6 + 1e-3 * s for s in step]
    # Each mesh writes its own value at nodes on a mesh interface; as fdsreader's to_global does,
    # the mesh further along each axis supplies them (meshes placed in increasing start order).
    pieces.sort(key=lambda p: tuple(float(c[0]) for c in p[1]))
    for data, cs, mask, bounds in pieces:
        region, sels = [], []
        for k in range(ndim):
            b0, b1 = bounds[k] if bounds else (cs[k][0], cs[k][-1])
            sel = np.where((gcoords[k] >= b0 - tol[k]) & (gcoords[k] <= b1 + tol[k]))[0]
            if not len(sel):
                break
            region.append(slice(int(sel[0]), int(sel[-1]) + 1))
            sels.append(sel)
        else:
            per_t = max(1, int(np.prod(data.shape[1:])), int(np.prod([len(x) for x in sels])))
            chunk = max(1, int(2e7 // per_t))
            for t0 in range(0, n_t, chunk):
                sub = np.asarray(data[t0:t0 + chunk], dtype=dtype)
                msk = None if mask is None else np.asarray(mask[t0:t0 + chunk], dtype=float)
                for k in range(ndim):
                    # cell-centred pieces (those with face bounds): a 22 mm cell between 11 mm nodes was
                    # blended with its neighbour, 677 C read as 535 C
                    sub = _interp_axis(sub, k + 1, cs[k], gcoords[k][sels[k]], nearest=bounds is not None)
                    if msk is not None:
                        msk = _interp_axis(msk, k + 1, cs[k], gcoords[k][sels[k]], nearest=bounds is not None)
                if msk is not None:
                    sub = np.where(msk >= 0.5, sub, fill)
                grid[(slice(t0, t0 + chunk),) + tuple(region)] = sub
    return grid, gcoords


def volume_to_global(obj) -> tuple:
    """Plot3D / Smoke3D to_global that also handles stretched meshes → (vol (n_t,nx,ny,nz), coords)."""
    key = ("vol", id(obj))
    if key in _global_cache:
        return _global_cache[key]
    subs = list(getattr(obj, "subsmokes", None) or getattr(obj, "subplots", None) or [])
    if not subs:
        raise ValueError("No 3-D data in this output")
    result = None
    if _one_uniform_grid([s.mesh for s in subs], "xyz"):
        try:
            gd = obj.to_global(return_coordinates=True)
            vol, coords = gd if isinstance(gd, tuple) and len(gd) == 2 else (gd, None)
            result = (np.asarray(vol, np.float32), coords)   # float32 as stored; float64 doubled 1.2 GB volumes
        except Exception:
            result = None
    if result is None:
        vol, gc = _assemble_pieces(_volume_pieces(subs), 3, dtype=np.float32)
        result = (vol, {d: gc[k] for k, d in enumerate("xyz")})
    _cache_put(key, result)
    return result


def _volume_pieces(subs, frames=None):
    pieces = []
    for s in subs:
        data = s.data
        data = np.asarray(data if frames is None else data[frames], dtype=np.float32)
        cs = []
        for k, d in enumerate("xyz"):
            ck = np.asarray(s.mesh.coordinates[d], float)
            if len(ck) != data.shape[k + 1]:
                e = s.mesh.extent
                ck = np.linspace(getattr(e, f"{d}_start"), getattr(e, f"{d}_end"), data.shape[k + 1])
            cs.append(ck)
        pieces.append((data, cs, None))
    return pieces


def volume_n_t(obj) -> int:
    """Number of frames volume_to_global would return (the shortest mesh)."""
    subs = list(getattr(obj, "subsmokes", None) or getattr(obj, "subplots", None) or [])
    if not subs:
        raise ValueError("No 3-D data in this output")
    return min(int(np.asarray(s.data).shape[0]) for s in subs)


def volume_frame(obj, it: int) -> tuple:
    """Frame `it` of volume_to_global(obj) → (frame (nx, ny, nz) float32, coords), assembling only that frame
    (the whole run of a large multi-mesh Smoke3D is GBs) unless the whole volume is already cached."""
    hit = _global_cache.get(("vol", id(obj)))
    if hit is not None:
        return hit[0][int(it)], hit[1]
    key = ("volframe", id(obj), int(it))
    if key not in _global_cache:
        subs = list(getattr(obj, "subsmokes", None) or getattr(obj, "subplots", None) or [])
        if not subs:
            raise ValueError("No 3-D data in this output")
        n_t = volume_n_t(obj)
        if not -n_t <= int(it) < n_t:
            raise IndexError(f"frame {it} out of range (0-{n_t - 1})")
        it = int(it) % n_t
        vol, gc = _assemble_pieces(_volume_pieces(subs, slice(it, it + 1)), 3, dtype=np.float32)
        _cache_put(key, (vol[0], {d: gc[k] for k, d in enumerate("xyz")}))
    return _global_cache[key]


def _visible_steps(sub, times: np.ndarray) -> np.ndarray:
    """SubObstruction.get_visible_times as a boolean per time step (same exact-time show/hide events)."""
    vis = np.ones(len(times), bool)
    show, hide = list(getattr(sub, "show_times", []) or []), list(getattr(sub, "hide_times", []) or [])
    if not show and not hide:
        return vis
    ev = sorted([(i, False) for i in np.where(np.isin(times, show))[0]] +
                [(i, True) for i in np.where(np.isin(times, hide))[0]])     # hide after show at the same step
    hidden = False
    last = 0
    for i, h in ev:
        vis[last:i] = not hidden
        hidden = h
        last = i
    vis[last:] = not hidden
    return vis


def _plane_mask(ss, shape):
    """fdsreader's Mesh.get_obstruction_mask_slice for the slice plane only. fdsreader builds the whole 3-D
    mask for every output time (518 x 63x59x41 per mesh) and matches each obstruction's visible times in a
    Python loop: minutes for a crib of a few hundred sticks. Same index ranges, same result."""
    mesh = ss.mesh
    cc = bool(getattr(ss, "cell_centered", False))
    c = 1 if cc else 0
    o = int(getattr(ss, "orientation", 0) or 0)
    times = np.asarray(ss.times, float)
    full = [mesh.dimension.x - c, mesh.dimension.y - c, mesh.dimension.z - c]
    k = None
    if o:
        k = mesh.coordinate_to_index((ss.extent[o][0],), dimension=(o,), cell_centered=cc)[0]
    keep = [a for a in range(3) if a != o - 1] if o else [0, 1, 2]
    mask = np.ones((len(times),) + tuple(full[a] for a in keep), dtype=bool)
    subs = [so for obst in mesh.obstructions for so in obst._subobstructions.get(mesh.id, [])] if MASK_FIXED         else [obst[mesh] for obst in mesh.obstructions]          # every sub-obstruction, as _install_mask_fix
    for sub in subs:
        r = []
        for d in "xyz":
            i1, i2 = sub.bound_indices[d]
            r.append(slice(i1, max(i2 + c, i1 + 1)))
        if o and not (r[o - 1].start <= k < r[o - 1].stop):
            continue
        vis = _visible_steps(sub, times)
        if vis.all():
            mask[(slice(None),) + tuple(r[a] for a in keep)] = False
        else:
            mask[(vis,) + tuple(r[a] for a in keep)] = False
    return mask


def _try_mask(ss, shape):
    """Obstruction mask (True = gas) of a subslice, shaped like its data; None if unavailable."""
    try:
        m = _plane_mask(ss, shape)
        if m.size == int(np.prod(shape)):
            return m.reshape(shape)
    except Exception:
        pass
    try:
        m = np.asarray(ss.mesh.get_obstruction_mask_slice(ss))
        m = m.reshape(shape) if m.size == int(np.prod(shape)) else None
        return m
    except Exception:
        return None


def _slice_frame(slc: Any, timestep_idx: int,
                 use_global: bool = True,
                 mesh_index: Optional[int] = None) -> tuple[np.ndarray, list, str, str]:
    """
    Extract a 2-D numpy array + extent for a given timestep.
    Returns (data_2d, extent_list, x_label, y_label).
    """
    dirs = getattr(slc, "extent_dirs", ("x", "z"))

    if use_global and mesh_index is None:
        # Merge all meshes (no silent fallback to the first mesh: that drew one mesh over the
        # whole slice extent when fdsreader's to_global failed on stretched grids)
        gd, gc = slice_to_global(slc, return_coordinates=True)
        raw = gd[timestep_idx]
        ext = []
        for d in getattr(slc, "extent_dirs", ("x", "z")):
            ext += [float(gc[d][0]), float(gc[d][-1])]
        if raw.ndim == 3:
            ext = [float(gc["x"][0]), float(gc["x"][-1]), float(gc["y"][0]), float(gc["y"][-1])]
    else:
        mi = int(mesh_index) if mesh_index is not None else 0
        ss = slc[mi]
        raw = ss.data[timestep_idx]
        # first/last sample coordinates (cell centres for cell-centred slices), as in the global branch
        c = ss.get_coordinates()
        ext = []
        for d in "xyz":
            ext += [float(c[d][0]), float(c[d][-1])]

    if raw.ndim == 2:
        return raw, ext, dirs[0], dirs[1]

    # 3-D volumetric (orientation == 0): take mid-z cross-section
    dirs3 = getattr(slc, "extent_dirs", ("x", "y", "z"))
    mid = raw.shape[2] // 2
    return raw[:, :, mid], [ext[0], ext[1], ext[2], ext[3]], dirs3[0], dirs3[1]


# ═════════════════════════════════════════════════════════════════════════════
#  SLICE RENDERING
# ═════════════════════════════════════════════════════════════════════════════

def render_slice(
    sim: fdsreader.Simulation,
    slice_id: int | str,
    timestep_s: float,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    cmap: str = "jet",
    show_colorbar: bool = True,
    show_labels: bool = True,
    use_global: bool = True,
    mesh_index: Optional[int] = None,
) -> dict:
    """Render a single slice timestep → { image_b64, actual_time }."""
    _apply_dark_style()
    slc = _resolve_slice(sim, slice_id)
    it = slc.get_nearest_timestep(timestep_s)
    t_actual = float(slc.times[it])

    pd, ext, xdir, ydir = _slice_frame(slc, it, use_global, mesh_index)
    ext2d = _resolve_extent_and_dirs(ext, xdir, ydir)
    pd = pd.T  # imshow expects (rows=y, cols=x)
    ext2d, lim2d = _slice_extent(slc, ext2d, pd)

    fig, ax = plt.subplots(figsize=(10, 7))
    kw: dict[str, Any] = dict(origin="lower", extent=ext2d, cmap=cmap, aspect="equal")
    if vmin is not None:
        kw["vmin"] = vmin
    if vmax is not None:
        kw["vmax"] = vmax
    im = _imshow(ax, pd, **kw)

    q = slc.quantity.name if hasattr(slc.quantity, "name") else str(slc.quantity)
    u = slc.quantity.unit if hasattr(slc.quantity, "unit") else ""
    mode = "Global" if (use_global and mesh_index is None) else f"Mesh {mesh_index or 0}"

    if show_colorbar:
        cb = fig.colorbar(im, ax=ax, orientation="horizontal", pad=0.12, shrink=0.8)
        cb.set_label(f"{q} / {u}", color="#d0d0e0")
        cb.ax.tick_params(colors="#8899aa")
    _apply_uniform_axes(ax, lim2d, xdir, ydir)
    ax.set_title(f"{q} [{mode}] | t = {t_actual:.1f} s", fontsize=14, color="#e94560")

    return {"image_b64": fig_to_base64(fig), "actual_time": t_actual}


def _check_times(timesteps_s) -> list[float]:
    """Validate a multi-time selection: a non-empty list of numbers (seconds)."""
    if not isinstance(timesteps_s, (list, tuple)) or not timesteps_s:
        raise ValueError("Select at least one output time")
    try:
        return [float(t) for t in timesteps_s]
    except (TypeError, ValueError):
        raise ValueError(f"Output times must be numbers in seconds, got {timesteps_s!r}") from None


def _shared_norm_limits(lo, hi) -> tuple:
    """Colour limits shared by several panels. A constant field (lo == hi) is widened the way matplotlib's
    colour bar widens it; otherwise the bar widened only the last panel's norm and the other panels drew
    the same value as the bottom colour (20 C wall black in three panels, orange in the fourth)."""
    if lo is None or hi is None or not (np.isfinite(lo) and np.isfinite(hi)) or hi != lo:
        return lo, hi
    d = 0.1 * abs(lo) or 0.1
    return float(lo - d), float(hi + d)


def _multi_grid(n: int, ext: list):
    """Figure and axes grid for n time panels of a plane with in-plane extent ext = [a0, a1, b0, b1]: the
    panel height follows the plane's shape (a fixed 7 x 6 in panel left wide planes in tall empty bands)."""
    aspect = ((ext[3] - ext[2]) / (ext[1] - ext[0])) if ext and len(ext) >= 4 and ext[1] > ext[0] else 0.75
    cols = min((2 if n <= 4 else 3) if aspect < 1.5 else 4, n)     # tall planes: more panels per row
    rows = max(1, (n + cols - 1) // cols)
    ih = min(max(0.85 * 6.0 * aspect, 2.0), 9.0)                    # image height (in)
    pw = min(6.0, max(2.6, ih / aspect / 0.85 + 1.2))               # image width + room for the y labels
    ph = ih + 1.3                                                   # panel title, ticks and x label
    fig, axs = plt.subplots(rows, cols, figsize=(pw * cols, ph * rows + 1.6), squeeze=False,
                            layout="constrained")
    return fig, axs, cols, rows


def render_slice_multi(
    sim: fdsreader.Simulation,
    slice_id: int | str,
    timesteps_s: list[float],
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    cmap: str = "jet",
    use_global: bool = True,
    mesh_index: Optional[int] = None,
) -> dict:
    """Render a 2-column subplot grid for multiple timesteps → { image_b64 }."""
    _apply_dark_style()
    slc = _resolve_slice(sim, slice_id)
    timesteps_s = _check_times(timesteps_s)
    n = len(timesteps_s)
    q = slc.quantity.name if hasattr(slc.quantity, "name") else str(slc.quantity)
    u = slc.quantity.unit if hasattr(slc.quantity, "unit") else ""

    # Pre-compute frames and derive global colour limits when not user-supplied
    frames_data: list[tuple] = []
    for tv in timesteps_s:
        it = slc.get_nearest_timestep(tv)
        pd, ext, xdir, ydir = _slice_frame(slc, it, use_global, mesh_index)
        ext2d = _resolve_extent_and_dirs(ext, xdir, ydir)
        pd = pd.T
        ext2d, lim2d = _slice_extent(slc, ext2d, pd)
        frames_data.append((pd, ext2d, lim2d, xdir, ydir, it))
    fig, axs, cols, rows = _multi_grid(n, frames_data[0][2])

    g_vmin = vmin if vmin is not None else float(min(np.nanmin(fd[0]) for fd in frames_data))
    g_vmax = vmax if vmax is not None else float(max(np.nanmax(fd[0]) for fd in frames_data))
    g_vmin, g_vmax = _shared_norm_limits(g_vmin, g_vmax)

    im = None
    for i, (pd, ext2d, lim2d, xdir, ydir, it) in enumerate(frames_data):
        r, c = divmod(i, cols)
        ax = axs[r][c]
        kw: dict[str, Any] = dict(origin="lower", extent=ext2d, cmap=cmap, aspect="equal",
                                  vmin=g_vmin, vmax=g_vmax)
        im = _imshow(ax, pd, **kw)
        ax.set_title(f"t = {slc.times[it]:.1f} s", fontsize=11, color="#53d8fb",
                     pad=10)
        _apply_uniform_axes(ax, lim2d, xdir, ydir)

    # hide unused axes
    for i in range(n, rows * cols):
        r, c = divmod(i, cols)
        axs[r][c].set_visible(False)

    fig.suptitle(f"{q} \u2014 Multi-Time Snapshots", fontsize=15, color="#e94560")

    # Shared colour bar with quantity name and units
    if im is not None:
        cbar = fig.colorbar(im, ax=axs.ravel().tolist(), orientation="horizontal",
                            fraction=0.05, pad=0.10, aspect=40)
        cbar_label = f"{q} ({u})" if u else q
        cbar.set_label(cbar_label, color="#d0d0e0", fontsize=11)
        cbar.ax.tick_params(colors="#8899aa", labelsize=9)

    return {"image_b64": fig_to_base64(fig, 110)}


def _shared_limits(arrays, vmin: Optional[float], vmax: Optional[float]) -> tuple:
    """One colour range for every frame of an animation / GIF / PNG sequence: the user's limits, else the
    min / max over all frames shown (per-frame autoscaling made the same colour mean a different value in
    each frame)."""
    if vmin is not None and vmax is not None:
        return vmin, vmax
    lo, hi = np.inf, -np.inf
    for a in arrays:
        a = np.asarray(a, dtype=float)
        fin = a[np.isfinite(a)]
        if fin.size:
            lo, hi = min(lo, float(fin.min())), max(hi, float(fin.max()))
    if not np.isfinite(lo):
        return vmin, vmax
    return (vmin if vmin is not None else lo), (vmax if vmax is not None else hi)


def render_slice_animation_frames(
    sim: fdsreader.Simulation,
    slice_id: int | str,
    t_start: float = 0.0,
    t_end: Optional[float] = None,
    n_frames: int = 20,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    cmap: str = "jet",
    use_global: bool = True,
    mesh_index: Optional[int] = None,
) -> list[dict]:
    """Return list of { time, image_b64 } dicts for animation."""
    _apply_dark_style()
    slc = _resolve_slice(sim, slice_id)
    if t_end is None:
        t_end = float(slc.times[-1])
    n_frames = min(n_frames, 60)
    frames: list[dict] = []

    its = [slc.get_nearest_timestep(float(t)) for t in np.linspace(t_start, t_end, _frame_count(n_frames))]
    vmin, vmax = _shared_limits((_slice_frame(slc, it, use_global, mesh_index)[0] for it in its), vmin, vmax)
    for it in its:
        pd, ext, xdir, ydir = _slice_frame(slc, it, use_global, mesh_index)
        ext2d = _resolve_extent_and_dirs(ext, xdir, ydir)
        pd = pd.T
        ext2d, lim2d = _slice_extent(slc, ext2d, pd)
        fig, ax = plt.subplots(figsize=(10, 7))
        kw: dict[str, Any] = dict(origin="lower", extent=ext2d, cmap=cmap, aspect="equal")
        if vmin is not None:
            kw["vmin"] = vmin
        if vmax is not None:
            kw["vmax"] = vmax
        im = _imshow(ax, pd, **kw)
        q = slc.quantity.name if hasattr(slc.quantity, "name") else str(slc.quantity)
        u = slc.quantity.unit if hasattr(slc.quantity, "unit") else ""
        cb = fig.colorbar(im, ax=ax, orientation="horizontal", pad=0.12, shrink=0.8)
        cb.set_label(f"{q} / {u}", color="#d0d0e0")
        cb.ax.tick_params(colors="#8899aa")
        _apply_uniform_axes(ax, lim2d, xdir, ydir)
        ax.set_title(f"{q} | t = {slc.times[it]:.1f} s", fontsize=14, color="#e94560")
        frames.append({"time": float(slc.times[it]), "image_b64": fig_to_base64(fig, 90)})
    return frames


def render_slice_profile(
    sim: fdsreader.Simulation,
    slice_id: int | str,
    direction: str,
    position: float,
    time_s: float,
    use_global: bool = True,
    mesh_index: Optional[int] = None,
) -> dict:
    """Extract and plot a 1-D line profile through a slice."""
    _apply_dark_style()
    slc = _resolve_slice(sim, slice_id)
    it = slc.get_nearest_timestep(time_s)

    # get data + coordinates
    if use_global and mesh_index is None:
        gdata, gc = slice_to_global(slc, return_coordinates=True)
    else:
        mi = int(mesh_index) if mesh_index is not None else 0
        ss = slc[mi]
        gdata = ss.data
        gc = ss.get_coordinates()

    dirs = list(getattr(slc, "extent_dirs", ("x", "z")))
    frame = gdata[it]
    if frame.ndim == 3:
        frame = frame[:, :, frame.shape[2] // 2]
        dirs = dirs[:2]
    if direction not in dirs:
        # e.g. "y" on an x-z slice silently returned the first grid column
        raise ValueError(f"A profile on this slice runs at fixed {dirs[0]} or {dirs[1]}, not {direction}")

    if direction == dirs[0]:
        idx = np.argmin(np.abs(gc[direction] - position))
        prof = frame[idx, :]
        coord = gc[dirs[1]]
        xlabel = f"{dirs[1]} (m)"
    else:
        idx = np.argmin(np.abs(gc[direction] - position))
        prof = frame[:, idx]
        coord = gc[dirs[0]]
        xlabel = f"{dirs[0]} (m)"

    q = slc.quantity.name if hasattr(slc.quantity, "name") else str(slc.quantity)
    u = slc.quantity.unit if hasattr(slc.quantity, "unit") else ""
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(coord, prof, color="#53d8fb", lw=2)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(f"{q} / {u}")
    at = float(gc[direction][idx])                  # the grid line actually sampled
    ax.set_title(f"{q} profile at {direction} = {at:.3f} m, t = {slc.times[it]:.1f} s",
                 fontsize=14, color="#e94560")
    ax.grid(True, alpha=0.3)
    return {"image_b64": fig_to_base64(fig), "actual_time": float(slc.times[it]), "position": at}


def render_slice_timeseries(
    sim: fdsreader.Simulation,
    slice_id: int | str,
    point: dict[str, float],
    use_global: bool = True,
    mesh_index: Optional[int] = None,
) -> dict:
    """Extract and plot a time-series at a point within a slice."""
    _apply_dark_style()
    slc = _resolve_slice(sim, slice_id)

    if use_global and mesh_index is None:
        gdata, gc = slice_to_global(slc, return_coordinates=True)
    else:
        mi = int(mesh_index) if mesh_index is not None else 0
        ss = slc[mi]
        gdata = ss.data
        gc = ss.get_coordinates()

    dirs = list(getattr(slc, "extent_dirs", ("x", "z")))
    c0, c1 = gc[dirs[0]], gc[dirs[1]]
    v0 = point.get(dirs[0], float(c0[len(c0) // 2]))
    v1 = point.get(dirs[1], float(c1[len(c1) // 2]))
    i0 = np.argmin(np.abs(c0 - v0))
    i1 = np.argmin(np.abs(c1 - v1))

    if gdata.ndim == 4:
        ts = gdata[:, i0, i1, gdata.shape[3] // 2]
    else:
        ts = gdata[:, i0, i1]

    q = slc.quantity.name if hasattr(slc.quantity, "name") else str(slc.quantity)
    u = slc.quantity.unit if hasattr(slc.quantity, "unit") else ""
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(slc.times, ts, color="#e94560", lw=1.5)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel(f"{q} / {u}")
    a0, a1 = float(c0[i0]), float(c1[i1])          # the grid point actually sampled
    ax.set_title(f"{q} at {dirs[0]} = {a0:.3f} m, {dirs[1]} = {a1:.3f} m",
                 fontsize=14, color="#e94560")
    ax.grid(True, alpha=0.3)
    return {"image_b64": fig_to_base64(fig), "point": {dirs[0]: a0, dirs[1]: a1}}


# ═════════════════════════════════════════════════════════════════════════════
#  OBSTRUCTION / BOUNDARY METADATA
# ═════════════════════════════════════════════════════════════════════════════

def get_obstruction_metadata(sim: fdsreader.Simulation) -> list[dict]:
    """Return metadata for obstructions that have boundary data."""
    result: list[dict] = []
    for idx, o in enumerate(sim.obstructions or []):
        if not getattr(o, "has_boundary_data", False):
            continue
        times = o.times if hasattr(o, "times") else np.array([])
        result.append({
            "index": idx,
            "id": getattr(o, "id", "") or str(idx),
            "bounding_box": o.bounding_box.as_list(reduced=False) if hasattr(o, "bounding_box") and hasattr(o.bounding_box, "as_list") else [],
            "quantities": [q.name for q in getattr(o, "quantities", [])],
            "quantity_units": [q.unit for q in getattr(o, "quantities", [])],
            "orientations": list(getattr(o, "orientations", [])),
            "orientation_labels": [_orient_label(oi) for oi in getattr(o, "orientations", [])],
            "n_timesteps": len(times),
            "t_start": float(times[0]) if len(times) > 0 else 0.0,
            "t_end": float(times[-1]) if len(times) > 0 else 0.0,
            "times": [round(float(t), 3) for t in times],
            "n_meshes": len(getattr(o, "meshes", [])),
        })
    return result


# ═════════════════════════════════════════════════════════════════════════════
#  BOUNDARY DATA ACCESS
# ═════════════════════════════════════════════════════════════════════════════

def _resolve_obst(sim: fdsreader.Simulation, obst_id: int | str) -> Any:
    """Resolve an obstruction by integer index or string ID."""
    # FDS names unnamed OBSTs "1", "2", … — so a digit string is tried as an ID first,
    # and only an actual integer (or an unmatched digit string) is used as a list index.
    obst = None
    if isinstance(obst_id, str):
        obst = next((o for o in sim.obstructions if str(o.id) == obst_id), None)
        if obst is None and not obst_id.isdigit():
            raise ValueError(f'Obstruction ID "{obst_id}" not found')
    if obst is None:
        idx = int(obst_id)
        if not 0 <= idx < len(sim.obstructions):
            raise ValueError(f"Obstruction {obst_id} not found")
        obst = sim.obstructions[idx]
    if not obst.has_boundary_data:
        raise ValueError("Obstruction has no boundary data")
    if getattr(obst, "times", None) is not None and not len(obst.times):
        raise ValueError(f"Obstruction {obst.id} has no boundary output frames: the run ended before its first "
                         "boundary output (T_END / DT_BNDF)")
    return obst


def undetermined_to_nan(qty, arr):
    """FDS starts FIRE ARRIVAL TIME at 1e6 s and treats anything above 9e5 as "not reached yet": it leaves
    those faces out of its own interpolation and of the bound maximum (dump.f90). Show them as no data,
    or a WUI arrival-time map gets a colour range of 0 to 1e6 s."""
    name = getattr(qty, "name", qty)
    if str(name).strip().upper() == "FIRE ARRIVAL TIME":
        arr = np.asarray(arr)
        return np.where(arr > 9e5, np.nan, arr)
    return arr


def _get_bndf_arr(obst: Any, qty: str, orient: int) -> np.ndarray:
    """Global boundary array (n_t, a, b) of one face orientation of an obstruction, assembled
    from its patches (as slice_to_global does for slices).

    Obstruction.get_global_boundary_data_arrays is not used: it assumes uniform spacing, and for
    node-based data (fdsreader 1.13.0) it drops the last node row/column of every face and repeats
    the one before it (it trims the row, then saves the trimmed array's last row as the "border").
    """
    key = ("bndf", id(obst), qty, int(orient))
    if key in _global_cache:
        return _global_cache[key]
    patches = []
    for so in obst._all_subobstructions:
        try:
            b = so.get_data(qty)
        except Exception:
            continue
        patches += [p for p in getattr(b, "_patches", []) if int(p.orientation) == int(orient)]
    if not patches:
        raise ValueError(f"Orientation {orient} not available for quantity '{qty}'")
    dirs = [d for d in "xyz" if d != "xyz"[abs(int(orient)) - 1]]
    # An obstruction split across meshes also has patches on the internal face between its parts
    # (FDS writes zeros there); keep the plane of its outer face only
    nd = "xyz"[abs(int(orient)) - 1]
    planes = {}
    for p in patches:
        planes.setdefault(round(float(getattr(p.extent, f"{nd}_start")), 6), []).append(p)
    if len(planes) > 1:
        try:
            bb = obst.bounding_box
            face = float(getattr(bb, f"{nd}_end" if int(orient) > 0 else f"{nd}_start"))
        except Exception:
            face = None
        key_plane = (min(planes, key=lambda c: abs(c - face)) if face is not None
                     else max(planes, key=lambda c: len(planes[c])))
        patches = planes[key_plane]
    pieces = []
    for p in patches:
        data = undetermined_to_nan(qty, np.asarray(p.data, float))     # before any interpolation
        if data.ndim == 2:                       # single row/column patch
            data = data[:, :, None] if len(p.get_coordinates()[dirs[1]]) == 1 else data[:, None, :]
        c = p.get_coordinates()
        cs = []
        for k, d in enumerate(dirs):
            ck = np.asarray(c[d], float)
            if len(ck) != data.shape[k + 1]:
                e = p.extent
                ck = np.linspace(getattr(e, f"{d}_start"), getattr(e, f"{d}_end"), data.shape[k + 1])
            cs.append(ck)
        pieces.append((data, cs, None))
    arr, gc = _assemble_pieces(pieces, 2)
    _cache_put(key + ("coords",), gc)
    _cache_put(key, arr)
    return arr


def _bndf_coords(obst: Any, qty: str, orient: int) -> list:
    """Sample coordinates [along a, along b] of the _get_bndf_arr face array."""
    key = ("bndf", id(obst), qty, int(orient), "coords")
    if key not in _global_cache:
        _global_cache.pop(key[:-1], None)
        _get_bndf_arr(obst, qty, orient)
    return _global_cache[key]


# ═════════════════════════════════════════════════════════════════════════════
#  BOUNDARY RENDERING
# ═════════════════════════════════════════════════════════════════════════════

def _bndf_label(obst, quantity: str) -> str:
    """'WALL TEMPERATURE (C)': the colour bars said only the quantity name."""
    unit = next((getattr(q, "unit", "") or "" for q in (getattr(obst, "quantities", None) or [])
                 if getattr(q, "name", None) == quantity), "")
    return f"{quantity} ({unit})" if unit else quantity


def _note_constant(ax, frame, quantity: str, obst) -> None:
    """A face with one value everywhere (BURNING RATE on an inert board) drew a flat colour on a made-up
    -0.1..0.1 bar; say so on the plot."""
    f = np.asarray(frame, float)
    fin = f[np.isfinite(f)]
    if fin.size and float(fin.max() - fin.min()) == 0.0:
        txt = f"{_bndf_label(obst, quantity)} = {fin[0]:g} on the whole face"
    elif not fin.size:
        txt = f"no {quantity} value on this face at this time"
    else:
        return
    w = ax.get_position().width * ax.figure.get_figwidth()          # axes width (in): wrap the note inside it
    ax.text(0.5, 0.5, textwrap.fill(txt, max(14, int(w * 7))), transform=ax.transAxes, ha="center",
            va="center", fontsize=11, color="#d0d0e0", clip_on=True,
            bbox=dict(boxstyle="round", facecolor="#1a1a2e", edgecolor="#e94560", alpha=0.85))


def render_boundary(
    sim: fdsreader.Simulation,
    obst_id: int | str,
    quantity: str,
    orientation: int,
    timestep_s: float,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    cmap: str = "hot",
    show_colorbar: bool = True,
) -> dict:
    """Render single boundary timestep → { image_b64, actual_time }."""
    _apply_dark_style()
    obst = _resolve_obst(sim, obst_id)
    it = obst.get_nearest_timestep(timestep_s)
    arr = _get_bndf_arr(obst, quantity, orientation)

    bbox_full = obst.bounding_box.as_list(reduced=False) if hasattr(obst, "bounding_box") and hasattr(obst.bounding_box, "as_list") else []
    xdir, ydir = _ORIENT_DIRS.get(orientation, ('y', 'z'))
    ext2d = _resolve_extent_and_dirs(bbox_full, xdir, ydir)

    fig, ax = plt.subplots(figsize=(10, 7))
    kw: dict[str, Any] = dict(origin="lower", cmap=cmap, aspect="equal", extent=_face_extent(obst, quantity, orientation, ext2d))
    if vmin is not None:
        kw["vmin"] = vmin
    if vmax is not None:
        kw["vmax"] = vmax
    # Remove None extent
    if kw.get("extent") is None:
        kw.pop("extent", None)

    im = _imshow(ax, arr[it].T, **kw)
    if show_colorbar:
        cb = fig.colorbar(im, ax=ax, orientation="horizontal", pad=0.12, shrink=0.8)
        cb.set_label(_bndf_label(obst, quantity), color="#d0d0e0")
        cb.ax.tick_params(colors="#8899aa")
    _apply_uniform_axes(ax, ext2d, xdir, ydir)
    _note_constant(ax, arr[it], quantity, obst)
    ax.set_title(f"{getattr(obst, 'id', '') or obst_id}: {quantity} | {_orient_label(orientation)} | t = {obst.times[it]:.1f} s",
                 fontsize=14, color="#e94560")
    return {"image_b64": fig_to_base64(fig, 120), "actual_time": float(obst.times[it])}


def render_boundary_multi(
    sim: fdsreader.Simulation,
    obst_id: int | str,
    quantity: str,
    orientation: int,
    timesteps_s: list[float],
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    cmap: str = "hot",
) -> dict:
    """Render multi-timestep boundary subplot grid → { image_b64 }."""
    _apply_dark_style()
    obst = _resolve_obst(sim, obst_id)
    timesteps_s = _check_times(timesteps_s)
    arr = _get_bndf_arr(obst, quantity, orientation)
    n = len(timesteps_s)

    bbox_full = obst.bounding_box.as_list(reduced=False) if hasattr(obst, "bounding_box") and hasattr(obst.bounding_box, "as_list") else []
    xdir, ydir = _ORIENT_DIRS.get(orientation, ('y', 'z'))
    ext2d = _resolve_extent_and_dirs(bbox_full, xdir, ydir)
    fig, axs, cols, rows = _multi_grid(n, ext2d)
    label = _safe_filename(getattr(obst, "id", "") or str(obst_id))

    # Pre-compute timestep indices and derive shared colour limits
    frame_indices: list[int] = []
    for tv in timesteps_s:
        frame_indices.append(obst.get_nearest_timestep(tv))

    g_vmin = vmin if vmin is not None else float(min(np.nanmin(arr[it]) for it in frame_indices))
    g_vmax = vmax if vmax is not None else float(max(np.nanmax(arr[it]) for it in frame_indices))
    g_vmin, g_vmax = _shared_norm_limits(g_vmin, g_vmax)

    im = None
    for i, it in enumerate(frame_indices):
        r, c = divmod(i, cols)
        ax = axs[r][c]
        kw: dict[str, Any] = dict(origin="lower", cmap=cmap, aspect="equal",
                                  vmin=g_vmin, vmax=g_vmax)
        if ext2d:
            kw["extent"] = _face_extent(obst, quantity, orientation, ext2d)
        im = _imshow(ax, arr[it].T, **kw)
        ax.set_title(f"t = {obst.times[it]:.1f} s", fontsize=11, color="#53d8fb",
                     pad=10)
        _apply_uniform_axes(ax, ext2d, xdir, ydir)

    for i in range(n, rows * cols):
        r, c = divmod(i, cols)
        axs[r][c].set_visible(False)

    fig.suptitle(f"{getattr(obst, 'id', '') or obst_id}: {quantity} | {_orient_label(orientation)} \u2014 Multi-Time",
                 fontsize=15, color="#e94560")

    # Shared colour bar with quantity name
    if im is not None:
        cbar = fig.colorbar(im, ax=axs.ravel().tolist(), orientation="horizontal",
                            fraction=0.05, pad=0.10, aspect=40)
        cbar.set_label(_bndf_label(obst, quantity), color="#d0d0e0", fontsize=11)
        cbar.ax.tick_params(colors="#8899aa", labelsize=9)

    return {"image_b64": fig_to_base64(fig, 110)}


def render_boundary_animation_frames(
    sim: fdsreader.Simulation,
    obst_id: int | str,
    quantity: str,
    orientation: int,
    t_start: float = 0.0,
    t_end: Optional[float] = None,
    n_frames: int = 20,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    cmap: str = "hot",
) -> list[dict]:
    """Return list of { time, image_b64 } dicts for boundary animation."""
    _apply_dark_style()
    obst = _resolve_obst(sim, obst_id)
    arr = _get_bndf_arr(obst, quantity, orientation)
    if t_end is None:
        t_end = float(obst.times[-1])
    n_frames = min(n_frames, 60)

    bbox_full = obst.bounding_box.as_list(reduced=False) if hasattr(obst, "bounding_box") and hasattr(obst.bounding_box, "as_list") else []
    xdir, ydir = _ORIENT_DIRS.get(orientation, ('y', 'z'))
    ext2d = _resolve_extent_and_dirs(bbox_full, xdir, ydir)

    frames: list[dict] = []
    its = [obst.get_nearest_timestep(float(t)) for t in np.linspace(t_start, t_end, _frame_count(n_frames))]
    vmin, vmax = _shared_limits((arr[it] for it in its), vmin, vmax)
    for it in its:
        fig, ax = plt.subplots(figsize=(10, 7))
        kw: dict[str, Any] = dict(origin="lower", cmap=cmap, aspect="equal")
        if ext2d:
            kw["extent"] = _face_extent(obst, quantity, orientation, ext2d)
        if vmin is not None:
            kw["vmin"] = vmin
        if vmax is not None:
            kw["vmax"] = vmax
        im = _imshow(ax, arr[it].T, **kw)
        cb = fig.colorbar(im, ax=ax, orientation="horizontal", pad=0.12, shrink=0.8)
        cb.set_label(_bndf_label(obst, quantity), color="#d0d0e0")
        cb.ax.tick_params(colors="#8899aa")
        _apply_uniform_axes(ax, ext2d, xdir, ydir)
        ax.set_title(f"BNDF: {quantity} | {_orient_label(orientation)} | t = {obst.times[it]:.1f} s",
                     fontsize=14, color="#e94560")
        frames.append({"time": float(obst.times[it]), "image_b64": fig_to_base64(fig, 90)})
    return frames


def render_boundary_timeseries(
    sim: fdsreader.Simulation,
    obst_id: int | str,
    quantity: str,
    orientation: int,
) -> dict:
    """Plot the face's centre cell and face mean over time → { image_b64 }."""
    _apply_dark_style()
    obst = _resolve_obst(sim, obst_id)
    arr = np.asarray(undetermined_to_nan(quantity, _get_bndf_arr(obst, quantity, orientation)), dtype=float)
    if not np.isfinite(arr).any():      # an empty plot with a +-0.04 axis said nothing
        msg = f"{quantity} has no value on this face at any output time"
        if str(quantity).strip().upper() == "FIRE ARRIVAL TIME":
            msg += ": the fire never reached it (FDS keeps 1e6 s, 'not reached', on such faces)"
        raise ValueError(msg)
    ix, iy = arr.shape[1] // 2, arr.shape[2] // 2
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)      # all-NaN frames before arrival
        mean = np.nanmean(arr.reshape(len(arr), -1), axis=1)
    t = np.asarray(obst.times, dtype=float)[:len(arr)]

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(t, arr[:, ix, iy], color="#e94560", lw=1.5, label="centre cell")
    ax.plot(t, mean, color="#53d8fb", lw=1.2, ls="--", label="face mean")
    ax.legend(loc="best")
    ax.set_xlabel("Time (s)")
    unit = next((getattr(q, "unit", "") or "" for q in (getattr(obst, "quantities", None) or [])
                 if getattr(q, "name", None) == quantity), "")
    ax.set_ylabel(f"{quantity} ({unit})" if unit else quantity)
    ax.set_title(f"{getattr(obst, 'id', '') or obst_id}: {quantity} | {_orient_label(orientation)}", fontsize=14, color="#e94560")
    ax.grid(True, alpha=0.3)
    return {"image_b64": fig_to_base64(fig)}


# ═════════════════════════════════════════════════════════════════════════════
#  GIF EXPORT HELPERS
# ═════════════════════════════════════════════════════════════════════════════

def _make_gif(pil_frames: list, fps: int = 4) -> io.BytesIO:
    """Build an animated GIF from a list of PIL Image objects."""
    buf = io.BytesIO()
    pil_frames[0].save(buf, format="GIF", save_all=True,
                       append_images=pil_frames[1:],
                       duration=int(1000 / fps), loop=0, optimize=True)
    buf.seek(0)
    return buf


def export_slice_gif(
    sim: fdsreader.Simulation,
    slice_id: int | str,
    t_start: float = 0.0,
    t_end: Optional[float] = None,
    n_frames: int = 20,
    fps: int = 4,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    cmap: str = "jet",
    use_global: bool = True,
    mesh_index: Optional[int] = None,
) -> tuple[io.BytesIO, str]:
    """Generate slice animation GIF. Returns (gif_bytes, filename)."""
    from PIL import Image
    _apply_dark_style()
    slc = _resolve_slice(sim, slice_id)
    if t_end is None:
        t_end = float(slc.times[-1])
    n_frames = min(n_frames, 60)

    pil_frames = []
    its = [slc.get_nearest_timestep(float(t)) for t in np.linspace(t_start, t_end, _frame_count(n_frames))]
    vmin, vmax = _shared_limits((_slice_frame(slc, it, use_global, mesh_index)[0] for it in its), vmin, vmax)
    for it in its:
        pd, ext, xdir, ydir = _slice_frame(slc, it, use_global, mesh_index)
        ext2d = _resolve_extent_and_dirs(ext, xdir, ydir)
        pd = pd.T
        ext2d, lim2d = _slice_extent(slc, ext2d, pd)
        fig, ax = plt.subplots(figsize=(10, 7))
        kw: dict = dict(origin="lower", extent=ext2d, cmap=cmap, aspect="equal")
        if vmin is not None:
            kw["vmin"] = vmin
        if vmax is not None:
            kw["vmax"] = vmax
        im = _imshow(ax, pd, **kw)
        q = slc.quantity.name if hasattr(slc.quantity, "name") else str(slc.quantity)
        u = slc.quantity.unit if hasattr(slc.quantity, "unit") else ""
        cb = fig.colorbar(im, ax=ax, orientation="horizontal", pad=0.12, shrink=0.8)
        cb.set_label(f"{q} / {u}", color="#d0d0e0")
        cb.ax.tick_params(colors="#8899aa")
        _apply_uniform_axes(ax, lim2d, xdir, ydir)
        ax.set_title(f"{q} | t = {slc.times[it]:.1f} s", fontsize=14, color="#e94560")
        buf = _fig_to_raw_bytes(fig, 120)
        pil_frames.append(Image.open(buf).convert("RGB"))

    gif_buf = _make_gif(pil_frames, fps)
    q = slc.quantity.name if hasattr(slc.quantity, "name") else "slice"
    label = getattr(slc, "id", "") or slice_id
    return gif_buf, f"slice_{_safe_filename(label)}_{_safe_filename(q)}_animation.gif"


def export_boundary_gif(
    sim: fdsreader.Simulation,
    obst_id: int | str,
    quantity: str,
    orientation: int,
    t_start: float = 0.0,
    t_end: Optional[float] = None,
    n_frames: int = 20,
    fps: int = 4,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    cmap: str = "hot",
) -> tuple[io.BytesIO, str]:
    """Generate boundary animation GIF. Returns (gif_bytes, filename)."""
    from PIL import Image
    _apply_dark_style()
    obst = _resolve_obst(sim, obst_id)
    arr = _get_bndf_arr(obst, quantity, orientation)
    if t_end is None:
        t_end = float(obst.times[-1])
    n_frames = min(n_frames, 60)

    bbox_full = obst.bounding_box.as_list(reduced=False) if hasattr(obst, "bounding_box") and hasattr(obst.bounding_box, "as_list") else []
    xdir, ydir = _ORIENT_DIRS.get(orientation, ('y', 'z'))
    ext2d = _resolve_extent_and_dirs(bbox_full, xdir, ydir)

    pil_frames = []
    its = [obst.get_nearest_timestep(float(t)) for t in np.linspace(t_start, t_end, _frame_count(n_frames))]
    vmin, vmax = _shared_limits((arr[it] for it in its), vmin, vmax)
    for it in its:
        fig, ax = plt.subplots(figsize=(10, 7))
        kw: dict = dict(origin="lower", cmap=cmap, aspect="equal")
        if ext2d:
            kw["extent"] = _face_extent(obst, quantity, orientation, ext2d)
        if vmin is not None:
            kw["vmin"] = vmin
        if vmax is not None:
            kw["vmax"] = vmax
        im = _imshow(ax, arr[it].T, **kw)
        cb = fig.colorbar(im, ax=ax, orientation="horizontal", pad=0.12, shrink=0.8)
        cb.set_label(_bndf_label(obst, quantity), color="#d0d0e0")
        cb.ax.tick_params(colors="#8899aa")
        _apply_uniform_axes(ax, ext2d, xdir, ydir)
        ax.set_title(f"BNDF: {quantity} | t = {obst.times[it]:.1f} s", fontsize=14, color="#e94560")
        buf = _fig_to_raw_bytes(fig, 120)
        pil_frames.append(Image.open(buf).convert("RGB"))

    gif_buf = _make_gif(pil_frames, fps)
    oid_label = getattr(obst, "id", "") or obst_id
    return gif_buf, f"boundary_{_safe_filename(oid_label)}_{_safe_filename(quantity)}_animation.gif"


# ═════════════════════════════════════════════════════════════════════════════
#  DIRECTORY BROWSER
# ═════════════════════════════════════════════════════════════════════════════

def list_directory(path: str) -> dict:
    """List subdirectories and detect .smv files for the folder-picker UI."""
    import os
    path = normalise_case_path(path)
    if not path:
        # Return filesystem roots / home directory
        if os.name == "nt":
            import string
            drives = [f"{d}:\\" for d in string.ascii_uppercase
                      if os.path.exists(f"{d}:\\")]
            return {"path": "", "parent": "", "dirs": drives, "has_smv": False}
        else:
            path = os.path.expanduser("~")
    if not os.path.isdir(path):
        raise ValueError(f"Not a directory: {path}")

    dirs: list[str] = []
    smv_files: list[str] = []
    try:
        for entry in sorted(os.scandir(path), key=lambda e: e.name.lower()):
            try:
                if entry.is_dir() and not entry.name.startswith("."):
                    dirs.append(entry.name)
                elif entry.name.lower().endswith(".smv"):
                    smv_files.append(entry.name)
            except OSError:
                continue
    except PermissionError:
        pass
    # Flag sub-folders holding a case, directly or one level down (case/rundir/CHID.smv);
    # capped so a huge folder still lists fast
    def _holds_case(d, depth):
        try:
            entries = list(os.scandir(d))
        except OSError:
            return False
        if any(e.name.lower().endswith(".smv") for e in entries):
            return True
        if depth:
            subs = [e.path for e in entries if e.is_dir() and not e.name.startswith(".")
                    and e.name.lower() not in _SKIP_DIRS][:30]
            return any(_holds_case(s, depth - 1) for s in subs)
        return False

    case_dirs: list[str] = []
    if len(dirs) <= 400:
        case_dirs = [d for d in dirs if d.lower() not in _SKIP_DIRS and _holds_case(os.path.join(path, d), 1)]
    parent = os.path.dirname(path.rstrip(os.sep + "/"))
    return {"path": path, "parent": parent, "dirs": dirs, "has_smv": bool(smv_files),
            "smv_files": smv_files, "case_dirs": case_dirs}


# ═════════════════════════════════════════════════════════════════════════════
#  PLOT3D (PL3D) — 3D VOLUMETRIC DATA
# ═════════════════════════════════════════════════════════════════════════════

def get_plot3d_metadata(sim: fdsreader.Simulation) -> list[dict]:
    """Return metadata for the Plot3D collection.

    ``sim.data_3d`` is a single Plot3DCollection that always contains 5
    Plot3D objects (one per FDS quantity).  We check whether actual data
    exists by looking at subplots / times on the first element.
    """
    data_3d = getattr(sim, "data_3d", None)
    if data_3d is None:
        return []

    # Collection-level times (shared across all quantities)
    try:
        times = list(data_3d.times)
    except Exception:
        times = []

    # No timesteps → no PL3D data was written by FDS
    if not times:
        return []

    # Collection-level quantities list
    quantities = []
    try:
        for q in data_3d.quantities:
            qn = q.name if hasattr(q, "name") else str(q)
            qu = q.unit if hasattr(q, "unit") else ""
            quantities.append({"name": qn, "unit": qu})
    except Exception:
        # Fallback: iterate individual Plot3D objects
        for idx, p3d in enumerate(data_3d):
            q = getattr(p3d, "quantity", None)
            qn = q.name if q and hasattr(q, "name") else f"Qty {idx}"
            qu = q.unit if q and hasattr(q, "unit") else ""
            quantities.append({"name": qn, "unit": qu})

    n_meshes = 0
    try:
        n_meshes = len(data_3d[0].subplots)
    except Exception:
        pass

    return [{
        "index": 0,
        "n_timesteps": len(times),
        "times": [round(float(t), 3) for t in times],
        "quantities": quantities,
        "n_meshes": n_meshes,
    }]


def render_plot3d_cutplane(
    sim: fdsreader.Simulation,
    p3d_index: int = 0,
    time_idx: int = 0,
    quantity_idx: int = 0,
    axis: str = "z",
    position: Optional[float] = None,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    cmap: str = "jet",
    show_colorbar: bool = True,
    mask_obstructions: bool = True,
) -> dict:
    """Render a 2D cut-plane through Plot3D volumetric data.

    ``sim.data_3d`` is a Plot3DCollection where each element (indexed by
    ``quantity_idx``) is a Plot3D for one quantity.  ``p3d_index`` is kept
    for API compatibility but is unused — quantity selection is via
    ``quantity_idx``.
    """
    _apply_dark_style()
    p3d = sim.data_3d[quantity_idx]
    coords = None
    vol = None

    # Check that data actually exists
    if not p3d.subplots:
        raise ValueError(
            f"No Plot3D data for quantity index {quantity_idx}. "
            "Make sure the simulation has PL3D output."
        )

    # All meshes merged (no silent fallback to the first mesh, which drew one mesh as the domain)
    vol = LazyVolume(p3d)                   # only the frame drawn is merged
    coords = vol.coords

    if not np.prod(vol.shape):
        raise ValueError(
            f"Plot3D data could not be loaded for quantity {quantity_idx} "
            f"(shape: {vol.shape if vol is not None else 'None'})"
        )

    # vol shape: (n_t, nx, ny, nz) — each Plot3D has a single quantity
    if vol.ndim == 4:
        frame = _gas_frame(p3d, vol, time_idx, mask_obstructions)
    elif vol.ndim == 3:
        frame = vol
    else:
        raise ValueError(f"Unexpected Plot3D data shape: {vol.shape}")

    # Determine slice axis and position
    axis_map = {"x": 0, "y": 1, "z": 2}
    ax_idx = axis_map.get(axis.lower(), 2)
    if position is not None and coords is not None:
        ax_label = axis.lower()
        if isinstance(coords, dict) and ax_label in coords:
            coord_arr = np.array(coords[ax_label])
            slice_idx = int(np.argmin(np.abs(coord_arr - position)))
        else:
            slice_idx = frame.shape[ax_idx] // 2
    else:
        slice_idx = frame.shape[ax_idx] // 2

    # Extract 2D slice
    if ax_idx == 0:
        data_2d = frame[slice_idx, :, :]
        xlabel, ylabel = "y (m)", "z (m)"
        if coords and isinstance(coords, dict):
            extent = [coords['y'][0], coords['y'][-1], coords['z'][0], coords['z'][-1]]
        else:
            extent = None
    elif ax_idx == 1:
        data_2d = frame[:, slice_idx, :]
        xlabel, ylabel = "x (m)", "z (m)"
        if coords and isinstance(coords, dict):
            extent = [coords['x'][0], coords['x'][-1], coords['z'][0], coords['z'][-1]]
        else:
            extent = None
    else:
        data_2d = frame[:, :, slice_idx]
        xlabel, ylabel = "x (m)", "y (m)"
        if coords and isinstance(coords, dict):
            extent = [coords['x'][0], coords['x'][-1], coords['y'][0], coords['y'][-1]]
        else:
            extent = None

    fig, ax = plt.subplots(figsize=(10, 7))
    kw: dict[str, Any] = dict(origin="lower", cmap=cmap, aspect="equal")
    if extent:
        extent = [float(v) for v in extent]
        kw["extent"] = _pixel_extent(extent, data_2d.T)     # pixels centred on the grid nodes
    if vmin is not None:
        kw["vmin"] = vmin
    if vmax is not None:
        kw["vmax"] = vmax
    im = _imshow(ax, data_2d.T, **kw)
    solid = _solid_note(im, data_2d)
    if extent:
        ax.set_xlim(extent[0], extent[1])
        ax.set_ylim(extent[2], extent[3])
    at = (float(np.asarray(coords[axis.lower()])[slice_idx])
          if isinstance(coords, dict) and axis.lower() in coords else None)

    # Each Plot3D object has a single .quantity
    q = getattr(p3d, "quantity", None)
    qname = q.name if q and hasattr(q, "name") else f"Qty {quantity_idx}"
    qunit = q.unit if q and hasattr(q, "unit") else ""
    try:
        t_val = float(sim.data_3d.times[time_idx])
    except Exception:
        t_val = float(p3d.times[time_idx]) if time_idx < len(p3d.times) else 0

    if show_colorbar:
        cb = fig.colorbar(im, ax=ax, orientation="horizontal", pad=0.12, shrink=0.8)
        cb.set_label(f"{qname} ({qunit})", color="#d0d0e0")
        cb.ax.tick_params(colors="#8899aa")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    where = f"{axis} = {at:.3f} m" if at is not None else f"{axis} index {slice_idx}"
    if mask_obstructions and at is not None:
        _obst_outlines(ax, p3d, axis, at, t_val)
    ax.set_title(f"Plot3D: {qname} | {where} | t = {_fmt_t(t_val)} s{solid}",
                 fontsize=14, color="#e94560")
    return {"image_b64": fig_to_base64(fig), "time": t_val, "position": at}


# ═════════════════════════════════════════════════════════════════════════════
#  SMOKE3D (S3D) — VOLUMETRIC SMOKE DATA
# ═════════════════════════════════════════════════════════════════════════════

def get_smoke3d_metadata(sim: fdsreader.Simulation) -> list[dict]:
    """Return metadata for all Smoke3D data objects."""
    result: list[dict] = []
    s3d = getattr(sim, "smoke_3d", None)
    if not s3d:
        return result
    for idx, smoke in enumerate(s3d):
        qn = smoke.quantity.name if hasattr(smoke.quantity, "name") else str(smoke.quantity)
        qu = smoke.quantity.unit if hasattr(smoke.quantity, "unit") else ""
        times = list(getattr(smoke, "times", []))
        result.append({
            "index": idx,
            "quantity": qn,
            "unit": qu,
            "n_timesteps": len(times),
            "times": [round(float(t), 3) for t in times],
            "n_meshes": len(getattr(smoke, "subsmokes", [])),
        })
    return result


def _smoke3d_volume_and_coords(smoke) -> tuple:
    """Extract volumetric data and coordinate dict from a Smoke3D object.

    Returns (vol, coords) where vol has shape (n_times, nx, ny, nz) and
    coords is a dict with 'x', 'y', 'z' arrays (or None).
    """
    vol = LazyVolume(smoke)                 # all meshes, also on stretched grids; frames built on demand
    return vol, vol.coords


class LazyVolume:
    """volume_to_global(obj)[0] without building the whole run: vol[it] assembles frame `it` only
    (a 14-mesh, 623-frame Smoke3D merged at once is 4 GB float32 plus temporaries)."""
    ndim = 4

    def __init__(self, obj):
        self.obj = obj
        n_t = volume_n_t(obj)
        if n_t < 1:
            raise ValueError("No frames in this 3-D output")
        f0, self.coords = volume_frame(obj, 0)
        self.shape = (n_t,) + tuple(f0.shape)

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, it):
        if isinstance(it, (int, np.integer)):
            return volume_frame(self.obj, int(it))[0]
        raise TypeError("LazyVolume supports one frame index; use whole() for the full array")

    def blocks(self, max_bytes: int = 256 * 2 ** 20):
        """Yield (t0, frames t0.. as (k, nx, ny, nz) float32) for passes over every frame, a few hundred MB at a time."""
        full = self.whole()                 # fdsreader's own merge when it fits (fast on uniform meshes)
        if full is not None:
            yield 0, full
            return
        subs = list(getattr(self.obj, "subsmokes", None) or getattr(self.obj, "subplots", None) or [])
        k = max(1, int(max_bytes // (4 * int(np.prod(self.shape[1:])))))
        for t0 in range(0, self.shape[0], k):
            vol, _ = _assemble_pieces(_volume_pieces(subs, slice(t0, t0 + k)), 3, dtype=np.float32)
            yield t0, vol

    def whole(self):
        """The full (n_t, nx, ny, nz) array if it fits the cache budget, else None."""
        if int(np.prod(self.shape)) * 4 > _GLOBAL_CACHE_BYTES:
            return None
        return volume_to_global(self.obj)[0]


SOLID_COLOR = "#8c8c8c"


def _fmt_t(t) -> str:
    """Output time for titles and labels: one decimal, two when needed (Plot3D at 2.01 s read as 2.0 s)."""
    s = f"{float(t):.2f}"
    return s[:-1] if s.endswith("0") else s


def _visible_at(sub, t: float) -> bool:
    """Is a sub-obstruction present at time t (HIDE_OBST / SHOW_OBST events up to t; as _visible_steps)."""
    show, hide = list(getattr(sub, "show_times", []) or []), list(getattr(sub, "hide_times", []) or [])
    if not show and not hide:
        return True
    ev = sorted([(float(x), 0, True) for x in show] + [(float(x), 1, False) for x in hide])
    vis = True
    for tt, _, v in ev:
        if tt <= t + 1e-6:
            vis = v
    return vis


def _solid_nodes(obj, coords: dict, t: float) -> np.ndarray | None:
    """(nx, ny, nz) True where a merged Plot3D / Smoke3D node lies strictly inside an obstruction present at
    time t (grid-snapped bounds from the .smv indices). FDS writes ambient / zero values there, which the cut
    planes drew as if they were gas. Nodes on obstruction faces keep their (gas-averaged) values."""
    if not isinstance(coords, dict):
        return None
    cs = [np.asarray(coords[d], float) for d in "xyz"]
    shape = tuple(len(c) for c in cs)
    grid = tuple((len(c), round(float(c[0]), 6), round(float(c[-1]), 6)) for c in cs) if all(len(c) for c in cs) else shape
    gkey = (id(obj), grid)                  # merged grid, or one mesh's own grid (volume statistics)
    hit = _SOLID_GEOM.get(gkey)
    if hit is None or hit[0] is not obj:
        hit = (obj, grid, _solid_boxes(obj, cs, gkey))
        _SOLID_GEOM[gkey] = hit
        if len(_SOLID_GEOM) > 256:
            _SOLID_GEOM.pop(next(iter(_SOLID_GEOM)))
    boxes = hit[2]
    if not boxes:
        return None
    static = [sel for sub, sel in boxes if sub is None]
    vis = tuple(_visible_at(sub, t) for sub, _ in boxes if sub is not None)
    key = vis
    masks = _SOLID_MASKS.setdefault(gkey, {})
    if key not in masks:
        mask = np.zeros(shape, dtype=bool)
        dyn = iter(vis)
        for sub, sel in boxes:
            if sub is None or next(dyn):
                mask[np.ix_(*sel)] = True
        masks[key] = mask if mask.any() else None
        if len(masks) > 64:
            masks.pop(next(iter(masks)))
    return masks[key]


_SOLID_GEOM: dict = {}
_SOLID_MASKS: dict = {}


def _solid_boxes(obj, cs, gkey) -> list:
    """[(sub or None if never hidden/shown, (ix, iy, iz) merged-grid node indices strictly inside)] per sub-obstruction."""
    subs = list(getattr(obj, "subsmokes", None) or getattr(obj, "subplots", None) or [])
    _SOLID_MASKS.pop(gkey, None)
    out = []
    seen = set()
    for s in subs:
        mesh = s.mesh
        if mesh.id in seen:
            continue
        seen.add(mesh.id)
        sos = ([so for obst in mesh.obstructions for so in obst._subobstructions.get(mesh.id, [])] if MASK_FIXED
               else [obst[mesh] for obst in mesh.obstructions])
        mcs = {d: np.asarray(mesh.coordinates[d], float) for d in "xyz"}
        tols = {d: 1e-6 + 1e-3 * (float(np.min(np.diff(mc))) if len(mc) > 1 else 0.0) for d, mc in mcs.items()}
        for sub in sos:
            sel = []
            for k, d in enumerate("xyz"):
                i1, i2 = sub.bound_indices[d]
                mc = mcs[d]
                x1, x2 = float(mc[i1]), float(mc[min(i2, len(mc) - 1)])
                sel.append(np.where((cs[k] > x1 + tols[d]) & (cs[k] < x2 - tols[d]))[0])
            if all(len(x) for x in sel):
                dynamic = bool(list(getattr(sub, "show_times", []) or []) or list(getattr(sub, "hide_times", []) or []))
                out.append((sub if dynamic else None, tuple(sel)))
    return out


def _gas_frame(obj, vol, it: int, mask: bool = True) -> np.ndarray:
    """Frame `it` of a LazyVolume (or full array) with nodes inside obstructions set to NaN when mask is set."""
    frame = vol[int(it)]
    if not mask:
        return frame
    try:
        t = float(np.asarray(obj.times)[int(it)])
        solid = _solid_nodes(obj, vol.coords if hasattr(vol, "coords") else None, t)
    except Exception:
        solid = None
    if solid is None or solid.shape != frame.shape:
        return frame
    return np.where(solid, np.float32(np.nan), frame)


def _obst_outlines(ax, obj, axis: str, at: float, t: float) -> None:
    """Outline, at their grid-snapped bounds, the obstructions the cut plane passes through (the grey node
    cells stop half a cell inside: FDS writes gas-averaged values on obstruction faces)."""
    from matplotlib.patches import Rectangle
    a = axis.lower()
    ka = "xyz".index(a)
    d1, d2 = [d for d in "xyz" if d != a]
    seen, boxes = set(), set()
    for s in list(getattr(obj, "subsmokes", None) or getattr(obj, "subplots", None) or []):
        mesh = s.mesh
        if mesh.id in seen:
            continue
        seen.add(mesh.id)
        sos = ([so for obst in mesh.obstructions for so in obst._subobstructions.get(mesh.id, [])] if MASK_FIXED
               else [obst[mesh] for obst in mesh.obstructions])
        for sub in sos:
            if not _visible_at(sub, t):
                continue
            b = {}
            for d in "xyz":
                i1, i2 = sub.bound_indices[d]
                mc = np.asarray(mesh.coordinates[d], float)
                b[d] = (float(mc[i1]), float(mc[min(i2, len(mc) - 1)]))
            lo, hi = b["xyz"[ka]]
            if not (lo - 1e-6 < at < hi + 1e-6) or b[d1][1] <= b[d1][0] or b[d2][1] <= b[d2][0]:
                continue
            boxes.add((round(b[d1][0], 6), round(b[d1][1], 6), round(b[d2][0], 6), round(b[d2][1], 6)))
    for x0, x1, y0, y1 in boxes:
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="#e0e0e0", lw=0.8, zorder=5))


def _solid_note(im, data) -> str:
    """Grey for masked solids; returns a title note when the plane holds any."""
    try:
        im.cmap.set_bad(SOLID_COLOR)
    except Exception:
        pass
    return " | grey = solid" if np.isnan(np.asarray(data, float)).any() else ""


def _smoke3d_clip(smoke, qname: str, data) -> str:
    """Colorbar note when the view reaches the value FDS clipped Smoke3D HRRPUV / temperature at
    (smvv.f90: MIN(HRRPUV_MAX_SMV, ...), default 1200 kW/m3; TEMP_MAX_SMV, default 2000 C)."""
    try:
        sc = getattr(smoke.subsmokes[0], "_s3d_scale", None) or {}
        hi = sc.get("hi")
        if sc.get("kind") in ("density", "max", "opacity") or hi is None:
            return ""
        top = float(np.nanmax(np.asarray(data, float)))
        if top < float(hi) - 1e-3 * abs(float(hi)) - 1e-9:
            return ""
        name = "HRRPUV_MAX_SMV" if "HRRPUV" in qname.upper() else "TEMP_MAX_SMV"
        return f"\nFDS clips Smoke3D {qname} at {float(hi):g} ({name} on &DUMP): higher values show as {float(hi):g}"
    except Exception:
        return ""


def _smoke3d_cut(frame: np.ndarray, coords: dict | None, axis: str,
                 position: float | None) -> tuple:
    """Slice a 3-D frame along *axis* at *position*.

    Returns (data_2d, extent, xdir, ydir, actual_position).
    """
    axis_map = {"x": 0, "y": 1, "z": 2}
    dir_pairs = {"x": ("y", "z"), "y": ("x", "z"), "z": ("x", "y")}
    ax_idx = axis_map.get(axis.lower(), 2)
    xdir, ydir = dir_pairs.get(axis.lower(), ("x", "y"))

    # Find slice index
    if position is not None and coords is not None:
        ax_label = axis.lower()
        if isinstance(coords, dict) and ax_label in coords:
            coord_arr = np.array(coords[ax_label])
            slice_idx = int(np.argmin(np.abs(coord_arr - position)))
            actual_pos = float(coord_arr[slice_idx])
        else:
            slice_idx = frame.shape[ax_idx] // 2
            actual_pos = float(slice_idx)
    else:
        slice_idx = frame.shape[ax_idx] // 2
        if coords is not None and isinstance(coords, dict) and axis.lower() in coords:
            actual_pos = float(np.array(coords[axis.lower()])[slice_idx])
        else:
            actual_pos = float(slice_idx)

    # Extract 2-D plane
    if ax_idx == 0:
        data_2d = frame[slice_idx, :, :]
    elif ax_idx == 1:
        data_2d = frame[:, slice_idx, :]
    else:
        data_2d = frame[:, :, slice_idx]

    # Build physical extent [xmin, xmax, ymin, ymax]
    extent: list = []
    if coords is not None and isinstance(coords, dict):
        xc = np.array(coords.get(xdir, []))
        yc = np.array(coords.get(ydir, []))
        if xc.size > 0 and yc.size > 0:
            extent = [float(xc[0]), float(xc[-1]), float(yc[0]), float(yc[-1])]

    return data_2d, extent, xdir, ydir, actual_pos


def _smoke3d_names(smoke) -> tuple:
    qname = smoke.quantity.name if hasattr(smoke.quantity, "name") else "Smoke3D"
    qunit = smoke.quantity.unit if hasattr(smoke.quantity, "unit") else ""
    return qname, qunit


def _s3d_cbar(fig, im, ax, smoke, qname, qunit, data, **kw):
    cb = fig.colorbar(im, ax=ax, **kw)
    cb.set_label((f"{qname} ({qunit})" if qunit else qname) + _smoke3d_clip(smoke, qname, data), color="#d0d0e0")
    cb.ax.tick_params(colors="#8899aa")
    return cb


def render_smoke3d_cutplane(
    sim: fdsreader.Simulation,
    smoke_index: int = 0,
    time_idx: int = 0,
    axis: str = "z",
    position: Optional[float] = None,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    cmap: str = "hot",
    show_colorbar: bool = True,
    mask_obstructions: bool = True,
) -> dict:
    """Render a 2D cut-plane through Smoke3D data."""
    _apply_dark_style()
    smoke = sim.smoke_3d[smoke_index]
    vol, coords = _smoke3d_volume_and_coords(smoke)

    frame = _gas_frame(smoke, vol, time_idx, mask_obstructions)
    data_2d, extent, xdir, ydir, actual_pos = _smoke3d_cut(frame, coords, axis, position)

    fig, ax = plt.subplots(figsize=(10, 7))
    kw: dict[str, Any] = dict(origin="lower", cmap=cmap, aspect="equal")
    if extent:
        kw["extent"] = _pixel_extent(extent, data_2d.T)
    if vmin is not None:
        kw["vmin"] = vmin
    if vmax is not None:
        kw["vmax"] = vmax
    im = _imshow(ax, data_2d.T, **kw)
    solid = _solid_note(im, data_2d)

    qname, qunit = _smoke3d_names(smoke)
    t_val = smoke.times[time_idx] if time_idx < len(smoke.times) else 0

    if mask_obstructions:
        _obst_outlines(ax, smoke, axis, actual_pos, float(t_val))
    if show_colorbar:
        _s3d_cbar(fig, im, ax, smoke, qname, qunit, data_2d, orientation="horizontal", pad=0.12, shrink=0.8)
    if extent:
        _apply_uniform_axes(ax, extent, xdir, ydir)
    else:
        ax.set_xlabel(f"{xdir} (m)")
        ax.set_ylabel(f"{ydir} (m)")
    ax.set_title(f"Smoke3D: {qname} | {axis}={actual_pos:.2f} | t={_fmt_t(t_val)} s{solid}",
                 fontsize=14, color="#e94560")
    return {"image_b64": fig_to_base64(fig), "actual_time": float(t_val)}


def render_smoke3d_multi(
    sim: fdsreader.Simulation,
    smoke_index: int = 0,
    timesteps_s: list[float] | None = None,
    axis: str = "z",
    position: Optional[float] = None,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    cmap: str = "hot",
    mask_obstructions: bool = True,
) -> dict:
    """Render a multi-timestep panel grid for Smoke3D data."""
    _apply_dark_style()
    smoke = sim.smoke_3d[smoke_index]
    vol, coords = _smoke3d_volume_and_coords(smoke)

    if not timesteps_s:
        timesteps_s = [0.0]
    qname, qunit = _smoke3d_names(smoke)

    # Pre-compute frames
    frames_data: list[tuple] = []
    actual_pos = 0.0
    for tv in timesteps_s:
        it = int(np.argmin(np.abs(np.array(smoke.times) - tv)))
        frame = _gas_frame(smoke, vol, it, mask_obstructions)
        data_2d, extent, xdir, ydir, actual_pos = _smoke3d_cut(frame, coords, axis, position)
        frames_data.append((data_2d.T, extent, xdir, ydir, it))

    n = len(frames_data)
    fig, axs, cols, rows = _multi_grid(n, frames_data[0][1])

    finite = [fd[0][np.isfinite(fd[0])] for fd in frames_data]
    g_vmin = vmin if vmin is not None else float(min((f.min() for f in finite if f.size), default=0.0))
    g_vmax = vmax if vmax is not None else float(max((f.max() for f in finite if f.size), default=1.0))
    g_vmin, g_vmax = _shared_norm_limits(g_vmin, g_vmax)

    im = None
    solid = ""
    for i, (d2d, ext, xd, yd, it) in enumerate(frames_data):
        r, c = divmod(i, cols)
        ax = axs[r][c]
        kw: dict[str, Any] = dict(origin="lower", cmap=cmap, aspect="equal",
                                  vmin=g_vmin, vmax=g_vmax)
        if ext:
            kw["extent"] = _pixel_extent(ext, d2d)
        im = _imshow(ax, d2d, **kw)
        solid = _solid_note(im, d2d) or solid
        if mask_obstructions:
            _obst_outlines(ax, smoke, axis, actual_pos, float(smoke.times[it]))
        ax.set_title(f"t = {_fmt_t(smoke.times[it])} s", fontsize=11, color="#53d8fb")
        if ext:
            _apply_uniform_axes(ax, ext, xd, yd)
        else:
            ax.set_xlabel(f"{xd} (m)")
            ax.set_ylabel(f"{yd} (m)")

    for i in range(n, rows * cols):
        r, c = divmod(i, cols)
        axs[r][c].set_visible(False)

    fig.suptitle(f"Smoke3D: {qname} | {axis}={actual_pos:.2f}{solid}", fontsize=15, color="#e94560")
    if im is not None:
        allv = np.concatenate([f for f in finite if f.size]) if any(f.size for f in finite) else np.zeros(1)
        _s3d_cbar(fig, im, axs.ravel().tolist(), smoke, qname, qunit, allv,
                  orientation="horizontal", fraction=0.05, aspect=40)
    return {"image_b64": fig_to_base64(fig, 110)}


def render_smoke3d_animation_frames(
    sim: fdsreader.Simulation,
    smoke_index: int = 0,
    t_start: float = 0.0,
    t_end: Optional[float] = None,
    n_frames: int = 20,
    axis: str = "z",
    position: Optional[float] = None,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    cmap: str = "hot",
    mask_obstructions: bool = True,
) -> list[dict]:
    """Return list of { time, image_b64 } dicts for Smoke3D animation."""
    _apply_dark_style()
    smoke = sim.smoke_3d[smoke_index]
    vol, coords = _smoke3d_volume_and_coords(smoke)

    times = np.array(smoke.times)
    if t_end is None:
        t_end = float(times[-1])
    n_frames = min(n_frames, 60)

    qname, qunit = _smoke3d_names(smoke)
    frames: list[dict] = []

    its = [int(np.argmin(np.abs(times - t))) for t in np.linspace(t_start, t_end, _frame_count(n_frames))]
    cuts = {it: _smoke3d_cut(_gas_frame(smoke, vol, it, mask_obstructions), coords, axis, position)
            for it in dict.fromkeys(its)}
    vmin, vmax = _shared_limits((cuts[it][0] for it in its), vmin, vmax)
    for it in its:
        data_2d, extent, xdir, ydir, actual_pos = cuts[it]

        fig, ax = plt.subplots(figsize=(10, 7))
        kw: dict[str, Any] = dict(origin="lower", cmap=cmap, aspect="equal")
        if extent:
            kw["extent"] = _pixel_extent(extent, data_2d.T)
        if vmin is not None:
            kw["vmin"] = vmin
        if vmax is not None:
            kw["vmax"] = vmax
        im = _imshow(ax, data_2d.T, **kw)
        solid = _solid_note(im, data_2d)
        if mask_obstructions:
            _obst_outlines(ax, smoke, axis, actual_pos, float(times[it]))
        _s3d_cbar(fig, im, ax, smoke, qname, qunit, data_2d, orientation="horizontal", pad=0.12, shrink=0.8)
        if extent:
            _apply_uniform_axes(ax, extent, xdir, ydir)
        else:
            ax.set_xlabel(f"{xdir} (m)")
            ax.set_ylabel(f"{ydir} (m)")
        ax.set_title(f"Smoke3D: {qname} | {axis}={actual_pos:.2f} | t={_fmt_t(times[it])} s{solid}",
                     fontsize=14, color="#e94560")
        frames.append({"time": float(times[it]), "image_b64": fig_to_base64(fig, 90)})
    return frames


def _point_series(obj, xyz, n_t: int):
    """(values over all frames, node (x, y, z)) at the node nearest xyz of the mesh holding xyz (the mesh placed
    last, as _assemble_pieces lets it overwrite interfaces). Reads that mesh only: building every merged frame
    for one point took 274 s on a 10-mesh case, and between a coarse mesh's nodes the merge only interpolates.
    None if no mesh holds the point."""
    subs = list(getattr(obj, "subsmokes", None) or getattr(obj, "subplots", None) or [])
    best = None
    for s in subs:
        cs = [np.asarray(s.mesh.coordinates[d], float) for d in "xyz"]
        tol = [1e-6 + 1e-3 * (float(np.min(np.diff(c))) if len(c) > 1 else 0.0) for c in cs]
        if all(c[0] - t <= p <= c[-1] + t for c, t, p in zip(cs, tol, xyz)):
            key = tuple(float(c[0]) for c in cs)
            if best is None or key > best[0]:
                best = (key, s, cs, tol)
    if best is None:
        return None
    _, s, cs, tol = best
    ijk = [int(np.argmin(np.abs(c - p))) for c, p in zip(cs, xyz)]
    data = s.data
    if data.ndim != 4 or any(data.shape[k + 1] != len(cs[k]) for k in range(3)):
        return None
    return (np.asarray(data[:n_t, ijk[0], ijk[1], ijk[2]], dtype=float),
            tuple(float(c[i]) for c, i in zip(cs, ijk)))


def _plane_dirs(axis: str) -> tuple:
    return {"x": ("y", "z"), "y": ("x", "z"), "z": ("x", "y")}.get(axis.lower(), ("x", "y"))


def render_smoke3d_profile(
    sim: fdsreader.Simulation,
    smoke_index: int = 0,
    time_idx: int = 0,
    axis: str = "z",
    position: Optional[float] = None,
    profile_direction: str = "x",
    profile_position: Optional[float] = None,
    mask_obstructions: bool = True,
) -> dict:
    """Extract a 1-D profile line from a Smoke3D cut-plane. profile_position None = middle of the domain."""
    _apply_dark_style()
    smoke = sim.smoke_3d[smoke_index]
    vol, coords = _smoke3d_volume_and_coords(smoke)

    frame = _gas_frame(smoke, vol, time_idx, mask_obstructions)
    data_2d, extent, xdir, ydir, actual_pos = _smoke3d_cut(frame, coords, axis, position)

    qname, qunit = _smoke3d_names(smoke)
    t_val = smoke.times[time_idx] if time_idx < len(smoke.times) else 0

    # data_2d has shape (n_xdir, n_ydir) before transpose
    if coords is not None and isinstance(coords, dict):
        xc = np.array(coords.get(xdir, []))
        yc = np.array(coords.get(ydir, []))
    else:
        xc = np.arange(data_2d.shape[0], dtype=float)
        yc = np.arange(data_2d.shape[1], dtype=float)

    if profile_direction not in (xdir, ydir):
        raise ValueError(f"Profile direction {profile_direction} does not lie in the {axis}-plane "
                         f"(choose {xdir} or {ydir})")
    # the line runs along the other in-plane direction, at profile_direction = profile_position
    if profile_direction == xdir:
        pc = xc
        idx = int(np.argmin(np.abs(xc - profile_position))) if profile_position is not None else len(xc) // 2
        prof, coord, xlabel = data_2d[idx, :], yc, f"{ydir} (m)"
    else:
        pc = yc
        idx = int(np.argmin(np.abs(yc - profile_position))) if profile_position is not None else len(yc) // 2
        prof, coord, xlabel = data_2d[:, idx], xc, f"{xdir} (m)"
    at = float(pc[idx])
    if not np.isfinite(prof).any():
        raise ValueError(f"The line {profile_direction} = {at:.3f} m on the {axis} = {actual_pos:.3f} m plane "
                         "lies inside an obstruction")

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(coord, prof, color="#53d8fb", lw=2, marker="o" if len(coord) <= 40 else None, ms=3)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(f"{qname} ({qunit})" if qunit else qname)
    gap = " | gaps = solid" if np.isnan(prof).any() else ""
    ax.set_title(f"Smoke3D: {qname} profile | {axis}={actual_pos:.2f}, "
                 f"{profile_direction}={at:.2f} | t={_fmt_t(t_val)} s{gap}",
                 fontsize=14, color="#e94560")
    ax.grid(True, alpha=0.3)
    if len(coord):
        ax.set_xlim(float(coord[0]), float(coord[-1]))
    clip = _smoke3d_clip(smoke, qname, prof)
    if clip:
        ax.text(0.01, 0.98, clip.strip(), transform=ax.transAxes, va="top", fontsize=9, color="#ffcc66")
    return {"image_b64": fig_to_base64(fig), "actual_time": float(t_val), "profile_position": at}


def render_smoke3d_timeseries(
    sim: fdsreader.Simulation,
    smoke_index: int = 0,
    axis: str = "z",
    position: Optional[float] = None,
    point: dict[str, float] | None = None,
    mask_obstructions: bool = True,
) -> dict:
    """Extract and plot a time-series at a specific point in Smoke3D data (missing coordinates = domain middle)."""
    _apply_dark_style()
    smoke = sim.smoke_3d[smoke_index]
    vol, coords = _smoke3d_volume_and_coords(smoke)

    xdir, ydir = _plane_dirs(axis)
    xc = np.array(coords.get(xdir, [])) if isinstance(coords, dict) else np.array([])
    yc = np.array(coords.get(ydir, [])) if isinstance(coords, dict) else np.array([])

    point = {k: v for k, v in (point or {}).items() if v is not None}
    v0 = point.get(xdir, float(xc[len(xc) // 2]) if xc.size > 0 else 0)
    v1 = point.get(ydir, float(yc[len(yc) // 2]) if yc.size > 0 else 0)
    i0 = int(np.argmin(np.abs(xc - v0))) if xc.size > 0 else 0
    i1 = int(np.argmin(np.abs(yc - v1))) if yc.size > 0 else 0
    a0 = float(xc[i0]) if xc.size else float(i0)
    a1 = float(yc[i1]) if yc.size else float(i1)

    times = np.asarray(smoke.times, float)
    ts_values = []
    actual_pos = _smoke3d_cut(np.zeros(vol.shape[1:], np.float32), coords, axis, position)[4]
    p3 = {xdir: v0, ydir: v1, axis.lower(): position if position is not None else actual_pos}
    direct = _point_series(smoke, (p3["x"], p3["y"], p3["z"]), vol.shape[0])
    if direct is not None:
        direct, node = direct
        p3 = dict(zip("xyz", node))
        a0, a1, actual_pos = p3[xdir], p3[ydir], p3[axis.lower()]
    if direct is None:
        full = vol.whole()                  # every frame is needed; one merge when it fits in memory
        frames = None if full is not None else (f for _, b in vol.blocks() for f in b)   # too large: blocks
    else:                                   # one mesh's own node: no merged frames needed (a 10-mesh case took 274 s)
        ts_values = list(direct)
        if mask_obstructions:
            ijk = [int(np.argmin(np.abs(np.asarray(coords[d]) - p3[d]))) for d in "xyz"]
            for ti in range(len(ts_values)):
                solid = _solid_nodes(smoke, coords, float(times[ti]))
                if solid is not None and solid[tuple(ijk)]:
                    ts_values[ti] = np.nan
    for ti in range(vol.shape[0] if direct is None else 0):
        frame = next(frames) if full is None else full[ti]
        if mask_obstructions:
            solid = _solid_nodes(smoke, coords, float(times[ti]))
            if solid is not None and solid.shape == frame.shape:
                frame = np.where(solid, np.float32(np.nan), frame)
        data_2d, _, _, _, _ = _smoke3d_cut(frame, coords, axis, position)
        ts_values.append(float(data_2d[min(i0, data_2d.shape[0] - 1), min(i1, data_2d.shape[1] - 1)]))
    ts_values = np.asarray(ts_values)
    if not np.isfinite(ts_values).any():
        raise ValueError(f"({xdir}={a0:.3f}, {ydir}={a1:.3f}) on the {axis} = {actual_pos:.3f} m plane lies "
                         "inside an obstruction for the whole run")

    qname, qunit = _smoke3d_names(smoke)

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(times[:len(ts_values)], ts_values, color="#e94560", lw=1.5,
            marker="o" if len(ts_values) <= 40 else None, ms=3)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel(f"{qname} ({qunit})" if qunit else qname)
    ax.set_title(f"Smoke3D: {qname} at ({xdir}={a0:.2f}, {ydir}={a1:.2f}, {axis}={actual_pos:.2f}) m",
                 fontsize=14, color="#e94560")
    ax.grid(True, alpha=0.3)
    clip = _smoke3d_clip(smoke, qname, ts_values)
    if clip:
        ax.text(0.01, 0.98, clip.strip(), transform=ax.transAxes, va="top", fontsize=9, color="#ffcc66")
    return {"image_b64": fig_to_base64(fig), "point": {xdir: a0, ydir: a1, axis: actual_pos}}


# ═════════════════════════════════════════════════════════════════════════════
#  PARTICLES (PART) — LAGRANGIAN PARTICLE DATA
# ═════════════════════════════════════════════════════════════════════════════

def get_particle_metadata(sim: fdsreader.Simulation) -> list[dict]:
    """Return metadata for all particle classes."""
    result: list[dict] = []
    parts = getattr(sim, "particles", None)
    if not parts:
        return result
    all_times = [round(float(t), 3) for t in getattr(parts, "times", [])]
    for idx, p in enumerate(parts):
        quantities = []
        for q in getattr(p, "quantities", []):
            qn = q.name if hasattr(q, "name") else str(q)
            qu = q.unit if hasattr(q, "unit") else ""
            quantities.append({"name": qn, "unit": qu})
        positions = getattr(p, "positions", [])
        n_timesteps = len(positions)
        first = next((i for i, x in enumerate(positions) if len(x)), 0)
        result.append({
            "index": idx,
            "class_name": getattr(p, "class_name", f"Class_{idx}"),
            "quantities": quantities,
            "n_timesteps": n_timesteps,
            "times": all_times[:n_timesteps],
            "first_frame": first,
            "color": list(getattr(p, "color", (1, 0, 0))),
        })
    return result


def render_particle_scatter(
    sim: fdsreader.Simulation,
    class_index: int = 0,
    time_idx: int = 0,
    plane: str = "xy",
    color_quantity: Optional[str] = None,
    cmap: str = "jet",
    show_colorbar: bool = True,
) -> dict:
    """Render 2D scatter of particle positions at a given timestep."""
    _apply_dark_style()
    part = sim.particles[class_index]
    positions = part.positions
    time_idx = _part_frame(positions, time_idx)
    t = _part_time(sim, time_idx)

    pos = positions[time_idx]  # shape (n_particles, 3)
    if len(pos) == 0:
        return _no_particles(positions, time_idx, t, sim)

    plane_map = {
        "xy": (0, 1, "x (m)", "y (m)"),
        "xz": (0, 2, "x (m)", "z (m)"),
        "yz": (1, 2, "y (m)", "z (m)"),
    }
    i0, i1, xlabel, ylabel = plane_map.get(plane.lower(), (0, 1, "x (m)", "y (m)"))

    fig, ax = plt.subplots(figsize=(10, 7))
    scatter_kw: dict = dict(s=3, alpha=0.6)

    if color_quantity and hasattr(part, "data"):
        data = part.data
        if color_quantity in data and time_idx < len(data[color_quantity]):
            c_data = data[color_quantity][time_idx]
            sc = ax.scatter(pos[:, i0], pos[:, i1], c=c_data, cmap=cmap, **scatter_kw)
            if show_colorbar:
                cb = fig.colorbar(sc, ax=ax, orientation="horizontal", pad=0.12, shrink=0.8)
                cb.set_label(_part_label(part, color_quantity), color="#d0d0e0")
                cb.ax.tick_params(colors="#8899aa")
        else:
            ax.scatter(pos[:, i0], pos[:, i1], color="#53d8fb", **scatter_kw)
    else:
        ax.scatter(pos[:, i0], pos[:, i1], color="#53d8fb", **scatter_kw)

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    cname = getattr(part, "class_name", f"Class {class_index}")
    ax.set_title(f"Particles: {cname} | n={len(pos)} | t={t:.1f} s",
                 fontsize=14, color="#e94560")
    ax.grid(True, alpha=0.2)
    return {"image_b64": fig_to_base64(fig), "n_particles": len(pos), "time": t}


def _part_label(pc, quantity: str) -> str:
    """'QUANTITY (unit)' from the particle class quantities (the plots showed the bare name)."""
    for q in getattr(pc, "quantities", []) or []:
        if getattr(q, "name", None) == quantity and getattr(q, "unit", ""):
            return f"{quantity} ({q.unit})"
    return str(quantity)


def _part_frame(positions, time_idx) -> int:
    """Validate a particle output index."""
    n = len(positions)
    if n == 0:
        raise ValueError("This particle class has no output frames")
    if not 0 <= int(time_idx) < n:
        raise ValueError(f"Time index {time_idx} out of range (0-{n - 1})")
    return int(time_idx)


def _part_time(sim, i) -> float:
    times = getattr(sim.particles, "times", [])
    return float(times[i]) if i < len(times) else 0.0


def _no_particles(positions, it, t, sim, figsize=(10, 7)) -> dict:
    """Placeholder figure for an output time without particles, naming the first time that has some."""
    first = next((i for i, x in enumerate(positions) if len(x)), None)
    if first is None:
        hint = "\nthis class has no particles at any output time"
    elif first > it:
        hint = f"\nfirst particles at t = {_part_time(sim, first):.1f} s (index {first})"
    else:
        hint = ""
    fig, ax = plt.subplots(figsize=figsize)
    ax.text(0.5, 0.5, f"No particles at t = {t:.1f} s{hint}", ha="center",
            va="center", color="#888", fontsize=16, transform=ax.transAxes)
    ax.set_xticks([]); ax.set_yticks([])
    return {"image_b64": fig_to_base64(fig), "n_particles": 0, "time": t}


def render_particle_histogram(
    sim: fdsreader.Simulation,
    class_index: int = 0,
    quantity: str = "",
    time_idx: int = 0,
    bins: int = 50,
) -> dict:
    """Render histogram of a particle quantity at a timestep."""
    _apply_dark_style()
    part = sim.particles[class_index]
    data = getattr(part, "data", {})
    if quantity not in data:
        raise ValueError(f"Quantity '{quantity}' not found in particle data")
    time_idx = _part_frame(data[quantity], time_idx)
    t = _part_time(sim, time_idx)
    vals = data[quantity][time_idx]
    if len(vals) == 0:
        return _no_particles(part.positions, time_idx, t, sim, figsize=(10, 6))

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(vals, bins=bins, color="#53d8fb", edgecolor="#1a1a2e", alpha=0.8)
    ax.set_xlabel(_part_label(part, quantity))
    ax.set_ylabel("Count")
    cname = getattr(part, "class_name", f"Class {class_index}")
    ax.set_title(f"Particle Histogram: {cname} — {quantity} | t={t:.1f} s",
                 fontsize=14, color="#e94560")
    ax.grid(True, alpha=0.3)
    return {"image_b64": fig_to_base64(fig), "n_particles": len(vals), "time": t}


# ═════════════════════════════════════════════════════════════════════════════
#  ISOSURFACES (ISOF) — ISO-CONTOUR DATA
# ═════════════════════════════════════════════════════════════════════════════

def get_isosurface_metadata(sim: fdsreader.Simulation) -> list[dict]:
    """Return metadata for all isosurface data objects."""
    result: list[dict] = []
    isos = getattr(sim, "isosurfaces", None)
    if not isos:
        return result
    for idx, iso in enumerate(isos):
        qn = iso.quantity.name if hasattr(iso, "quantity") and hasattr(iso.quantity, "name") else f"Iso {idx}"
        qu = iso.quantity.unit if hasattr(iso, "quantity") and hasattr(iso.quantity, "unit") else ""
        times = list(getattr(iso, "times", []))[:iso_frame_count(iso)]
        result.append({
            "index": idx,
            "quantity": qn,
            "unit": qu,
            "n_timesteps": len(times),
            "times": [round(float(t), 3) for t in times],
            "has_color_data": getattr(iso, "has_color_data", False),
            "first_frame": iso_first_frame(iso),
        })
    return result


def iso_levels(iso) -> list:
    """The ISOF VALUE(:) levels in order (fdsreader keeps one list per mesh)."""
    lv = getattr(iso, "levels", None)
    try:
        arr = np.asarray(lv, dtype=float)
        return [float(v) for v in (arr[0] if arr.ndim > 1 else arr)]
    except Exception:
        return []


def iso_frame_count(iso) -> int:
    """Number of isosurface frames with vertex data.

    fdsreader can report more entries in ``iso.times`` than frames actually
    loaded (the time list is appended again when vertices are read), so the
    usable count is the shortest per-mesh vertex list.
    """
    try:
        return int(min(len(v) for v in iso.vertices.values()))
    except Exception:
        return len(getattr(iso, "times", []))


def iso_first_frame(iso) -> int:
    """Index of the first frame in which the isosurface exists in any mesh (0 if none or unknown)."""
    try:
        n = iso_frame_count(iso)
        for i in range(n):
            if any(len(v[i]) for v in iso.vertices.values()):
                return i
    except Exception:
        pass
    return 0


def render_isosurface_scatter(
    sim: fdsreader.Simulation,
    iso_index: int = 0,
    time_idx: int = 0,
    plane: str = "xy",
    cmap: str = "hot",
    show_colorbar: bool = True,
) -> dict:
    """Render a 2D projection of isosurface vertex positions."""
    _apply_dark_style()
    iso = sim.isosurfaces[iso_index]
    n_frames = iso_frame_count(iso)
    it = max(0, min(int(time_idx), n_frames - 1))
    t = float(iso.times[it]) if it < len(iso.times) else 0.0

    try:
        result = iso.to_global(it)          # fdsreader expects the output index
        if isinstance(result, tuple):
            vertices = result[0]  # global vertex array
            tris = result[1] if len(result) > 1 else None    # triangles per level
            color_data = result[2] if len(result) > 2 else None
        else:
            vertices, tris, color_data = result, None, None
    except Exception as e:
        raise ValueError(f"Cannot extract isosurface data: {e}")

    if vertices is None or len(vertices) == 0:
        fig, ax = plt.subplots(figsize=(10, 7))
        first = iso_first_frame(iso)
        hint = (f"\nfirst surface at t = {float(iso.times[first]):.1f} s (index {first})"
                if first > it and first < len(iso.times) else "")
        ax.text(0.5, 0.5, f"No isosurface at t = {t:.1f} s (level not reached){hint}", ha="center",
                va="center", color="#888", fontsize=16, transform=ax.transAxes)
        ax.set_xticks([]); ax.set_yticks([])
        return {"image_b64": fig_to_base64(fig), "n_vertices": 0, "time": t}

    plane_map = {
        "xy": (0, 1, "x (m)", "y (m)"),
        "xz": (0, 2, "x (m)", "z (m)"),
        "yz": (1, 2, "y (m)", "z (m)"),
    }
    i0, i1, xlabel, ylabel = plane_map.get(plane.lower(), (0, 1, "x (m)", "y (m)"))

    # which level each vertex belongs to (the plot mixed the ISOF VALUE(1), VALUE(2), ... surfaces)
    vlevel = np.full(len(vertices), -1, dtype=int)
    for li, tl in enumerate(tris or []):
        tl = np.asarray(tl, dtype=int)
        if tl.size:
            vlevel[np.unique(tl.ravel())] = li
    lv = iso_levels(iso)
    qu = iso.quantity.unit if hasattr(iso.quantity, "unit") else ""
    present = [li for li in range(len(tris or [])) if (vlevel == li).any()] or [-1]

    def lab(li):
        if li < 0:
            return "surface"
        return f"{lv[li]:g} {qu}".strip() if li < len(lv) else f"level {li + 1}"

    fig, ax = plt.subplots(figsize=(10, 7))
    markers = ["o", "^", "s", "D", "v", "P"]
    level_cols = ["#f5a623", "#53d8fb", "#e94560", "#7ed321", "#bd10e0", "#ffffff"]
    if color_data is not None and len(color_data) == len(vertices):
        cvals = np.asarray(color_data, float)
        norm = plt.Normalize(float(np.nanmin(cvals)), float(np.nanmax(cvals)))
        sc = None
        for k, li in enumerate(present):
            m = vlevel == li if li >= 0 else np.ones(len(vertices), bool)
            sc = ax.scatter(vertices[m, i0], vertices[m, i1], c=cvals[m], cmap=cmap, norm=norm, s=4 if k else 2,
                            marker=markers[k % len(markers)], alpha=0.6, label=lab(li))
        if show_colorbar and sc is not None:
            cb = fig.colorbar(sc, ax=ax, orientation="horizontal", pad=0.12, shrink=0.8)
            vq = getattr(iso, "v_quantity", None)
            vname = getattr(vq, "name", "") or "colour quantity"
            vunit = getattr(vq, "unit", "")
            cb.set_label(f"{vname} ({vunit}) on the surface (ISOF QUANTITY2)" if vunit else f"{vname} on the surface",
                         color="#d0d0e0")
            cb.ax.tick_params(colors="#8899aa")
    else:
        for k, li in enumerate(present):
            m = vlevel == li if li >= 0 else np.ones(len(vertices), bool)
            ax.scatter(vertices[m, i0], vertices[m, i1], color=level_cols[k % len(level_cols)], s=2, alpha=0.5,
                       label=lab(li))
    if len(present) > 1 or present[0] >= 0:
        leg = ax.legend(title="level", markerscale=4, loc="upper right", fontsize=9)
        for h in leg.legend_handles:
            h.set_alpha(1)
            if color_data is not None and len(color_data) == len(vertices):
                h.set_color("#cccccc")     # the markers carry the colour quantity; the legend only the shape

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    qn = iso.quantity.name if hasattr(iso.quantity, "name") else f"Iso {iso_index}"
    ax.set_title(f"Isosurface: {qn} | {len(vertices)} vertices | t={t:.1f} s",
                 fontsize=14, color="#e94560")
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.2)
    return {"image_b64": fig_to_base64(fig), "n_vertices": len(vertices), "time": t}


# ═════════════════════════════════════════════════════════════════════════════
#  PERFORMANCE — CPU, STEPS, PROFILES
# ═════════════════════════════════════════════════════════════════════════════

_CPU_SKIP = ("Rank", "Total T_USED (s)")


def get_cpu_metadata(sim: fdsreader.Simulation) -> dict:
    """CHID_cpu.csv holds one row per MPI rank with the wall time per routine."""
    cpu = getattr(sim, "cpu", None)
    if not cpu:
        return {"columns": [], "t_start": 0, "t_end": 0, "n_points": 0, "n_ranks": 0}
    cols = [c for c in cpu.keys() if c not in _CPU_SKIP and np.nansum(np.asarray(cpu[c], dtype=float)) > 0]
    if "Total T_USED (s)" in cpu:
        cols.append("Total T_USED (s)")
    n_ranks = int(np.size(cpu.get("Rank", [])))
    return {"columns": cols, "t_start": 0, "t_end": 0, "n_points": n_ranks, "n_ranks": n_ranks}


def render_cpu(
    sim: fdsreader.Simulation,
    columns: list[str],
    time_range: Optional[list[float]] = None,
    show_grid: bool = True,
) -> dict:
    """Stacked bar chart of wall time per routine for each MPI rank → { image_b64 }.

    Unequal bar heights reveal load imbalance between meshes/ranks.
    """
    _apply_dark_style()
    cpu = sim.cpu
    ranks = np.atleast_1d(np.asarray(cpu.get("Rank", [0]), dtype=int))
    routines = [c for c in columns if c in cpu and c not in _CPU_SKIP]
    total = "Total T_USED (s)" in columns and "Total T_USED (s)" in cpu
    if not routines and not total:
        raise ValueError("No valid CPU columns found")
    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(ranks))
    bottom = np.zeros(len(ranks))
    for i, col in enumerate(routines):
        v = np.atleast_1d(np.asarray(cpu[col], dtype=float))
        ax.bar(x, v, bottom=bottom, label=col, color=COLORS[i % len(COLORS)], width=0.7)
        bottom += v
    if total:
        t_used = np.atleast_1d(np.asarray(cpu["Total T_USED (s)"], dtype=float))
        ax.plot(x, t_used, "D", color="#ffffff", ms=7, label="Total T_USED")
        if len(t_used) > 1 and t_used.min() > 0:
            ax.set_title(f"CPU time per MPI rank — max/min T_USED = {t_used.max() / t_used.min():.2f}",
                         fontsize=14, color="#e94560")
    if not ax.get_title():
        ax.set_title("CPU time per MPI rank", fontsize=14, color="#e94560")
    ax.set_xticks(x, [str(r) for r in ranks])
    ax.set_xlabel("MPI rank")
    ax.set_ylabel("Wall-clock time (s)")
    ax.legend(framealpha=0.7, ncol=4, fontsize=9)
    if show_grid:
        ax.grid(True, axis="y", alpha=0.3)
    return {"image_b64": fig_to_base64(fig)}


_STEPS_DERIVED = ("Wall-clock time (s)", "Simulated s per wall-clock s")


def _steps_series(steps: dict) -> tuple[np.ndarray, dict]:
    """Return (simulation time, {column: values}) including derived wall-clock series."""
    t = np.asarray(steps.get("Simulation Time", steps.get("Time", [])), dtype=float)
    cols: dict[str, np.ndarray] = {}
    for k, v in steps.items():
        if k in ("Simulation Time", "Time"):
            continue
        arr = np.asarray(v)
        if np.issubdtype(arr.dtype, np.number):
            cols[k] = arr.astype(float)
        elif np.issubdtype(arr.dtype, np.datetime64) and arr.size:
            wall = (arr - arr[0]) / np.timedelta64(1, "s")
            cols[_STEPS_DERIVED[0]] = wall.astype(float)
            if wall.size < 2:                     # one step written: no rate to derive
                continue
            dw = np.gradient(wall.astype(float))
            dt = np.gradient(t) if t.size > 1 else np.zeros_like(wall, dtype=float)
            with np.errstate(divide="ignore", invalid="ignore"):
                cols[_STEPS_DERIVED[1]] = np.where(dw > 0, dt / dw, np.nan)
    return t, cols


def get_steps_metadata(sim: fdsreader.Simulation) -> dict:
    """Return Steps CSV column names (plus derived wall-clock series) and time range."""
    steps = getattr(sim, "steps", None)
    if not steps:
        return {"columns": [], "t_start": 0, "t_end": 0, "n_points": 0}
    t, cols = _steps_series(steps)
    return {
        "columns": list(cols.keys()),
        "t_start": float(t[0]) if len(t) > 0 else 0.0,
        "t_end": float(t[-1]) if len(t) > 0 else 0.0,
        "n_points": len(t),
    }


def render_steps(
    sim: fdsreader.Simulation,
    columns: list[str],
    time_range: Optional[list[float]] = None,
    show_grid: bool = True,
) -> dict:
    """Plot selected Steps columns against simulation time → { image_b64 }."""
    _apply_dark_style()
    t, cols = _steps_series(sim.steps)
    mask = _time_mask(t, time_range) if time_range and len(time_range) == 2 else np.ones(len(t), dtype=bool)
    sel = [c for c in columns if c in cols]
    if not sel:
        raise ValueError("No valid step columns found")
    fig, axes = plt.subplots(len(sel), 1, figsize=(12, 3.2 * len(sel) + 1), sharex=True, squeeze=False)
    for i, col in enumerate(sel):
        ax = axes[i, 0]
        ax.plot(t[mask], cols[col][mask], color=COLORS[i % len(COLORS)], lw=1.4)
        ax.set_ylabel(f"{col} (s)" if col in ("Step Size", "CPU Time") else col)    # CHID_steps.csv: seconds
        if show_grid:
            ax.grid(True, alpha=0.3)
    axes[-1, 0].set_xlabel("Simulation time (s)")
    axes[0, 0].set_title("Time-step history (CHID_steps.csv)", fontsize=14, color="#e94560")
    fig.tight_layout()
    return {"image_b64": fig_to_base64(fig)}


# ═════════════════════════════════════════════════════════════════════════════
#  HIGH-RES EXPORT HELPERS
# ═════════════════════════════════════════════════════════════════════════════

import re as _re
import zipfile as _zipfile


def _safe_filename(s: str) -> str:
    """Sanitize a string for use in filenames."""
    return _re.sub(r'[^a-zA-Z0-9_\-]', '_', str(s)).strip('_')[:60]


def _apply_print_style() -> None:
    """Light / print-friendly style for high-res PNG exports."""
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "#f8f9fa",
        "axes.edgecolor": "#333333",
        "axes.labelcolor": "#222222",
        "text.color": "#222222",
        "xtick.color": "#444444",
        "ytick.color": "#444444",
        "grid.color": "#cccccc",
        "grid.alpha": 0.6,
        "legend.facecolor": "white",
        "legend.edgecolor": "#999999",
        "legend.labelcolor": "#222222",
        "figure.figsize": (12, 8),
        "font.size": 12,
    })


def _apply_style(theme: str) -> None:
    """Apply dark or light (print) style based on theme string."""
    if theme == "light":
        _apply_print_style()
    else:
        _apply_dark_style()


def _highres_fig_bytes(fig: plt.Figure, dpi: int = 300) -> io.BytesIO:
    """Render figure to high-res PNG bytes (RGB, no transparency)."""
    _tidy_colorbars(fig)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight",
                facecolor=fig.get_facecolor(), edgecolor="none")
    buf.seek(0)
    plt.close(fig)
    return buf


def export_slice_multi_separate(
    sim: fdsreader.Simulation,
    slice_id: int | str,
    timesteps_s: list[float],
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    cmap: str = "jet",
    use_global: bool = True,
    mesh_index: Optional[int] = None,
    dpi: int = 300,
    figsize: tuple = (12, 8),
    theme: str = "dark",
) -> tuple[io.BytesIO, str]:
    """
    Generate one separate high-res PNG per selected timestep, all sharing
    the same colour scale (vmin/vmax), each with its own embedded colorbar.
    Returns (zip_BytesIO, filename).
    """
    _apply_style(theme)
    slc = _resolve_slice(sim, slice_id)
    timesteps_s = _check_times(timesteps_s)
    q = slc.quantity.name if hasattr(slc.quantity, "name") else str(slc.quantity)
    u = slc.quantity.unit if hasattr(slc.quantity, "unit") else ""
    label = _safe_filename(getattr(slc, "id", "") or str(slice_id))

    # ── Pre-compute ALL frames to derive shared colour limits ──
    frames_data: list[tuple] = []
    for tv in timesteps_s:
        it = slc.get_nearest_timestep(tv)
        pd, ext, xdir, ydir = _slice_frame(slc, it, use_global, mesh_index)
        ext2d = _resolve_extent_and_dirs(ext, xdir, ydir)
        pd = pd.T
        ext2d, lim2d = _slice_extent(slc, ext2d, pd)
        frames_data.append((pd, ext2d, xdir, ydir, it))

    g_vmin = vmin if vmin is not None else float(min(np.nanmin(fd[0]) for fd in frames_data))
    g_vmax = vmax if vmax is not None else float(max(np.nanmax(fd[0]) for fd in frames_data))

    # ── Render each frame with the SHARED colour limits ──
    zip_buf = io.BytesIO()
    with _zipfile.ZipFile(zip_buf, 'w', _zipfile.ZIP_DEFLATED) as zf:
        for i, (pd, ext2d, xdir, ydir, it) in enumerate(frames_data):
            _apply_style(theme)
            t_actual = float(slc.times[it])

            fig, ax = plt.subplots(figsize=figsize)
            kw: dict[str, Any] = dict(
                origin="lower", extent=ext2d, cmap=cmap,
                aspect="equal", vmin=g_vmin, vmax=g_vmax,
            )
            im = _imshow(ax, pd, **kw)

            cb = fig.colorbar(im, ax=ax, orientation="horizontal",
                              pad=0.12, shrink=0.85)
            cbar_label = f"{q} ({u})" if u else q
            cb.set_label(cbar_label, fontsize=11)

            _apply_uniform_axes(ax, lim2d, xdir, ydir)
            ax.set_title(f"{q} | t = {t_actual:.2f} s", fontsize=14)

            png_buf = _highres_fig_bytes(fig, dpi=dpi)
            fname = f"slice_{label}_t{it:04d}_{t_actual:.1f}s.png"
            zf.writestr(fname, png_buf.read())

    zip_buf.seek(0)
    return zip_buf, f"slice_{label}_multi_{len(timesteps_s)}frames.zip"


def export_boundary_multi_separate(
    sim: fdsreader.Simulation,
    obst_id: int | str,
    quantity: str,
    orientation: int,
    timesteps_s: list[float],
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    cmap: str = "hot",
    dpi: int = 300,
    figsize: tuple = (12, 8),
    theme: str = "dark",
) -> tuple[io.BytesIO, str]:
    """
    Generate one separate high-res PNG per selected timestep, all sharing
    the same colour scale (vmin/vmax), each with its own embedded colorbar.
    Returns (zip_BytesIO, filename).
    """
    _apply_style(theme)
    obst = _resolve_obst(sim, obst_id)
    timesteps_s = _check_times(timesteps_s)
    arr = _get_bndf_arr(obst, quantity, orientation)

    bbox_full = (obst.bounding_box.as_list(reduced=False)
                 if hasattr(obst, "bounding_box")
                 and hasattr(obst.bounding_box, "as_list") else [])
    xdir, ydir = _ORIENT_DIRS.get(orientation, ('y', 'z'))
    ext2d = _resolve_extent_and_dirs(bbox_full, xdir, ydir)
    label = _safe_filename(getattr(obst, "id", "") or str(obst_id))

    # ── Pre-compute timestep indices and derive shared colour limits ──
    frame_indices: list[int] = []
    for tv in timesteps_s:
        frame_indices.append(obst.get_nearest_timestep(tv))

    g_vmin = vmin if vmin is not None else float(
        min(np.nanmin(arr[it]) for it in frame_indices))
    g_vmax = vmax if vmax is not None else float(
        max(np.nanmax(arr[it]) for it in frame_indices))

    # ── Render each frame with the SHARED colour limits ──
    zip_buf = io.BytesIO()
    with _zipfile.ZipFile(zip_buf, 'w', _zipfile.ZIP_DEFLATED) as zf:
        for it in frame_indices:
            _apply_style(theme)
            t_actual = float(obst.times[it])

            fig, ax = plt.subplots(figsize=figsize)
            kw: dict[str, Any] = dict(
                origin="lower", cmap=cmap, aspect="equal",
                vmin=g_vmin, vmax=g_vmax,
            )
            if ext2d:
                kw["extent"] = _face_extent(obst, quantity, orientation, ext2d)
            im = _imshow(ax, arr[it].T, **kw)

            cb = fig.colorbar(im, ax=ax, orientation="horizontal",
                              pad=0.12, shrink=0.85)
            cb.set_label(_bndf_label(obst, quantity), fontsize=11)

            _apply_uniform_axes(ax, ext2d, xdir, ydir)
            ax.set_title(
                f"BNDF: {quantity} | {_orient_label(orientation)} "
                f"| t = {t_actual:.2f} s", fontsize=14)

            png_buf = _highres_fig_bytes(fig, dpi=dpi)
            fname = (f"boundary_{label}_{_safe_filename(quantity)}"
                     f"_t{it:04d}_{t_actual:.1f}s.png")
            zf.writestr(fname, png_buf.read())

    zip_buf.seek(0)
    return zip_buf, (f"boundary_{label}_{_safe_filename(quantity)}"
                     f"_multi_{len(timesteps_s)}frames.zip")



# ═════════════════════════════════════════════════════════════════════════════
#  UNIVERSAL HIGH-RES EXPORT (single PNG / PNG sequence)
#  Re-uses each viewer's render_* function, capturing its figure at the
#  requested DPI and theme instead of the on-screen base64 preview.
# ═════════════════════════════════════════════════════════════════════════════

import threading as _threading
from contextlib import contextmanager as _contextmanager

_export_lock = _threading.Lock()


# The viewer renders for the dark UI; a light (print) export swaps its palette for one that reads on white.
_PRINT_TEXT = {"#d0d0e0": "#222222", "#8899aa": "#444444", "#e94560": "#1a1a1a", "#53d8fb": "#1a1a1a",
               "#cccccc": "#444444"}
_PRINT_INK = {"#53d8fb": "#0b7fb3", "#50e3c2": "#14967d", "#7ed321": "#4a9410", "#ffd93d": "#c9a400",
              "#ffd27a": "#b8860b", "#ffffff": "#333333", "#cccccc": "#555555", "#d0d0e0": "#333333",
              "#c49cff": "#7b4fc9", "#8899aa": "#555555"}
_PRINT_FILL = {"#1a1a2e": "#ffffff", "#16213e": "#f8f9fa", "#0f3460": "#e8eef6"}
_PRINT_PANEL = dict({k: v for k, v in _PRINT_INK.items() if k != "#ffffff"}, **_PRINT_FILL)   # white boxes stay white
_PRINT_EDGE = {"#334466": "#333333", "#445577": "#999999", "#223355": "#cccccc", "#1a1a2e": "#ffffff",
               "#53d8fb": "#0b7fb3", "#e94560": "#b0203c", "#d0d0e0": "#333333"}


def _print_palette(fig) -> None:
    """Recolour a dark-UI figure for a white page: text, line, marker and panel colours by lookup.
    Colour-mapped artists (images, scatter with a colour array, contours) keep their colours, and so do
    quiver arrows, which sit on top of the colour map."""
    from matplotlib import colors as mc
    from matplotlib.collections import Collection
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.quiver import Quiver
    from matplotlib.text import Text

    def swap(c, table):
        if c is None or (isinstance(c, str) and c.lower() == "none"):
            return None
        try:
            rgba = mc.to_rgba(c)
        except (ValueError, TypeError):
            return None
        new = table.get(mc.to_hex(rgba[:3]))
        return None if new is None else mc.to_rgba(new, rgba[3])

    fig.set_facecolor(swap(fig.get_facecolor(), _PRINT_FILL) or fig.get_facecolor())
    for a in fig.findobj():
        if isinstance(a, Text):
            c = swap(a.get_color(), _PRINT_TEXT)
            if c is not None:
                a.set_color(c)
            box = a.get_bbox_patch()
            if box is not None:
                f, e = swap(box.get_facecolor(), _PRINT_FILL), swap(box.get_edgecolor(), _PRINT_EDGE)
                if f is not None:
                    box.set_facecolor(f)
                if e is not None:
                    box.set_edgecolor(e)
        elif isinstance(a, Line2D):
            for get, put in (("get_color", "set_color"), ("get_markerfacecolor", "set_markerfacecolor"),
                             ("get_markeredgecolor", "set_markeredgecolor")):
                c = swap(getattr(a, get)(), _PRINT_INK)
                if c is not None:
                    getattr(a, put)(c)
        elif isinstance(a, Patch):
            f = swap(a.get_facecolor(), _PRINT_PANEL)
            e = swap(a.get_edgecolor(), _PRINT_EDGE)
            if f is not None:
                a.set_facecolor(f)
            if e is not None:
                a.set_edgecolor(e)
        elif isinstance(a, Collection) and not isinstance(a, Quiver) and a.get_array() is None:
            for get, put, table in (("get_facecolor", "set_facecolor", dict(_PRINT_FILL, **_PRINT_INK)),
                                    ("get_edgecolor", "set_edgecolor", dict(_PRINT_INK, **_PRINT_EDGE))):
                cs = getattr(a, get)()
                if len(cs):
                    new = [swap(c, table) or tuple(c) for c in cs]
                    if any(tuple(n) != tuple(c) for n, c in zip(new, cs)):
                        getattr(a, put)(new)
    for ax in fig.axes:
        ax.set_facecolor(swap(ax.get_facecolor(), _PRINT_FILL) or ax.get_facecolor())
        for sp in ax.spines.values():
            e = swap(sp.get_edgecolor(), _PRINT_EDGE)
            if e is not None:
                sp.set_edgecolor(e)
        for axis in (ax.xaxis, ax.yaxis):
            for t in axis.get_major_ticks() + axis.get_minor_ticks():
                for ln in (t.tick1line, t.tick2line):
                    c = swap(ln.get_color(), _PRINT_TEXT)
                    if c is not None:
                        ln.set_color(c)
                c = swap(t.gridline.get_color(), _PRINT_EDGE)
                if c is not None:
                    t.gridline.set_color(c)


@_contextmanager
def _capture_figures(theme: str, dpi: int, figsize: Optional[tuple]):
    """Temporarily route fig_to_base64 -> high-res PNG bytes and the dark style -> `theme`, in this
    module and in every module that imported them by name (fds_extra), so all renders are captured."""
    import sys as _sys
    global fig_to_base64, _apply_dark_style
    captured: list[io.BytesIO] = []
    light = theme == "light"

    def _grab(fig, dpi_unused=120):
        if figsize:
            fig.set_size_inches(*figsize)
        if light:
            _print_palette(fig)
        captured.append(_highres_fig_bytes(fig, dpi=dpi))
        return ""

    with _export_lock:
        orig_b64, orig_dark = fig_to_base64, _apply_dark_style
        style = _apply_print_style if light else orig_dark
        patched = [m for m in list(_sys.modules.values())
                   if m is not None and m is not _sys.modules[__name__]
                   and vars(m).get("fig_to_base64") is orig_b64]
        fig_to_base64, _apply_dark_style = _grab, style
        for m in patched:
            m.fig_to_base64 = _grab
            if vars(m).get("_apply_dark_style") is orig_dark:
                m._apply_dark_style = style
        try:
            yield captured
        finally:
            fig_to_base64, _apply_dark_style = orig_b64, orig_dark
            for m in patched:
                m.fig_to_base64 = orig_b64
                if vars(m).get("_apply_dark_style") is style:
                    m._apply_dark_style = orig_dark


def _render_for_export(sim, data_type: str, p: dict) -> dict:
    """Dispatch to the viewer render function with the parameters the export routes send."""
    if data_type == "slice":
        return render_slice(sim, p.get("slice_id", 0), float(p.get("timestep", 0) or 0),
                            vmin=p.get("vmin"), vmax=p.get("vmax"), cmap=p.get("cmap", "jet"),
                            use_global=p.get("use_global", True), mesh_index=p.get("mesh_index"))
    if data_type == "boundary":
        return render_boundary(sim, p.get("obst_id", 0), p.get("quantity", ""),
                               int(p.get("orientation", 3)), float(p.get("timestep", 0) or 0),
                               vmin=p.get("vmin"), vmax=p.get("vmax"), cmap=p.get("cmap", "hot"))
    if data_type == "device":
        return render_devices(sim, p.get("device_ids", []), p.get("time_range"))
    if data_type == "hrr":
        return render_hrr(sim, p.get("columns", []), p.get("time_range"))
    if data_type == "plot3d":
        return render_plot3d_cutplane(sim, int(p.get("p3d_index", 0)), int(p.get("time_idx", 0)),
                                      int(p.get("quantity_idx", 0)), p.get("axis", "z"), p.get("position"),
                                      p.get("vmin"), p.get("vmax"), p.get("cmap", "jet"),
                                      mask_obstructions=p.get("mask_obstructions", True))
    if data_type == "smoke3d":
        return render_smoke3d_cutplane(sim, int(p.get("smoke_index", 0)), int(p.get("time_idx", 0)),
                                       p.get("axis", "z"), p.get("position"),
                                       p.get("vmin"), p.get("vmax"), p.get("cmap", "hot"),
                                       mask_obstructions=p.get("mask_obstructions", True))
    if data_type == "particle":
        return render_particle_scatter(sim, int(p.get("class_index", 0)), int(p.get("time_idx", 0)),
                                       p.get("plane", "xy"), p.get("color_quantity"), p.get("cmap", "jet"))
    if data_type == "isosurface":
        return render_isosurface_scatter(sim, int(p.get("iso_index", 0)), int(p.get("time_idx", 0)),
                                         p.get("plane", "xy"), p.get("cmap", "hot"))
    if data_type == "cpu":
        return render_cpu(sim, p.get("columns", []), p.get("time_range"))
    if data_type == "steps":
        return render_steps(sim, p.get("columns", []), p.get("time_range"))
    raise ValueError(f"Unsupported data type for export: {data_type}")


def export_highres_png(sim, data_type: str, dpi: int = 300, figsize: tuple = (12, 8),
                       theme: str = "dark", **params) -> tuple[io.BytesIO, str]:
    """Single high-res PNG of what the viewer shows → (BytesIO, filename)."""
    with _capture_figures(theme, int(dpi), None) as figs:
        result = _render_for_export(sim, data_type, params)
    if not figs:
        raise ValueError("Nothing was rendered")
    chid = _safe_filename(getattr(sim, "chid", "fds"))
    return figs[-1], f"{chid}_{_export_tag(sim, data_type, params, result)}_{int(dpi)}dpi.png"


def _export_tag(sim, data_type: str, p: dict, result) -> str:
    """Filename part naming what an HD export shows (dataset and time), so exports do not overwrite each other."""
    try:
        t = None
        if isinstance(result, dict):
            t = result.get("actual_time", result.get("time"))
        if data_type == "slice":
            slc = _resolve_slice(sim, p.get("slice_id", 0))
            q = slc.quantity.name if hasattr(slc.quantity, "name") else ""
            tag = f"slice{p.get('slice_id', 0)}_{q}"
        elif data_type == "boundary":
            tag = f"bndf_{p.get('obst_id', 0)}_{p.get('quantity', '')}"
        elif data_type in ("plot3d", "smoke3d", "particle", "isosurface"):
            key = {"plot3d": "p3d_index", "smoke3d": "smoke_index", "particle": "class_index",
                   "isosurface": "iso_index"}[data_type]
            tag = f"{data_type}{p.get(key, 0)}"
            if t is None:
                tag += f"_i{p.get('time_idx', 0)}"
        else:
            tag = data_type
        if t is not None:
            tag += f"_t{_fmt_t(t)}s"
        return _re.sub(r"[^a-zA-Z0-9_.\-]", "_", tag).strip("_")[:90]
    except Exception:
        return data_type


def _sequence_times(sim, data_type: str, p: dict) -> list:
    """Return the list of values to step through: times (s) for slice/boundary, indices otherwise."""
    if data_type == "slice":
        return list(_resolve_slice(sim, p.get("slice_id", 0)).times)
    if data_type == "boundary":
        obst = _resolve_obst(sim, p.get("obst_id", 0))
        return list(getattr(obst, "times", []))
    if data_type == "smoke3d":
        return list(getattr(sim.smoke_3d[int(p.get("smoke_index", 0))], "times", []))
    if data_type == "particle":
        return list(getattr(sim.particles, "times", []))
    raise ValueError(f"PNG sequences are not available for {data_type}")


def _sequence_limits(sim, data_type: str, params: dict, times, idxs) -> dict:
    """Fill in one vmin / vmax for all frames of a PNG sequence (see _shared_limits)."""
    vmin, vmax = params.get("vmin"), params.get("vmax")
    if vmin is not None and vmax is not None:
        return params
    try:
        if data_type == "slice":
            slc = _resolve_slice(sim, params.get("slice_id", 0))
            g, mi = params.get("use_global", True), params.get("mesh_index")
            arrays = (_slice_frame(slc, slc.get_nearest_timestep(float(times[it])), g, mi)[0] for it in idxs)
        elif data_type == "boundary":
            obst = _resolve_obst(sim, params.get("obst_id", 0))
            arr = _get_bndf_arr(obst, params.get("quantity", ""), int(params.get("orientation", 3)))
            arrays = (arr[obst.get_nearest_timestep(float(times[it]))] for it in idxs)
        elif data_type == "smoke3d":
            smoke = sim.smoke_3d[int(params.get("smoke_index", 0))]
            vol, coords = _smoke3d_volume_and_coords(smoke)
            arrays = (_smoke3d_cut(_gas_frame(smoke, vol, it, params.get("mask_obstructions", True)), coords,
                                   params.get("axis", "z"), params.get("position"))[0] for it in idxs)
        else:
            return params
        lo, hi = _shared_limits(arrays, vmin, vmax)
    except Exception:
        return params                                  # the renderer reports the real problem
    return dict(params, vmin=lo, vmax=hi)


def export_multi_timestep_pngs(sim, data_type: str, t_start: float = 0, t_end: Optional[float] = None,
                               n_frames: int = 20, dpi: int = 300, figsize: tuple = (12, 8),
                               theme: str = "dark", **params) -> tuple[io.BytesIO, str]:
    """Evenly spaced frames between t_start and t_end as a ZIP of high-res PNGs."""
    times = np.asarray(_sequence_times(sim, data_type, params), dtype=float)
    if times.size == 0:
        raise ValueError("No output times found for this dataset")
    t0 = float(t_start or times[0])
    t1 = float(t_end) if t_end is not None else float(times[-1])
    targets = np.linspace(t0, t1, _frame_count(n_frames))
    idxs = sorted({int(np.abs(times - t).argmin()) for t in targets})
    params = _sequence_limits(sim, data_type, params, times, idxs)

    zip_buf = io.BytesIO()
    chid = _safe_filename(getattr(sim, "chid", "fds"))
    with _zipfile.ZipFile(zip_buf, "w", _zipfile.ZIP_DEFLATED) as zf:
        for n, it in enumerate(idxs):
            p = dict(params)
            if data_type in ("slice", "boundary"):
                p["timestep"] = float(times[it])
            else:
                p["time_idx"] = it
            with _capture_figures(theme, int(dpi), None) as figs:
                _render_for_export(sim, data_type, p)
            if figs:
                zf.writestr(f"{chid}_{data_type}_{n + 1:03d}_t{times[it]:08.2f}s.png", figs[-1].getvalue())
    zip_buf.seek(0)
    return zip_buf, f"{chid}_{data_type}_sequence.zip"
