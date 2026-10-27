"""
FDS Viewer — extended fdsreader capabilities
============================================
Everything fdsreader exposes beyond the basic viewers:

* simulation overview (version, meshes, obstructions, surfaces, vents, data inventory, .out status)
* geometry layout (meshes, obstructions incl. visibility over time, vents, devices)
* slice statistics (mean / std / min / max / time of max), velocity vectors,
  3-D slice cuts (get_2d_slice_from_3d), obstruction masking, CSV export
* boundary statistics and per-face CSV export
* device statistics and CSV export (DeviceCollection.to_pandas_dataframe)
* particle tracks (Particle.tags / filter_by_tag) and particle statistics over time
* isosurface, GEOM boundary (geom_data) and geometry-slice (geomslices) triangle meshes for 3-D views
* Plot3D / Smoke3D statistics
* fdsreader settings, cache clearing and raw-data export (fdsreader.export)
* load diagnostics (Simulation.load_errors), device activation (Device.activation_times),
  wall profiles (&PROF, Simulation.profiles), boundary value at a point (nearest patch),
  point locator (Mesh.coordinate_to_index / get_obstruction_mask), OBJ/STL/PLY export
  of isosurfaces and GEOM, GEOM coloured by SURF (GeomBoundary.surf_ind)

Every function degrades gracefully: fdsreader raises on some outputs
(e.g. unsupported FDS versions), so failures are reported per item.
"""

from __future__ import annotations

import io
import os
import tempfile
import zipfile
from typing import Any, Optional

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.collections import PatchCollection

import fdsreader
import fdsreader.settings as fds_settings

import fds_utils
from fds_utils import (_apply_dark_style, fig_to_base64, _resolve_slice, _resolve_obst,
                       _resolve_extent_and_dirs, _apply_uniform_axes, COLORS)


def _try(fn, default=None):
    try:
        return fn()
    except Exception:
        return default


def _len(fn) -> int:
    """len(fn()) or 0 — safe for numpy arrays and failing fdsreader modules."""
    try:
        v = fn()
        return 0 if v is None else len(v)
    except Exception:
        return 0


def _floats(v) -> list:
    """Any sequence / numpy array / None → list of floats."""
    if v is None:
        return []
    try:
        return [float(x) for x in np.asarray(v, dtype=float).ravel()]
    except Exception:
        return []


def _qname(q) -> str:
    return getattr(q, "name", None) or getattr(q, "quantity", None) or str(q)


def _qunit(q) -> str:
    return getattr(q, "unit", "") or ""


def _ext6(ext) -> Optional[list]:
    """Extent → [x0,x1,y0,y1,z0,z1]; planar obstructions may come back with 4 values."""
    vals = _try(lambda: list(ext.as_list()), None) if ext is not None else None
    if not vals:
        return None
    if len(vals) == 6:
        return [float(v) for v in vals]
    e = ext
    vals = [_try(lambda a=a: float(getattr(e, a))) for a in ("x_start", "x_end", "y_start", "y_end", "z_start", "z_end")]
    return vals if None not in vals else None


# ═══════════════════════════════════════════════════════════════════════════
#  SIMULATION OVERVIEW
# ═══════════════════════════════════════════════════════════════════════════

def _out_status(sim) -> dict:
    path = getattr(sim, "out_file_path", None)
    res = {"path": path, "exists": bool(path and os.path.isfile(path))}
    if not res["exists"]:
        return res
    with open(path, "rb") as f:
        f.seek(0, 2)
        size = f.tell()
        f.seek(max(0, size - 12000))
        tail = f.read().decode("latin-1", errors="replace")
    lines = [ln.rstrip() for ln in tail.splitlines()]
    res["tail"] = "\n".join(lines[-25:])
    res["completed"] = "FDS completed successfully" in tail
    stops = [ln.strip() for ln in lines if "STOP" in ln or "ERROR" in ln]
    res["stop_message"] = stops[-1] if stops else None
    sim_time = None
    for ln in reversed(lines):
        if "Total Time:" in ln:
            sim_time = _try(lambda: float(ln.split("Total Time:")[1].split()[0]))
            break
        if "Simulation Time:" in ln:
            sim_time = _try(lambda: float(ln.split("Simulation Time:")[1].split()[0]))
            break
    res["last_sim_time"] = sim_time
    return res


def obstruction_visible(obst, times) -> np.ndarray:
    """Boolean visibility of an obstruction at each time.

    Uses the HIDE_OBST / SHOW_OBST events fdsreader parses into each SubObstruction
    (hide_times / show_times). fdsreader's own get_visible_times() only switches state
    when an output time exactly equals the event time, which practically never happens,
    so the state is evaluated here from the event intervals. An obstruction whose first
    event is a SHOW (created during the run) starts hidden.
    """
    times = np.asarray(times, dtype=float)
    subs = list(_try(lambda: obst._all_subobstructions, []) or [])
    if not subs:
        subs = list(_try(lambda: obst._subobstructions.values(), []) or [])
    vis = np.zeros(len(times), bool)
    for sub in subs:
        events = sorted([(float(t), False) for t in getattr(sub, "hide_times", [])] +
                        [(float(t), True) for t in getattr(sub, "show_times", [])])
        state = np.full(len(times), not (events and events[0][1]))
        for t_ev, show in events:
            state[times >= t_ev] = show
        vis |= state
    return vis if subs else np.ones(len(times), bool)


def simulation_overview(sim: fdsreader.Simulation) -> dict:
    """Everything fdsreader knows about the case, as JSON."""
    info = {
        "chid": getattr(sim, "chid", ""),
        "title": _try(lambda: sim.title, ""),
        "fds_version": _try(lambda: sim.fds_version, ""),
        "fdsreader_version": _try(lambda: sim.reader_version, fdsreader.__version__),
        "root_path": getattr(sim, "root_path", ""),
        "smv_file": getattr(sim, "smv_file_path", ""),
        "time_range": _try(lambda: [float(t) for t in sim.times], []),
        "hrrpuv_cutoff": _try(lambda: float(sim.hrrpuv_cutoff)),
        "out": _out_status(sim),
        "load_errors": load_diagnostics(sim),
        "bndf_fix": boundary_fix_report(sim),
    }

    meshes = []
    for m in _try(lambda: list(sim.meshes), []):
        ext = _ext6(getattr(m, "extent", None))
        n = [int(v) for v in _try(lambda: [len(m.coordinates[a]) - 1 for a in "xyz"], [0, 0, 0])]
        meshes.append({"id": m.id, "ijk": n, "cells": int(np.prod(n)), "extent": ext,
                       "n_obstructions": _len(lambda: m.obstructions)})
    info["meshes"] = meshes
    info["total_cells"] = int(sum(m["cells"] for m in meshes))

    obsts = []
    for o in _try(lambda: list(sim.obstructions), []):
        entry = {"id": o.id, "bbox": _ext6(_try(lambda: o.bounding_box)),
                 "has_bndf": bool(_try(lambda: o.has_boundary_data, False))}
        if entry["has_bndf"]:
            entry["quantities"] = [_qname(q) for q in _try(lambda: o.quantities, [])]
            entry["orientations"] = [int(v) for v in _try(lambda: o.orientations, [])]
        times = _try(lambda: np.asarray(o.times, dtype=float)) if entry["has_bndf"] else None
        if times is None or not len(times):
            times = np.asarray(_try(lambda: sim.times, [0.0, 0.0]), dtype=float)
            times = np.linspace(times[0], times[-1], 201)
        vis_mask = obstruction_visible(o, times)
        vis = times[vis_mask]
        entry["visible_fraction"] = float(vis_mask.mean())
        entry["visible_from_to"] = [float(vis[0]), float(vis[-1])] if len(vis) else None
        subs = list(_try(lambda o=o: o._all_subobstructions, []) or [])
        entry["hide_times"] = sorted({float(t) for sb in subs for t in getattr(sb, "hide_times", [])})
        entry["show_times"] = sorted({float(t) for sb in subs for t in getattr(sb, "show_times", [])})
        obsts.append(entry)
    info["obstructions"] = obsts

    info["surfaces"] = [{
        "name": getattr(s, "name", "?"),
        "type": getattr(s, "surface_type", None),
        "rgb": _floats(getattr(s, "rgb", None)),
        "emissivity": _try(lambda s=s: float(s.material_emissivity)),
        "tmpm": _try(lambda s=s: float(s.tmpm)),
        "transparency": _try(lambda s=s: float(s.transparency)),
    } for s in _try(lambda: list(sim.surfaces), [])]

    vents = []
    for v in _try(lambda: list(sim.ventilations.values() if isinstance(sim.ventilations, dict) else sim.ventilations), []):
        vents.append({
            "surface": getattr(getattr(v, "surface", None), "name", None),
            "open_time": _try(lambda v=v: float(v.open_time)),
            "close_time": _try(lambda v=v: float(v.close_time)),
            "meshes": list(_try(lambda v=v: v._subventilations.keys(), []) or []),
        })
    info["vents"] = vents

    def qlist(coll):
        qs = _try(lambda: list(coll.quantities), []) or []
        names = {_qname(q) for q in qs}
        if not names:                       # some collections expose quantities only per item
            names = {_qname(getattr(x, "quantity", "")) for x in _try(lambda: list(coll), [])}
        return sorted(n for n in names if n)

    info["inventory"] = {
        "slices": {"count": _len(lambda: sim.slices), "quantities": qlist(_try(lambda: sim.slices))},
        "geomslices": {"count": _len(lambda: sim.geomslices), "quantities": qlist(_try(lambda: sim.geomslices))},
        "boundary obstructions": {"count": _len(lambda: sim.obstructions.filter_by_boundary_data()),
                                  "quantities": qlist(_try(lambda: sim.obstructions))},
        "geom boundaries": {"count": _len(lambda: sim.geom_data), "quantities": qlist(_try(lambda: sim.geom_data))},
        "plot3d": {"count": _len(lambda: sim.data_3d.times), "quantities": qlist(_try(lambda: sim.data_3d))},
        "smoke3d": {"count": _len(lambda: sim.smoke_3d), "quantities": qlist(_try(lambda: sim.smoke_3d))},
        "isosurfaces": {"count": _len(lambda: sim.isosurfaces), "quantities": qlist(_try(lambda: sim.isosurfaces))},
        "particles": {"count": _len(lambda: sim.particles), "quantities": qlist(_try(lambda: sim.particles))},
        "devices": {"count": len(fds_utils.device_index(sim)) - (1 if "Time" in fds_utils.device_index(sim) else 0),
                    "quantities": sorted({str(getattr(d, "quantity_name", "")) for d in fds_utils.device_index(sim).values()} - {"TIME", ""})},
        "hrr columns": {"count": len(_try(lambda: list(sim.hrr.keys()), [])), "quantities": [k for k in _try(lambda: list(sim.hrr.keys()), []) if k != "Time"]},
        "profiles": {"count": _len(lambda: sim.profiles), "quantities": sorted(_try(lambda: list(sim.profiles), []) or [])},
        "cpu": {"count": int(bool(_try(lambda: sim.cpu))), "quantities": []},
        "steps": {"count": int(bool(_try(lambda: sim.steps))), "quantities": []},
    }
    info["settings"] = get_settings()
    return info


# ═══════════════════════════════════════════════════════════════════════════
#  SETTINGS / CACHE / EXPORT
# ═══════════════════════════════════════════════════════════════════════════

_SETTING_NAMES = ("ENABLE_CACHING", "LAZY_LOAD", "IGNORE_ERRORS", "DEBUG")


def get_settings() -> dict:
    return {k: bool(getattr(fds_settings, k, False)) for k in _SETTING_NAMES}


def set_settings(values: dict) -> dict:
    for k, v in (values or {}).items():
        if k in _SETTING_NAMES:
            setattr(fds_settings, k, bool(v))
    return get_settings()


def reload_simulation(path: str, clear_persistent: bool = False) -> dict:
    """Drop the app's cached Simulation (and fdsreader's cache) and parse the case again."""
    sim = fds_utils._sim_cache.pop(fds_utils._cache_key(path), None)
    if sim is not None:
        _try(lambda: sim.clear_cache(clear_persistent_cache=clear_persistent))
        fds_utils._device_index_cache.pop(id(sim), None)
    fds_utils._global_cache.clear()
    _RUN_RANGE.clear()
    fresh = fds_utils.load_simulation(path)
    return {"chid": fresh.chid, "time_range": _try(lambda: [float(t) for t in fresh.times], [])}


class _SerialPool:
    """Stand-in for pathos ProcessPool: fdsreader's exporters otherwise start one
    process per CPU (32 here) and need a script entry point on Windows."""
    def __init__(self, *a, **k):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def map(self, fn, items):
        return [fn(x) for x in items]


class _LocalManager:
    def list(self):
        return []

    def Lock(self):
        import threading
        return threading.Lock()


def _serial_exporters():
    """Context manager that makes fdsreader.export run in-process."""
    import contextlib
    import pathos.pools
    import multiprocess

    @contextlib.contextmanager
    def cm():
        orig = (pathos.pools.ProcessPool, multiprocess.Manager)
        pathos.pools.ProcessPool = _SerialPool
        multiprocess.Manager = _LocalManager
        try:
            yield
        finally:
            pathos.pools.ProcessPool, multiprocess.Manager = orig
    return cm()


def export_raw(sim: fdsreader.Simulation, kind: str = "all", index=None) -> tuple[io.BytesIO, str]:
    """Run fdsreader.export (raw uint8 arrays + YAML metadata per item) and zip the result.

    kind = all | slice | boundary | smoke3d.  Items are exported one by one so a
    failure in one (fdsreader cannot export every output type) does not abort the rest;
    failures are listed in export_report.txt inside the ZIP.
    """
    from fdsreader import export as fx          # needs pyyaml, pathos, multiprocess
    import yaml

    jobs = []
    if kind in ("all", "boundary"):
        obsts = list(sim.obstructions) if kind == "all" else [_resolve_obst(sim, index or 0)]
        jobs += [(f"obstruction {o.id}", fx.export_obst_raw, o, "obst") for o in obsts
                 if _try(lambda o=o: o.has_boundary_data, False)]
    if kind in ("all", "slice"):
        slcs = list(sim.slices) if kind == "all" else [_resolve_slice(sim, index or 0)]
        jobs += [(f"slice {getattr(s, 'id', '')} {_qname(s.quantity)}", fx.export_slcf_raw, s,
                  os.path.join("slices", _qname(s.quantity).replace(" ", "_").lower())) for s in slcs]
    if kind in ("all", "smoke3d"):
        n_s = len(sim.smoke_3d or [])
        if kind == "smoke3d" and not 0 <= int(index or 0) < n_s:
            raise ValueError(f"Smoke3D {index} not found (this case has {n_s} Smoke3D quantities)")
        smokes = list(sim.smoke_3d or []) if kind == "all" else [sim.smoke_3d[int(index or 0)]]
        jobs += [(f"smoke3d {_qname(s.quantity)}", fx.export_smoke_raw, s,
                  os.path.join("smoke", _qname(s.quantity).replace(" ", "_").lower())) for s in smokes]
    if not jobs:
        raise ValueError("Nothing to export: raw export covers slices, boundary data and Smoke3D, and this case "
                         "has none of them (use the CSV downloads on the Devices and HRR pages)")

    report, meta = [], {"Obstructions": [], "Slices": [], "Volumes": []}
    with tempfile.TemporaryDirectory() as tmp, _serial_exporters():
        for label, fn, obj, sub in jobs:
            try:
                path = fn(obj, os.path.join(tmp, sub))
                if path:
                    rel = os.path.relpath(path, tmp).replace("\\", "/")
                    meta["Obstructions" if sub == "obst" else "Slices" if sub.startswith("slices") else "Volumes"].append(rel)
                    report.append(f"OK      {label}")
                else:
                    report.append(f"SKIPPED {label} (constant data, nothing to scale)")
            except Exception as e:
                report.append(f"FAILED  {label}: {type(e).__name__}: {e}")
        with open(os.path.join(tmp, f"{sim.chid}-smv.yaml"), "w") as f:
            yaml.dump(dict(meta, NumObstructions=len(meta["Obstructions"]), NumSlices=len(meta["Slices"]),
                           NumVolumes=len(meta["Volumes"])), f)
        with open(os.path.join(tmp, "export_report.txt"), "w") as f:
            f.write("\n".join(report) + "\n")
        n_ok = sum(r.startswith("OK") for r in report)
        if n_ok == 0:
            if all(r.startswith("SKIPPED") for r in report):
                raise ValueError("Nothing to export in fdsreader's raw format: it scales each item to 0-255 and "
                                 "every item here is constant (" + "; ".join(r[8:] for r in report[:3]) +
                                 "). Use the CSV download for these values.")
            raise ValueError("fdsreader could not export any item: " + "; ".join(report[:3]))
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
            for root, _, files in os.walk(tmp):
                for fn_ in files:
                    full = os.path.join(root, fn_)
                    zf.write(full, os.path.relpath(full, tmp))
    buf.seek(0)
    suffix = "" if index is None else f"_{index}"
    return buf, f"{sim.chid}_{kind}{suffix}_raw.zip"


# ═══════════════════════════════════════════════════════════════════════════
#  GEOMETRY LAYOUT (2-D views)
# ═══════════════════════════════════════════════════════════════════════════

_PLANES = {"xy": (0, 1, "x", "y"), "xz": (0, 2, "x", "z"), "yz": (1, 2, "y", "z")}


def render_geometry_layout(sim: fdsreader.Simulation, time: Optional[float] = None,
                           show_devices: bool = True) -> dict:
    """Top / front / side views of meshes, obstructions (visible at `time`), vents and devices."""
    _apply_dark_style()
    fig, axes = plt.subplots(1, 3, figsize=(18, 6.5))
    meshes = _try(lambda: list(sim.meshes), [])
    obsts = _try(lambda: list(sim.obstructions), [])
    devs = [(k, d) for k, d in fds_utils.device_index(sim).items() if k != "Time"]
    hidden, n_unseen = set(), set()
    for ax, (plane, (i, j, a, b)) in zip(axes, _PLANES.items()):
        for k, m in enumerate(meshes):
            e = _ext6(m.extent)
            if not e:
                continue
            ax.add_patch(Rectangle((e[2 * i], e[2 * j]), e[2 * i + 1] - e[2 * i], e[2 * j + 1] - e[2 * j],
                                   fill=False, ec=COLORS[k % len(COLORS)], lw=1.5, ls="--"))
            ax.text(e[2 * i], e[2 * j + 1], f" {m.id}", color=COLORS[k % len(COLORS)], fontsize=8, va="bottom")
        # one collection per view (a Rectangle per piece took 26 s for 6787 terrain obstructions), each piece in
        # the FDS colour of the face this view looks at
        face = {"xy": 3, "xz": -2, "yz": -1}[plane]
        shown, gone, fcs, unseen = [], [], [], []
        n_ax, sgn = abs(face) - 1, (1 if face > 0 else -1)      # depth axis; viewer on the + or - side
        for o in obsts:
            visible = True if time is None else bool(obstruction_visible(o, [time])[0])
            if not visible:
                hidden.add(o.id)
            pieces = obstruction_pieces(o)
            if not pieces:       # COLOR='INVISIBLE' (still solid in FDS) or inside a finer mesh: outline only
                e = _ext6(_try(lambda o=o: o.bounding_box))
                pieces = [(e, None, 1.0)] if e else []
            for e, cols, _a in pieces:
                r = Rectangle((e[2 * i], e[2 * j]), max(e[2 * i + 1] - e[2 * i], 1e-3), max(e[2 * j + 1] - e[2 * j], 1e-3))
                if visible and cols is None:
                    unseen.append(r)
                    n_unseen.add(o.id)
                elif visible:
                    shown.append((sgn * (e[2 * n_ax] + e[2 * n_ax + 1]), r))
                    fcs.append(cols[face])
                else:
                    gone.append(r)
        if shown:                # far to near, so the face nearest the viewer is the one seen
            order = sorted(range(len(shown)), key=lambda q: shown[q][0])
            shown, fcs = [shown[q][1] for q in order], [fcs[q] for q in order]
            ax.add_collection(PatchCollection(shown, facecolors=fcs, edgecolors="#20242c", linewidths=0.3, alpha=0.85))
        if gone:
            ax.add_collection(PatchCollection(gone, facecolors="none", edgecolors="#d0d0e0", linewidths=0.6,
                                              linestyles=":", alpha=0.6))
        if unseen:
            ax.add_collection(PatchCollection(unseen, facecolors="none", edgecolors="#8a94a6", linewidths=0.8,
                                              linestyles="--", alpha=0.8))
        if show_devices and devs:
            pts = np.array([d.position for _, d in devs if getattr(d, "position", None) is not None], dtype=float)
            if len(pts):
                ax.scatter(pts[:, i], pts[:, j], s=10, c="#f5a623", marker="o", label="devices", zorder=5)
        ax.set_xlabel(f"{a} (m)")
        ax.set_ylabel(f"{b} (m)")
        ax.set_title({"xy": "Top view (XY)", "xz": "Front view (XZ)", "yz": "Side view (YZ)"}[plane])
        ax.set_aspect("equal")
        ax.autoscale_view()
        ax.grid(True, alpha=0.2)
    if show_devices and devs:
        axes[0].legend(loc="upper right", fontsize=8)
    t_lbl = f" | obstructions at t = {time:g} s ({len(hidden)} hidden, dotted)" if time is not None else ""
    u_lbl = f" | {len(n_unseen)} not drawn by Smokeview (INVISIBLE, dashed)" if n_unseen else ""
    fig.suptitle(f"{sim.chid}: {len(meshes)} meshes, {len(obsts)} obstructions{u_lbl}{t_lbl}", color="#e94560", fontsize=14)
    fig.tight_layout()
    return {"image_b64": fig_to_base64(fig), "n_hidden": len(hidden), "hidden": sorted(hidden)}


# ═══════════════════════════════════════════════════════════════════════════
#  DEVICES: statistics + CSV
# ═══════════════════════════════════════════════════════════════════════════

def device_statistics(sim: fdsreader.Simulation, device_ids: list[str],
                      time_range: Optional[list[float]] = None) -> list[dict]:
    t = np.asarray(fds_utils.get_device(sim, "Time").data, dtype=float)
    mask = fds_utils._time_mask(t, time_range)
    rows = []
    for did in device_ids:
        d = fds_utils.get_device(sim, did)
        data = np.asarray(d.data, dtype=float)
        row = {"id": did, "quantity": getattr(d, "quantity_name", ""), "unit": getattr(d, "unit", ""),
               "position": _floats(getattr(d, "position", None)),
               "orientation": _floats(_try(lambda: d.orientation))}
        if data.size == 0:
            row.update({"note": "no samples written"})
        elif data.ndim == 0:
            row.update({"line": True, "final": float(data)})
        else:
            v = data[mask]
            tv = t[mask]
            if v.size:
                row.update({"min": float(np.nanmin(v)), "max": float(np.nanmax(v)), "mean": float(np.nanmean(v)),
                            "std": float(np.nanstd(v)), "t_max": float(tv[np.nanargmax(v)]), "final": float(v[-1])})
        rows.append(row)
    return rows


def devices_csv(sim: fdsreader.Simulation, device_ids: Optional[list[str]] = None) -> tuple[bytes, str]:
    """CSV of time-series devices. Uses DeviceCollection.to_pandas_dataframe when it works,
    otherwise builds the table from the flattened device index (line devices excluded)."""
    import pandas as pd
    idx = fds_utils.device_index(sim)
    if "Time" not in idx:
        raise ValueError("This case has no device output (no &DEVC with CHID_devc.csv)")
    fds_utils._require_devc_rows(sim)
    ids = device_ids or [k for k in idx if k != "Time"]
    if not device_ids:
        df = _try(lambda: sim.devices.to_pandas_dataframe())
        if df is not None:
            return df.to_csv(index=False, float_format="%.7g").encode(), f"{sim.chid}_devices.csv"
    cols = {"Time": np.asarray(idx["Time"].data, dtype=float)}
    for k in ids:
        data = np.asarray(idx[k].data, dtype=float)
        if data.ndim == 1 and data.size and len(data) == len(cols["Time"]):
            cols[k] = data
    return pd.DataFrame(cols).to_csv(index=False, float_format="%.7g").encode(), f"{sim.chid}_devices.csv"


# ═══════════════════════════════════════════════════════════════════════════
#  SLICES: frames with options, statistics, vectors, CSV
# ═══════════════════════════════════════════════════════════════════════════

def _global_coords(slc, masked: bool = False):
    data, coords = fds_utils.slice_to_global(slc, masked=masked, fill=np.nan, return_coordinates=True)
    return np.asarray(data, dtype=float), coords


def slice_frames(slc, masked: bool = False, cut: Optional[dict] = None):
    """Return (data[t, a, b], coord_a, coord_b, dir_a, dir_b) for 2-D slices, or a 2-D cut of a 3-D slice."""
    data, coords = _global_coords(slc, masked)
    if data.ndim == 4:                                   # 3-D slice: (t, nx, ny, nz)
        axis = (cut or {}).get("axis", "z")
        k = "xyz".index(axis)
        c = coords[axis]
        value = (cut or {}).get("value")
        idx = int(np.abs(c - value).argmin()) if value is not None else len(c) // 2
        data = np.take(data, idx, axis=k + 1)
        dirs = [d for d in "xyz" if d != axis]
        return data, coords[dirs[0]], coords[dirs[1]], dirs[0], dirs[1], float(c[idx])
    dirs = list(getattr(slc, "extent_dirs", ("x", "z")))
    return data, coords[dirs[0]], coords[dirs[1]], dirs[0], dirs[1], None


_VEC_KEY = {"x": "u", "y": "v", "z": "w"}


def _global_vectors(slc, dirs):
    """In-plane velocity components on the slice's global grid, from SubSlice.vector_data.

    FDS writes U/V/W slices alongside a slice with VECTOR=T and fdsreader attaches them to
    every sub-slice; they are placed on the global grid by matching each mesh's coordinates.
    Returns [comp_a, comp_b] arrays shaped like to_global(), or None when absent.
    """
    _, gc = _global_coords(slc)
    ga, gb = np.asarray(gc[dirs[0]]), np.asarray(gc[dirs[1]])
    out = None
    for ss in slc.subslices:
        vd = _try(lambda ss=ss: ss.vector_data, {}) or {}
        keys = [_VEC_KEY[d] for d in dirs]
        if not all(k in vd for k in keys):
            continue
        c = ss.get_coordinates()
        ca, cb = np.asarray(c[dirs[0]], float), np.asarray(c[dirs[1]], float)
        tol_a = 1e-6 + 1e-3 * float(np.min(np.diff(ga))) if len(ga) > 1 else 1e-6
        tol_b = 1e-6 + 1e-3 * float(np.min(np.diff(gb))) if len(gb) > 1 else 1e-6
        sa = np.where((ga >= ca[0] - tol_a) & (ga <= ca[-1] + tol_a))[0]
        sb = np.where((gb >= cb[0] - tol_b) & (gb <= cb[-1] + tol_b))[0]
        if not len(sa) or not len(sb):
            continue
        for n, k in enumerate(keys):
            arr = np.asarray(vd[k], dtype=float)
            if out is None:
                out = [np.full((arr.shape[0], len(ga), len(gb)), np.nan) for _ in keys]
            if arr.shape[1] != len(ca) or arr.shape[2] != len(cb):
                continue
            # interpolated onto the global grid, so stretched meshes land in the right place
            arr = fds_utils._interp_axis(fds_utils._interp_axis(arr, 1, ca, ga[sa]), 2, cb, gb[sb])
            out[n][:, sa[0]:sa[-1] + 1, sb[0]:sb[-1] + 1] = arr
    return out


def _sibling_velocity(sim, slc, dirs, cut_info=None):
    """Fallback: in-plane velocity from separate U/V/W-VELOCITY slices on the same plane."""
    names = {"x": "U-VELOCITY", "y": "V-VELOCITY", "z": "W-VELOCITY"}
    ref = _try(lambda: slc.get_coordinates())
    if ref is None:
        return None
    out = []
    for d in dirs:
        match = None
        for s in sim.slices:
            if _qname(s.quantity) != names[d] or s.extent_dirs != slc.extent_dirs:
                continue
            same = _try(lambda s=s: all(np.allclose(np.asarray(s.get_coordinates()[a]), np.asarray(ref[a]))
                                         for a in "xyz"), False)
            if same:
                match = s
                break
        if match is None:
            return None
        frames = _try(lambda m=match: slice_frames(m)[0])
        if frames is None:
            return None
        out.append(frames)
    return out


def render_slice_advanced(
    sim: fdsreader.Simulation, slice_id, mode: str = "frame", timestep: float = 0.0,
    t_range: Optional[list[float]] = None, stat: str = "mean", masked: bool = False,
    cut_axis: Optional[str] = None, cut_value: Optional[float] = None, vectors: bool = False,
    vector_stride: int = 2, vmin=None, vmax=None, cmap: str = "jet",
) -> dict:
    """Single frame with options, or a temporal statistic over a time window.

    stat ∈ mean | std | min | max | tmax (time at which the maximum occurs)
    """
    _apply_dark_style()
    slc = _resolve_slice(sim, slice_id)
    cut = {"axis": cut_axis, "value": cut_value} if cut_axis else None
    data, ca, cb, da, db, cut_at = slice_frames(slc, masked, cut)
    times = np.asarray(slc.times, dtype=float)
    q, u = _qname(slc.quantity), _qunit(slc.quantity)
    if mode == "stat":
        m = np.ones(len(times), bool)
        if t_range and len(t_range) == 2:
            m = (times >= t_range[0]) & (times <= t_range[1])
        if not m.any():
            raise ValueError("No output times in the selected window")
        sub = data[m]
        if stat == "tmax":
            field = times[m][np.nanargmax(np.nan_to_num(sub, nan=-np.inf), axis=0)]
            label = "time of maximum (s)"
        else:
            field = {"mean": np.nanmean, "std": np.nanstd, "min": np.nanmin, "max": np.nanmax}[stat](sub, axis=0)
            label = f"{stat} of {q} ({u})"
        title = f"{stat.upper()} of {q} over {times[m][0]:.1f}–{times[m][-1]:.1f} s ({m.sum()} frames)"
        it = None
    else:
        it = int(np.abs(times - timestep).argmin())
        field = data[it]
        label = f"{q} ({u})"
        title = f"{q} | t = {times[it]:.1f} s"
    if cut_at is not None:
        title += f" | 3-D slice cut at {cut_axis or 'z'} = {cut_at:.3f} m"
    if masked:
        title += " | obstructions masked"

    fig, ax = plt.subplots(figsize=(11, 7.5))
    ext, lim = fds_utils._slice_extent(slc, [ca[0], ca[-1], cb[0], cb[-1]], field.T)
    kw = dict(origin="lower", extent=ext, cmap=cmap, aspect="equal")
    if vmin is not None and mode != "stat" or (vmin is not None and stat != "tmax"):
        kw["vmin"] = vmin
    if vmax is not None and mode != "stat" or (vmax is not None and stat != "tmax"):
        kw["vmax"] = vmax
    im = fds_utils._imshow(ax, np.ma.masked_invalid(field).T, **kw)
    cbar = fig.colorbar(im, ax=ax, orientation="horizontal", pad=0.1, shrink=0.8)
    cbar.set_label(label)

    if vectors and it is not None:
        comps = _global_vectors(slc, [da, db]) if cut_at is None else None
        if comps is None:
            comps = _sibling_velocity(sim, slc, [da, db], cut_at)
        if comps is None:
            raise ValueError("No matching U/V/W-VELOCITY slices in this plane — add VECTOR=T to the &SLCF line")
        s = max(1, int(vector_stride))
        A, B = np.meshgrid(ca, cb, indexing="ij")
        U, V = comps[0][it], comps[1][it]
        if U.shape == A.shape:
            ax.quiver(A[::s, ::s], B[::s, ::s], U[::s, ::s], V[::s, ::s], color="white", alpha=0.8,
                      scale_units="xy", angles="xy", width=0.0025)
            title += " | velocity vectors"
    ax.set_xlim(lim[0], lim[1])
    ax.set_ylim(lim[2], lim[3])
    ax.set_xlabel(f"{da} (m)")
    ax.set_ylabel(f"{db} (m)")
    ax.set_title(title, fontsize=12, color="#e94560")
    finite = field[np.isfinite(field)]
    return {"image_b64": fig_to_base64(fig),
            "stats": {"min": float(finite.min()) if finite.size else None,
                      "max": float(finite.max()) if finite.size else None,
                      "mean": float(finite.mean()) if finite.size else None},
            "actual_time": float(times[it]) if it is not None else None}


def slice_csv(sim: fdsreader.Simulation, slice_id, timestep: float, masked: bool = False,
              cut_axis: Optional[str] = None, cut_value: Optional[float] = None) -> tuple[bytes, str]:
    """Long-format CSV (coord_a, coord_b, value) of one slice frame."""
    slc = _resolve_slice(sim, slice_id)
    cut = {"axis": cut_axis, "value": cut_value} if cut_axis else None
    data, ca, cb, da, db, _ = slice_frames(slc, masked, cut)
    times = np.asarray(slc.times, dtype=float)
    it = int(np.abs(times - timestep).argmin())
    A, B = np.meshgrid(ca, cb, indexing="ij")
    q = _qname(slc.quantity)
    out = io.StringIO()
    out.write(f"# {sim.chid} slice {slice_id} {q} ({_qunit(slc.quantity)}) t={times[it]:.3f} s\n{da},{db},{q}\n")
    np.savetxt(out, np.column_stack([A.ravel(), B.ravel(), data[it].ravel()]), delimiter=",", fmt="%.6g")
    return out.getvalue().encode(), f"{sim.chid}_slice{slice_id}_t{times[it]:.1f}s.csv"


# ═══════════════════════════════════════════════════════════════════════════
#  BOUNDARIES: statistics + CSV
# ═══════════════════════════════════════════════════════════════════════════

def render_boundary_stat(sim: fdsreader.Simulation, obst_id, quantity: str, orientation: int,
                         stat: str = "max", t_range: Optional[list[float]] = None, cmap: str = "hot") -> dict:
    """Temporal statistic (max / mean / min / std / tmax) of one obstruction face."""
    _apply_dark_style()
    obst = _resolve_obst(sim, obst_id)
    arr = np.asarray(fds_utils._get_bndf_arr(obst, quantity, int(orientation)), dtype=float)
    times = np.asarray(obst.times, dtype=float)
    m = np.ones(len(times), bool)
    if t_range and len(t_range) == 2:
        m = (times >= t_range[0]) & (times <= t_range[1])
    sub = arr[m]
    if stat == "tmax":
        field = times[m][np.nanargmax(np.nan_to_num(sub, nan=-np.inf), axis=0)]
        label = "time of maximum (s)"
    else:
        field = {"mean": np.nanmean, "std": np.nanstd, "min": np.nanmin, "max": np.nanmax}[stat](sub, axis=0)
        label = f"{stat} {quantity}"
    a, b = fds_utils._ORIENT_DIRS.get(int(orientation), ("x", "y"))
    bb = _ext6(obst.bounding_box) or [0, 1, 0, 1, 0, 1]
    ia, ib = "xyz".index(a), "xyz".index(b)
    ext = [bb[2 * ia], bb[2 * ia + 1], bb[2 * ib], bb[2 * ib + 1]]
    fig, ax = plt.subplots(figsize=(10, 7))
    im = fds_utils._imshow(ax, np.ma.masked_invalid(field).T, origin="lower", cmap=cmap, aspect="equal",
                           extent=fds_utils._face_extent(obst, quantity, int(orientation), ext))
    ax.set_xlim(ext[0], ext[1])
    ax.set_ylim(ext[2], ext[3])
    fig.colorbar(im, ax=ax, orientation="horizontal", pad=0.1, shrink=0.8).set_label(label)
    ax.set_xlabel(f"{a} (m)")
    ax.set_ylabel(f"{b} (m)")
    ax.set_title(f"{obst.id} face {orientation}: {stat.upper()} of {quantity} over {times[m][0]:.1f}–{times[m][-1]:.1f} s",
                 fontsize=12, color="#e94560")
    finite = field[np.isfinite(field)]
    return {"image_b64": fig_to_base64(fig),
            "stats": {"min": float(finite.min()) if finite.size else None, "max": float(finite.max()) if finite.size else None}}


def boundary_csv(sim: fdsreader.Simulation, obst_id, quantity: str, orientation: int) -> tuple[bytes, str]:
    """Face-mean, face-max and face-min of a boundary quantity versus time."""
    obst = _resolve_obst(sim, obst_id)
    arr = np.asarray(fds_utils._get_bndf_arr(obst, quantity, int(orientation)), dtype=float)
    times = np.asarray(obst.times, dtype=float)
    flat = arr.reshape(len(times), -1)
    out = io.StringIO()
    out.write(f"# {sim.chid} obstruction {obst.id} orientation {orientation} {quantity}\nTime,mean,max,min\n")
    np.savetxt(out, np.column_stack([times, np.nanmean(flat, 1), np.nanmax(flat, 1), np.nanmin(flat, 1)]),
               delimiter=",", fmt="%.6g")
    return out.getvalue().encode(), f"{sim.chid}_{obst.id}_{orientation}_{quantity.replace(' ', '_')}.csv"


# ═══════════════════════════════════════════════════════════════════════════
#  PARTICLES: tracks + statistics over time
# ═══════════════════════════════════════════════════════════════════════════

def _particle_class(sim, class_index):
    parts = sim.particles
    return parts[int(class_index)]


def render_particle_tracks(sim: fdsreader.Simulation, class_index: int = 0, n_tracks: int = 25,
                           plane: str = "xz", color_quantity: Optional[str] = None, cmap: str = "viridis") -> dict:
    """Trajectories of individual particles followed by tag (Particle.tags / filter_by_tag)."""
    _apply_dark_style()
    part = _particle_class(sim, class_index)
    tags_per_t = part.tags
    times = np.asarray(_try(lambda: sim.particles.times, list(range(len(tags_per_t)))), dtype=float)
    counts = {}
    for tg in tags_per_t:
        for t in np.asarray(tg).ravel():
            counts[int(t)] = counts.get(int(t), 0) + 1
    if not counts:
        raise ValueError("No particles with tags in this class")
    chosen = [t for t, _ in sorted(counts.items(), key=lambda kv: -kv[1])[:max(1, int(n_tracks))]]
    i, j, a, b = _PLANES[plane]
    fig, ax = plt.subplots(figsize=(11, 7.5))
    sc = None
    for k, tag in enumerate(chosen):
        xs, ys, cs = [], [], []
        for it, (tg, pos) in enumerate(zip(tags_per_t, part.positions)):
            hit = np.where(np.asarray(tg) == tag)[0]
            if hit.size:
                p = np.asarray(pos)[hit[0]]
                xs.append(p[i]); ys.append(p[j])
                if color_quantity:
                    cs.append(float(np.asarray(part.data[color_quantity][it])[hit[0]]))
        if len(xs) < 2:
            continue
        ax.plot(xs, ys, "-", color=COLORS[k % len(COLORS)], lw=0.8, alpha=0.7)
        if color_quantity:
            sc = ax.scatter(xs, ys, c=cs, cmap=cmap, s=8, zorder=3)
        else:
            ax.plot(xs[0], ys[0], "o", color=COLORS[k % len(COLORS)], ms=3)
    if sc is not None:
        fig.colorbar(sc, ax=ax, label=color_quantity)
    ax.set_xlabel(f"{a} (m)")
    ax.set_ylabel(f"{b} (m)")
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    if 0.25 < (y1 - y0) / max(x1 - x0, 1e-9) < 4:      # equal aspect only when it stays readable
        ax.set_aspect("equal")
    ax.grid(True, alpha=0.2)
    ax.set_title(f"{part.class_name if hasattr(part, 'class_name') else getattr(part, 'id', 'particles')}: "
                 f"{len(chosen)} longest-lived particle tracks", fontsize=12, color="#e94560")
    return {"image_b64": fig_to_base64(fig), "n_tracks": len(chosen), "n_unique_tags": len(counts)}


def render_particle_timeseries(sim: fdsreader.Simulation, class_index: int = 0,
                               quantity: Optional[str] = None) -> dict:
    """Number of particles and mean/min/max of a quantity versus time."""
    _apply_dark_style()
    part = _particle_class(sim, class_index)
    positions = part.positions
    times = np.asarray(_try(lambda: sim.particles.times, list(range(len(positions)))), dtype=float)
    n = np.array([len(p) for p in positions])
    ncols = 2 if quantity else 1
    fig, axes = plt.subplots(ncols, 1, figsize=(12, 4 * ncols + 1), sharex=True, squeeze=False)
    axes[0, 0].plot(times[:len(n)], n, color="#53d8fb", lw=1.5)
    axes[0, 0].set_ylabel("Particles in domain")
    axes[0, 0].grid(True, alpha=0.3)
    if quantity:
        vals = part.data[quantity]
        mean = np.array([np.nanmean(v) if len(v) else np.nan for v in vals])
        lo = np.array([np.nanmin(v) if len(v) else np.nan for v in vals])
        hi = np.array([np.nanmax(v) if len(v) else np.nan for v in vals])
        ax = axes[1, 0]
        ax.fill_between(times[:len(mean)], lo, hi, color="#f5a623", alpha=0.25, label="min–max")
        ax.plot(times[:len(mean)], mean, color="#f5a623", lw=1.6, label="mean")
        ax.set_ylabel(quantity)
        ax.legend()
        ax.grid(True, alpha=0.3)
    axes[-1, 0].set_xlabel("Time (s)")
    axes[0, 0].set_title("Particle statistics over time (sampled particles, weights not applied)", color="#e94560")
    fig.tight_layout()
    return {"image_b64": fig_to_base64(fig), "max_count": int(n.max()) if n.size else 0}


# ═══════════════════════════════════════════════════════════════════════════
#  3-D SCENE (Plotly JSON)
# ═══════════════════════════════════════════════════════════════════════════

_DEFAULT_RGB = (0.71, 0.73, 0.76)


def obstruction_pieces(o) -> list:
    """[(extent6, {orientation: (r, g, b) 0-1}, alpha)] per piece, coloured as Smokeview does from the .smv
    (FDS dump.f90/read.f90 COLOR_INDICATOR): -3 = the &OBST COLOR/RGB and TRANSPARENCY on every face, -1 = each
    face its SURF colour, -2 = not drawn (FDS hides an obstruction lying inside a finer mesh); COLOR='INVISIBLE'
    (transparency 0) on the OBST, or on the SURF of every face, is not drawn either."""
    ci = _try(lambda: int(o.color_index), -1)
    if ci == -2:
        return []
    rgba = tuple(_floats(getattr(o, "rgba", ())) or ())
    out = []
    for so in _try(lambda: list(o._all_subobstructions), []) or []:
        e = _ext6(_try(lambda so=so: so.extent))
        if not e:
            continue
        if ci == -3 and len(rgba) >= 3:
            alpha = rgba[3] if len(rgba) > 3 else 1.0
            if alpha <= 0:
                return []
            cols = {k: rgba[:3] for k in (-1, 1, -2, 2, -3, 3)}
        else:
            cols, alpha, n_inv = {}, 1.0, 0
            sides = getattr(so, "side_surfaces", None) or ()
            for k, s in zip((-1, 1, -2, 2, -3, 3), sides):
                rgb = _floats(getattr(s, "rgb", None))
                if rgb and max(rgb) > 1:
                    rgb = [v / 255 for v in rgb]
                cols[k] = tuple((rgb or _DEFAULT_RGB)[:3])
                t = getattr(s, "transparency", None)
                if t is not None and float(t) <= 0:      # &SURF COLOR='INVISIBLE'
                    n_inv += 1
                elif t is not None:
                    alpha = min(alpha, float(t))
            if sides and n_inv == len(sides):
                continue
            for k in (-1, 1, -2, 2, -3, 3):
                cols.setdefault(k, _DEFAULT_RGB)
        out.append((e, cols, alpha))
    return out


def _box_mesh(e):
    x0, x1, y0, y1, z0, z1 = e
    x = [x0, x1, x1, x0, x0, x1, x1, x0]
    y = [y0, y0, y1, y1, y0, y0, y1, y1]
    z = [z0, z0, z0, z0, z1, z1, z1, z1]
    i = [0, 0, 4, 4, 0, 0, 3, 3, 0, 0, 1, 1]
    j = [1, 2, 5, 6, 1, 5, 2, 6, 3, 7, 2, 6]
    k = [2, 3, 6, 7, 5, 4, 6, 7, 7, 4, 6, 5]
    return x, y, z, i, j, k


def ge_files(sim) -> list:
    """The .ge files (FDS geom.f90 WRITE_GEOM) of the run's GEOM shapes that exist on disk, without repeats."""
    out = []
    for g in _try(lambda: list(sim.geoms), []) or []:
        p = getattr(g, "file_path", None)
        if p and p not in out and os.path.isfile(p):
            out.append(p)
    return out


def read_ge(path) -> tuple:
    """Static frame of a .ge file: records ONE, VERSION, (0, 0, 1), TIME, (N_VERTS, N_FACES, N_VOLUS), VERTS(3n),
    FACES(3n, 1-based), SURF_IDS(n, 0-based like the .smv SURFACE list), TFACES (geom.f90 OUTGEOM)."""
    b = np.fromfile(path, np.uint8)
    recs, o = [], 0
    while o + 4 <= len(b) and len(recs) < 8:
        n = int(b[o:o + 4].view("<i4")[0])
        recs.append(b[o + 4:o + 4 + n]); o += 8 + n
    if len(recs) < 5:
        raise ValueError(f"{os.path.basename(path)}: no geometry written")
    nv, nf, _ = (int(v) for v in recs[4][:12].view("<i4"))
    if not nv or not nf or len(recs) < 8:
        return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.uint32), np.zeros(0, int)
    V = recs[5].view("<f4").reshape(nv, 3).copy()
    F = (recs[6].view("<i4").reshape(nf, 3) - 1).astype(np.uint32)
    return V, F, recs[7].view("<i4").astype(int)


class GeomShapes:
    """The GEOM shapes of a run from its .ge files, shaped like a fdsreader GeomBoundary with no output
    (vertices, 0-based faces, surf_ind): a run stopped before its first BNDE output still shows its terrain."""
    quantity = "GEOM shapes"
    times = []

    def __init__(self, sim):
        Vs, Fs, Ss, n = [], [], [], 0
        for p in ge_files(sim):
            V, F, si = read_ge(p)
            Vs.append(V); Fs.append(F.astype(np.int64) + n); Ss.append(si); n += len(V)
        if not Vs:
            raise ValueError("No GEOM geometry (.ge) in this run")
        self.vertices, self.faces, self.surf_ind = np.concatenate(Vs), np.concatenate(Fs), np.concatenate(Ss)


def geom_source(sim, index: int):
    """sim.geom_data[index], or the GEOM shapes (GeomShapes) for index -1."""
    return GeomShapes(sim) if int(index) < 0 else sim.geom_data[int(index)]


_DECIMATED: dict = {}


def _decimate_mesh(V: np.ndarray, F: np.ndarray, max_tri: int) -> tuple:
    """Thin a triangle mesh to at most max_tri faces by vertex clustering, so the surface stays closed
    (keeping every k-th triangle instead left a striped, see-through terrain). Vertices are merged per
    cubic cell (cell grown until the face count fits), faces that collapse are dropped and duplicates merged.
    Returns (V2, F2, vmap, inv): vmap maps each original vertex to its new one, inv each original face to its
    new face (-1 if it collapsed), for carrying per-vertex and per-face values over."""
    n = len(F)
    if n <= max_tri:
        return V, F, np.arange(len(V)), np.arange(n)
    import hashlib
    h = hashlib.blake2b(digest_size=16)
    for arr in (V[:: max(1, len(V) // 4096)], F[:: max(1, n // 4096)]):
        h.update(np.ascontiguousarray(arr).tobytes())
    key = (len(V), n, int(max_tri), h.hexdigest())
    if key in _DECIMATED:
        return _DECIMATED[key]
    lo = V.min(axis=0)
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1).sum()
    cell = max(np.sqrt(2.0 * area / max_tri), 1e-9)
    for _ in range(40):
        q = np.floor((V - lo) / cell).astype(np.int64)          # < 2**21 per axis once cell > extent / 2e6
        if q.max() >= 1 << 21:
            cell *= 1.25
            continue
        vkeys, vmap = np.unique((q[:, 0] << 42) | (q[:, 1] << 21) | q[:, 2], return_inverse=True)
        vmap = vmap.ravel()
        G = vmap[F]
        good = (G[:, 0] != G[:, 1]) & (G[:, 1] != G[:, 2]) & (G[:, 0] != G[:, 2])
        srt = np.sort(G[good], axis=1)
        if len(vkeys) >= 1 << 21:
            cell *= 1.25
            continue
        fkeys, first, finv = np.unique((srt[:, 0] << 42) | (srt[:, 1] << 21) | srt[:, 2],
                                       return_index=True, return_inverse=True)
        if len(fkeys) <= max_tri:
            break
        cell *= 1.25
    cnt = np.bincount(vmap, minlength=len(vkeys)).astype(float)
    V2 = np.stack([np.bincount(vmap, weights=V[:, k], minlength=len(vkeys)) / cnt for k in range(3)], axis=1)
    F2 = G[good][first]                       # orientation of the first face of each group
    inv = np.full(n, -1, np.int64)
    inv[np.flatnonzero(good)] = finv.ravel()
    out = (V2, F2, vmap, inv)
    if len(_DECIMATED) > 8:
        _DECIMATED.clear()
    _DECIMATED[key] = out
    return out


def _face_mean(vals: np.ndarray, inv: np.ndarray, n_new: int) -> np.ndarray:
    """Mean of the finite original per-face values over each new face (NaN if none)."""
    vals = np.asarray(vals, float)
    ok = (inv >= 0) & np.isfinite(vals)
    s = np.bincount(inv[ok], weights=vals[ok], minlength=n_new)
    c = np.bincount(inv[ok], minlength=n_new)
    with np.errstate(invalid="ignore", divide="ignore"):
        return s / c


def _face_pick(items, inv: np.ndarray, n_new: int) -> list:
    """For each new face, the item of the first original face merged into it (e.g. its SURF colour)."""
    first = np.full(n_new, -1, np.int64)
    idx = np.flatnonzero(inv >= 0)
    order = idx[np.argsort(inv[idx], kind="stable")]
    g = inv[order]
    starts = np.r_[True, g[1:] != g[:-1]]
    first[g[starts]] = order[starts]
    return [items[i] for i in first]


SMOKE_DETAIL = {"coarse": 30000, "medium": 80000, "fine": 200000}


def _block_max(field: np.ndarray, coords: list, max_points: int) -> tuple:
    """Shrink a 3-D field to <= max_points by taking the max over equal blocks (a thin flame sheet
    survives, a plain stride would skip it); each block sits at the mean of its node coordinates."""
    n = np.array(field.shape, dtype=float)
    f = np.ones(3, dtype=int)
    while np.prod(np.ceil(n / f)) > max_points:
        a = int(np.argmax(np.ceil(n / f)))          # coarsen the axis that still has the most blocks
        f[a] += 1
    out, cs = field, []
    for a in range(3):
        idx = np.arange(0, field.shape[a], f[a])
        out = np.maximum.reduceat(out, idx, axis=a)
        cnt = np.diff(np.append(idx, field.shape[a]))
        cs.append(np.add.reduceat(np.asarray(coords[a], float), idx) / cnt)
    return out, cs, f


_RUN_RANGE: dict = {}


def _volume_run_range(sim, kind: str, index: int, vol) -> tuple:
    """(min, max) of a LazyVolume over every frame, in one pass of a few hundred MB at a time, cached per case
    (np.nanmax on the LazyVolume itself rebuilt the whole run frame by frame, 30-130 s on every render)."""
    key = (id(sim), getattr(sim, "smv_file_path", ""), kind, int(index))
    if key not in _RUN_RANGE:
        lo, hi = np.inf, -np.inf
        subs = list(getattr(vol.obj, "subsmokes", None) or getattr(vol.obj, "subplots", None) or [])
        # each mesh's own values: merging every block onto the finest grid first only to take min/max cost
        # minutes on mixed-resolution runs and can only lose extremes
        blocks = ((None, np.asarray(s.data)) for s in subs) if subs else vol.blocks()
        for _, b in blocks:
            for t0 in range(0, len(b), 64):
                c = np.asarray(b[t0:t0 + 64], dtype=np.float32)
                fin = c[np.isfinite(c)]
                if fin.size:
                    lo, hi = min(lo, float(fin.min())), max(hi, float(fin.max()))
        _RUN_RANGE[key] = (lo, hi) if np.isfinite(hi) else (0.0, 0.0)
    return _RUN_RANGE[key]


def _smoke_volume_trace(sim, smoke_index: int, time: float, detail: str, opacity: float,
                        threshold: float) -> tuple:
    """Plotly volume trace for one Smoke3D quantity at the output time nearest `time`."""
    smoke = sim.smoke_3d[int(smoke_index)]
    vol = fds_utils.LazyVolume(smoke)                    # only the frame shown is merged
    coords = vol.coords
    times = np.asarray(smoke.times, dtype=float)[:vol.shape[0]]
    it = int(np.abs(times - time).argmin())
    field = np.nan_to_num(np.asarray(vol[it], float), nan=0.0)
    cs = []
    for a, d in enumerate("xyz"):
        c = np.asarray(coords[d], float).ravel() if isinstance(coords, dict) and d in coords else np.array([])
        if len(c) != field.shape[a]:
            e = _ext6(sim.meshes[0].extent) if len(sim.meshes) == 1 else None
            lo = min(float(getattr(m.extent, f"{d}_start")) for m in sim.meshes) if e is None else e[2 * a]
            hi = max(float(getattr(m.extent, f"{d}_end")) for m in sim.meshes) if e is None else e[2 * a + 1]
            c = np.linspace(lo, hi, field.shape[a])
        cs.append(c)
    small, (cx, cy, cz), f = _block_max(field, cs, SMOKE_DETAIL.get(detail, SMOKE_DETAIL["medium"]))
    name = _qname(smoke.quantity)
    unit = _try(lambda: smoke.quantity.unit, "") or ""
    low = name.upper()
    gas = "SOOT" in low or "DENSITY" in low or "FRACTION" in low
    # HRRPUV / temperature: colour range fixed over the whole run so frames compare. Soot: the run max is
    # an in-flame peak that would leave ordinary smoke invisible, so scale to this frame (99.5th pct).
    lo = 0.0
    if gas:
        pos = field[field > 0]
        vmax, basis = (float(np.percentile(pos, 99.5)) if pos.size else 0.0), "this frame's 99.5th pct"
    else:
        lo, vmax = _volume_run_range(sim, "smoke3d", smoke_index, vol)
        basis = "run max"
    if vmax <= lo:
        why = ""
        if "HRRPUV" in low:      # smvv.f90: CHAR(NINT(254*HRRPUV/HRRPUV_MAX_SMV)), HRRPUV_MAX_SMV = 1200 kW/m3 by default
            why = (" in the file: FDS stores Smoke3D HRRPUV as bytes of 0 to HRRPUV_MAX_SMV (1200 kW/m³ by default), so"
                   " anything under ~2.4 kW/m³ is written as 0, as on coarse WUI cells; use an HRRPUV slice instead")
        return None, f"Smoke3D {name} is zero everywhere" + (" at this time" if gas else why)
    vmin = lo + float(np.clip(threshold, 0.0, 0.99)) * (vmax - lo)
    X, Y, Z = np.meshgrid(cx, cy, cz, indexing="ij")
    scale = ([[0, "#f2f2f2"], [0.5, "#a0a0a0"], [1, "#505050"]] if gas else "Hot" if "HRR" in low else "Jet")
    op = float(np.clip(opacity, 0.02, 1.0))
    trace = {"type": "volume", "x": X.ravel().round(4).tolist(), "y": Y.ravel().round(4).tolist(),
             "z": Z.ravel().round(4).tolist(), "value": small.ravel().astype(np.float32).round(5).tolist(),
             "isomin": vmin, "isomax": vmax, "cmin": vmin if gas else lo, "cmax": vmax, "surface": {"count": 15}, "caps": {"x": {"show": False},
             "y": {"show": False}, "z": {"show": False}}, "opacity": op,
             "opacityscale": [[0, 0], [0.15, 0.25], [0.5, 0.6], [1, 1]],
             "colorscale": scale, "name": f"Smoke3D {name}", "showlegend": True,
             "colorbar": {"title": f"{name} ({unit})" if unit else name, "len": 0.45, "x": 1.0, "y": 0.25},
             "hovertemplate": "x %{x:.2f} y %{y:.2f} z %{z:.2f}<br>%{value:.4g}<extra>" + name + "</extra>"}
    if not gas:
        trace["_unit"], trace["_quantity"] = unit, name     # shares its colour range with same-unit layers
    note = (f"Smoke3D {name} t = {times[it]:.2f} s, {field.shape[0]}×{field.shape[1]}×{field.shape[2]} nodes"
            + (f" → block max {f[0]}×{f[1]}×{f[2]} ({small.size} points)" if f.max() > 1 else "")
            + f", shown above {vmin:.4g}, colour top {vmax:.4g} ({basis})")
    return trace, note


def scene_payload(sim: fdsreader.Simulation, time: float = 0.0, layers: Optional[list[str]] = None,
                  iso_index: Optional[int] = None, iso_level: Optional[int] = None,
                  geom_index: Optional[int] = None, gslice_index: Optional[int] = None,
                  slice_index: Optional[int] = None, part_index: Optional[int] = None,
                  max_triangles: int = 60000, geom_colour: str = "data",
                  smoke_index: Optional[int] = None, smoke_detail: str = "medium",
                  smoke_opacity: float = 0.5, smoke_threshold: float = 0.05, obst_opacity: float = 0.55) -> dict:
    """Plotly traces for an interactive 3-D view at `time`."""
    layers = layers or ["meshes", "obstructions", "devices"]
    traces, notes = [], []

    if "meshes" in layers:
        for k, m in enumerate(_try(lambda: list(sim.meshes), [])):
            e = _ext6(m.extent)
            if not e:
                continue
            x0, x1, y0, y1, z0, z1 = e
            xs, ys, zs = [], [], []
            for (a, b) in [((x0, y0, z0), (x1, y0, z0)), ((x1, y0, z0), (x1, y1, z0)), ((x1, y1, z0), (x0, y1, z0)), ((x0, y1, z0), (x0, y0, z0)),
                           ((x0, y0, z1), (x1, y0, z1)), ((x1, y0, z1), (x1, y1, z1)), ((x1, y1, z1), (x0, y1, z1)), ((x0, y1, z1), (x0, y0, z1)),
                           ((x0, y0, z0), (x0, y0, z1)), ((x1, y0, z0), (x1, y0, z1)), ((x1, y1, z0), (x1, y1, z1)), ((x0, y1, z0), (x0, y1, z1))]:
                xs += [a[0], b[0], None]; ys += [a[1], b[1], None]; zs += [a[2], b[2], None]
            # one legend entry for all meshes (a WUI case has 16+); hover still names the mesh
            traces.append({"type": "scatter3d", "mode": "lines", "x": xs, "y": ys, "z": zs, "name": "mesh outlines",
                           "legendgroup": "meshes", "showlegend": not any(t.get("legendgroup") == "meshes" for t in traces),
                           "text": [f"mesh {m.id}"] * len(xs), "hoverinfo": "text",
                           "line": {"color": COLORS[k % len(COLORS)], "width": 2, "dash": "dash"}})

    if "obstructions" in layers:
        groups, hidden = {}, 0          # one trace per FDS TRANSPARENCY: Plotly's opacity is per trace
        # _box_mesh's 12 triangles in face order -z, -z, +z, +z, -y, -y, +y, +y, -x, -x, +x, +x
        tri_face = (-3, -3, 3, 3, -2, -2, 2, 2, -1, -1, 1, 1)
        for o in _try(lambda: list(sim.obstructions), []):
            if not obstruction_visible(o, [time])[0]:
                hidden += 1
                continue
            for e, cols, alpha in obstruction_pieces(o):     # pieces in their FDS colours, not the bounding box
                X, Y, Z, I, J, K, FC = groups.setdefault(round(float(alpha), 3), ([], [], [], [], [], [], []))
                x, y, z, i, j, k = _box_mesh(e)
                off = len(X)
                X += x; Y += y; Z += z
                I += [v + off for v in i]; J += [v + off for v in j]; K += [v + off for v in k]
                FC += ["rgb({:.0f},{:.0f},{:.0f})".format(*[c * 255 for c in cols[f]]) for f in tri_face]
        op = float(np.clip(obst_opacity, 0.02, 1.0))
        for alpha, (X, Y, Z, I, J, K, FC) in sorted(groups.items(), reverse=True):
            # meta.fds_alpha lets the page's opacity slider restyle without asking the server again
            traces.append({"type": "mesh3d", "x": X, "y": Y, "z": Z, "i": I, "j": J, "k": K,
                           "name": "obstructions" + (f" (TRANSPARENCY {alpha:g})" if alpha < 1 else ""),
                           "facecolor": FC, "opacity": op * alpha, "meta": {"fds_alpha": alpha},
                           "flatshading": True, "hoverinfo": "name", "showlegend": True})
        if hidden:
            notes.append(f"{hidden} obstruction(s) hidden at t = {time:g} s")

    if "devices" in layers:
        pts = [(k, d.position) for k, d in fds_utils.device_index(sim).items()
               if k != "Time" and getattr(d, "position", None) is not None]
        if pts:
            P = np.array([p for _, p in pts], dtype=float)
            traces.append({"type": "scatter3d", "mode": "markers", "x": P[:, 0].tolist(), "y": P[:, 1].tolist(),
                           "z": P[:, 2].tolist(), "text": [k for k, _ in pts], "name": "devices",
                           "marker": {"size": 3, "color": "#f5a623"}, "hoverinfo": "text"})

    if "isosurface" in layers and iso_index is not None:
        iso = sim.isosurfaces[int(iso_index)]
        n_frames = fds_utils.iso_frame_count(iso)
        itimes = np.asarray(iso.times, dtype=float)[:n_frames]
        it = int(np.abs(itimes - time).argmin())
        verts, tris, colors = iso.to_global(it)
        levels = _floats(_try(lambda: iso.levels))
        vq = _try(lambda: iso.v_quantity)                # &ISOF QUANTITY2: what the surface is coloured by
        vname = _qname(vq) if vq is not None else "iso colour"
        vunit = _try(lambda: vq.unit, "") or ""
        coloured = []
        for li, tri in enumerate(tris):
            if iso_level is not None and li != int(iso_level):
                continue
            V = np.asarray(verts, dtype=float)
            V, tri, vmap, _ = _decimate_mesh(V, np.asarray(tri, dtype=np.int64), max_triangles)
            if not len(tri):
                continue
            tr = {"type": "mesh3d", "x": V[:, 0].tolist(), "y": V[:, 1].tolist(), "z": V[:, 2].tolist(),
                  "i": tri[:, 0].tolist(), "j": tri[:, 1].tolist(), "k": tri[:, 2].tolist(), "opacity": 0.6,
                  "name": f"{_qname(iso.quantity)} = {levels[li] if levels else li}", "showlegend": True,
                  "color": ["#e94560", "#f5a623", "#53d8fb", "#7ed321"][li % 4]}
            if colors is not None and _try(lambda: len(colors) == len(vmap), False):
                cv = np.asarray(colors, dtype=float).ravel()
                cv = np.bincount(vmap, weights=cv, minlength=len(V)) / np.bincount(vmap, minlength=len(V))
                tr.pop("color")
                tr.update({"intensity": cv.tolist(), "colorscale": "Jet",
                           "colorbar": {"title": f"{vname} ({vunit})" if vunit else vname, "len": 0.45, "x": 1.0, "y": 0.75}})
                coloured.append((tr, cv))
            traces.append(tr)
        if coloured:      # one colour range and one colour bar for every level, so a colour means one value
            fin = np.concatenate([cv[np.isfinite(cv)] for _, cv in coloured])
            if fin.size:
                for k, (tr, _) in enumerate(coloured):
                    tr.update({"cmin": float(fin.min()), "cmax": float(fin.max()), "showscale": k == 0})
        notes.append(f"isosurface t = {float(itimes[it]):.2f} s" + (f", coloured by {vname}" if coloured else ""))

    if "geom" in layers and geom_index is not None:
        gb = geom_source(sim, geom_index)
        if int(geom_index) < 0:
            geom_colour = "surface"          # no boundary output: SURF colours only
        V_all = np.asarray(gb.vertices, dtype=float)
        F_all = np.asarray(gb.faces, dtype=int)
        V, F, _, finv = _decimate_mesh(V_all, F_all, max_triangles)
        if len(F) < len(F_all):
            notes.append(f"GEOM shown with {len(F):,} of {len(F_all):,} faces (vertices merged; Smokeview draws all)")
        tr = {"type": "mesh3d", "x": V[:, 0].tolist(), "y": V[:, 1].tolist(), "z": V[:, 2].tolist(),
              "i": F[:, 0].tolist(), "j": F[:, 1].tolist(), "k": F[:, 2].tolist(),
              "name": f"GEOM {_qname(gb.quantity)}", "showlegend": True}
        times = _try(lambda: np.asarray(gb.times, dtype=float))
        surf = geom_surface_colours(sim, gb) if geom_colour == "surface" else None
        if surf is not None:
            fc = surf["facecolor"]
            tr["facecolor"] = fc if len(F) == len(F_all) else _face_pick(fc, finv, len(F))
            tr["name"] = "GEOM by SURF: " + ", ".join(surf["surfaces"])
            notes.append("GEOM coloured by SURF_ID " + ("(.ge file; no GEOM boundary output in this run)" if int(geom_index) < 0
                                                        else "(GeomBoundary.surf_ind)"))
        elif times is not None and len(times):
            it = int(np.abs(times - time).argmin())
            vals = fds_utils.undetermined_to_nan(gb.quantity, gb.frame(it))   # one frame, not the whole run
            gunit = _try(lambda: gb.quantity.unit, "") or ""
            if len(vals) == len(F_all):
                vals = _face_mean(vals, finv, len(F)) if len(F) < len(F_all) else np.asarray(vals, float)
                ok = np.isfinite(vals)
                if not ok.all():         # e.g. FIRE ARRIVAL TIME not reached yet: grey, outside the colour scale
                    traces.append({"type": "mesh3d", "x": tr["x"], "y": tr["y"], "z": tr["z"],
                                   "i": F[~ok, 0].tolist(), "j": F[~ok, 1].tolist(), "k": F[~ok, 2].tolist(),
                                   "color": "#8a8f98", "name": f"GEOM {_qname(gb.quantity)}: no value", "showlegend": True})
                    tr.update({"i": F[ok, 0].tolist(), "j": F[ok, 1].tolist(), "k": F[ok, 2].tolist()})
                    notes.append(f"{int((~ok).sum())} GEOM faces have no value yet (grey)")
                tr.update({"intensitymode": "cell", "intensity": vals[ok].tolist(),
                           "colorscale": "Hot", "colorbar": {"title": _qname(gb.quantity) + (f" ({gunit})" if gunit else ""),
                                                             "len": 0.45, "x": 1.0, "y": 0.25}})
                if not ok.any():         # empty i/j/k: Plotly would triangulate the vertices itself
                    tr = None
            notes.append(f"GEOM boundary t = {times[it]:.2f} s")
        else:
            tr["color"] = "#b0b0c0"
        if tr is not None:
            traces.append(tr)

    if "geomslice" in layers and gslice_index is not None:
        # raw .gsf/.sf read (fdsreader 1.13 gives one frame and misreads node-centred values)
        G = fds_utils.geomslice_parts(sim, int(gslice_index))
        V, F = np.asarray(G["V"], dtype=float), np.asarray(G["F"], dtype=int)
        vals, t_g = fds_utils.geomslice_frame(G, time)
        tr = {"type": "mesh3d", "x": V[:, 0].tolist(), "y": V[:, 1].tolist(), "z": V[:, 2].tolist(),
              "i": F[:, 0].tolist(), "j": F[:, 1].tolist(), "k": F[:, 2].tolist(), "showlegend": True}
        if G["type"] == "CUT_CELLS":     # FDS writes 0 for every cut-cell value: the cells only
            tr.update({"name": "cut-cell grid", "color": "#c8ccd4", "flatshading": True})
            notes.append("cut-cell grid (CUT_CELLS slices carry no values)")
        else:
            lo, hi = fds_utils.geomslice_range(G)
            unit = _try(lambda: G["quantity"].unit, "") or ""
            tr.update({"name": f"geom-slice {_qname(G['quantity'])}", "colorscale": "Jet", "cmin": lo, "cmax": hi,
                       "intensity": np.nan_to_num(vals, nan=lo).tolist(),
                       "colorbar": {"title": _qname(G["quantity"]) + (f" ({unit})" if unit else ""), "len": 0.45, "x": 1.12, "y": 0.75}})
            if G["per"] == "face":
                tr["intensitymode"] = "cell"
            notes.append(f"geometry slice ({G['type'] or 'GEOM'}) t = {t_g:.2f} s")
        traces.append(tr)

    if "slice" in layers and slice_index is not None:
        slc = _resolve_slice(sim, int(slice_index))      # range and no-frames checks
        data, ca, cb, da, db, _ = slice_frames(slc)
        times = np.asarray(slc.times, dtype=float)
        it = int(np.abs(times - time).argmin())
        field = data[it]
        normal = ({"x", "y", "z"} - {da, db}).pop()
        coords_all = slc.get_coordinates()
        pos = float(np.asarray(coords_all[normal]).ravel()[0])
        A, B = np.meshgrid(ca, cb, indexing="ij")
        coords = {da: A, db: B, normal: np.full_like(A, pos)}
        zagl = fds_utils.agl_heights(sim, slc, ca, cb) if (da, db) == ("x", "y") else None
        if zagl is not None:     # AGL_SLICE: drape on the terrain instead of the placeholder plane
            coords["z"] = np.where(np.isfinite(zagl), zagl, pos)
            notes.append(f"slice {fds_utils.slice_agl(sim, slc):g} m above terrain")
        fin = data[np.isfinite(data)]
        lo, hi = (float(fin.min()), float(fin.max())) if fin.size else (0.0, 1.0)
        unit = _try(lambda: slc.quantity.unit, "") or ""
        traces.append({"type": "surface", "x": coords["x"].tolist(), "y": coords["y"].tolist(), "z": coords["z"].tolist(),
                       "surfacecolor": np.nan_to_num(field, nan=lo).tolist(), "colorscale": "Jet",
                       # opaque when draped: a see-through sheet a few metres over the GEOM terrain
                       # blends into moire stripes in WebGL (Smokeview draws AGL slices opaque too)
                       "cmin": lo, "cmax": hi, "opacity": 1.0 if zagl is not None else 0.85,
                       "name": f"slice {_qname(slc.quantity)}", "showscale": True,
                       "colorbar": {"title": f"{_qname(slc.quantity)} ({unit})" if unit else _qname(slc.quantity),
                                    "len": 0.45, "x": 1.12, "y": 0.25},
                       "_unit": unit, "_quantity": _qname(slc.quantity)})
        notes.append(f"slice t = {times[it]:.2f} s")

    if "particles" in layers and part_index is not None:
        part = sim.particles[int(part_index)]
        ptimes = np.asarray(_try(lambda: sim.particles.times, []), dtype=float)
        it = int(np.abs(ptimes - time).argmin()) if len(ptimes) else 0
        P = np.asarray(part.positions[it], dtype=float)
        if len(P) > 20000:
            P = P[:: int(np.ceil(len(P) / 20000))]
        if len(P):
            traces.append({"type": "scatter3d", "mode": "markers", "x": P[:, 0].tolist(), "y": P[:, 1].tolist(),
                           "z": P[:, 2].tolist(), "name": f"particles ({len(P)})", "marker": {"size": 2, "color": "#53d8fb"}})
        notes.append(f"particles t = {ptimes[it] if len(ptimes) else 0:.2f} s")

    if "smoke3d" in layers and smoke_index is not None:
        tr, note = _smoke_volume_trace(sim, smoke_index, time, smoke_detail, smoke_opacity, smoke_threshold)
        if tr:
            traces.append(tr)
        notes.append(note)

    _share_colour_ranges(traces, notes)
    return {"traces": traces, "notes": notes}


def _share_colour_ranges(traces: list, notes: list) -> None:
    """Layers in the same unit (e.g. a TEMPERATURE slice and the Smoke3D temperature volume, both °C) get
    one colour range (the union of their run ranges), one colour scale and one colour bar, so a colour means
    the same value everywhere in the scene."""
    groups: dict = {}
    for tr in traces:
        if "_unit" in tr:
            groups.setdefault(tr["_unit"], []).append(tr)
    for unit, trs in groups.items():
        if len(trs) > 1 and unit:
            lo = min(tr["cmin"] for tr in trs)
            hi = max(tr["cmax"] for tr in trs)
            names = list(dict.fromkeys(tr["_quantity"] for tr in trs))
            for k, tr in enumerate(trs):
                tr["cmin"], tr["cmax"] = lo, hi
                tr["colorscale"] = trs[0]["colorscale"]
                tr["showscale"] = k == 0
                if k == 0:
                    tr["colorbar"] = dict(tr.get("colorbar", {}), title=f"{' / '.join(names)} ({unit})")
            notes.append(f"shared colour range {lo:.4g} – {hi:.4g} {unit} for {len(trs)} layers")
    for tr in traces:
        tr.pop("_unit", None)
        tr.pop("_quantity", None)
        cb = tr.get("colorbar")
        if cb and isinstance(cb.get("title"), str):      # vertical titles: side-by-side colour bars overlapped
            cb["title"] = {"text": cb["title"], "side": "right"}


def _last_written_time(sim) -> Optional[float]:
    """Time of the last row of CHID_hrr.csv (written every DT_HRR): where a stopped run really ended. The
    .smv TIME line that sim.times comes from holds T_BEGIN and T_END from the input, reached or not."""
    p = os.path.join(sim.root_path, f"{sim.chid}_hrr.csv")
    try:
        with open(p, "rb") as f:
            f.seek(0, os.SEEK_END)
            f.seek(max(0, f.tell() - 4096))
            rows = [r for r in f.read().decode("ascii", "ignore").splitlines() if r.strip()]
        return float(rows[-1].split(",")[0])
    except (OSError, ValueError, IndexError):
        return None


def _scene_time_range(sim) -> list:
    t = _try(lambda: [float(v) for v in sim.times], [0.0, 0.0]) or [0.0, 0.0]
    last = _last_written_time(sim)
    if last is not None and len(t) >= 2 and t[0] <= last < t[-1]:
        t = [t[0], last]
    return t


def scene_options(sim: fdsreader.Simulation) -> dict:
    """What can be shown in the 3-D scene."""
    def labels(coll, fn):
        return [fn(i, x) for i, x in enumerate(_try(lambda: list(coll), []) or [])]
    return {
        "isosurfaces": labels(_try(lambda: sim.isosurfaces), lambda i, x: {
            "index": i, "label": f"{_qname(x.quantity)} levels {_floats(_try(lambda: x.levels))}",
            "levels": _floats(_try(lambda: x.levels)),
            "t_end": _try(lambda: float(x.times[-1]), 0)}),
        "geom": labels(_try(lambda: sim.geom_data), lambda i, x: {"index": i, "label": _qname(x.quantity)})
                or ([{"index": -1, "label": "GEOM shapes (no boundary output)"}] if ge_files(sim) else []),
        "geomslices": labels(_try(lambda: sim.geomslices), lambda i, x: {"index": i, "label": (
            lambda st: "cut-cell grid" if st == "CUT_CELLS" else f"{_qname(x.quantity)} ({st or 'GEOM'})")(
            _try(lambda: fds_utils.geomslice_parts(sim, i)["type"], ""))}),
        "slices": labels(_try(lambda: sim.slices), lambda i, x: {
            "index": i, "label": f"#{i} {_qname(x.quantity)} {''.join(x.extent_dirs)}"} if len(getattr(x, 'extent_dirs', [])) == 2 else None),
        "particles": labels(_try(lambda: sim.particles), lambda i, x: {"index": i, "label": getattr(x, "class_name", None) or getattr(x, "id", f"class {i}")}),
        "smoke3d": labels(_try(lambda: sim.smoke_3d), lambda i, x: {"index": i, "label": _qname(x.quantity)}),
        "time_range": _scene_time_range(sim),
        "t_end": _try(lambda: float(sim.times[-1]), None),
    }


# ═══════════════════════════════════════════════════════════════════════════
#  PLOT3D / SMOKE3D statistics
# ═══════════════════════════════════════════════════════════════════════════

def volume_statistics(sim: fdsreader.Simulation, kind: str, index: int) -> dict:
    """Domain mean / std / min / max per output time for a Plot3D quantity or a Smoke3D quantity."""
    if kind not in ("plot3d", "smoke3d"):
        raise ValueError(f"kind must be 'plot3d' or 'smoke3d', not {kind!r}")
    coll = sim.data_3d if kind == "plot3d" else sim.smoke_3d
    if not 0 <= int(index) < _len(lambda: coll):
        raise ValueError(f"No {kind} quantity #{index} in this case")
    obj = coll[int(index)]
    t = _try(lambda: (coll if kind == "plot3d" else obj).times)
    times = np.asarray([] if t is None else t, dtype=float).ravel()
    if not times.size:
        raise ValueError("This case has no Plot3D output (no .q files)" if kind == "plot3d" else "This Smoke3D quantity has no frames")
    name = _qname(_try(lambda: obj.quantity, f"{kind} {index}"))
    unit = _qunit(_try(lambda: obj.quantity, None))
    subs = list(getattr(obj, "subsmokes", None) or getattr(obj, "subplots", None) or [])
    if subs and not fds_utils._one_uniform_grid([s.mesh for s in subs], "xyz"):
        # stretched or mixed-resolution meshes: volume-weighted sums per mesh. Merging every frame onto the
        # finest grid first took over 10 minutes on a case with 12.5 mm meshes inside 25 mm ones and held the app.
        rows, solid = _weighted_mesh_rows(subs, obj, times)
        return _volume_stats_plot(rows, times, kind, name, unit, solid)
    solid_seen = [False]
    try:
        vol = fds_utils.LazyVolume(obj)                   # stretched meshes too; Smoke3D already decoded
        blocks = ((t0, b.reshape(len(b), -1)) for t0, b in vol.blocks())   # a few hundred MB of frames at a time
        coords = vol.coords
    except Exception:
        # the statistics need no common grid, so pool the values of every mesh instead
        parts = [s.data for s in (getattr(obj, "subsmokes", None) or getattr(obj, "subplots", None) or [])]
        if not parts:
            raise
        n_t = min(p.shape[0] for p in parts)
        blocks = ((it, np.concatenate([np.asarray(p[it]).reshape(1, -1) for p in parts], axis=1)) for it in range(n_t))
        coords = None

    def block_rows(t0, b):
        out = []
        for r0 in range(0, len(b), max(1, int(3e7 // max(1, b.shape[1])))):
            f = np.asarray(b[r0:r0 + max(1, int(3e7 // max(1, b.shape[1])))], dtype=float)
            _drop_solid(f, obj, coords, times, t0 + r0, solid_seen)
            fin = np.isfinite(f)
            n = fin.sum(1)
            z = np.where(fin, f, 0.0)
            tot_, sq_ = z.sum(1), np.square(z).sum(1)
            with np.errstate(invalid="ignore", divide="ignore"):
                m = tot_ / n
                sd = np.sqrt(np.maximum(sq_ / n - m ** 2, 0.0))
            lo = np.where(fin, f, np.inf).min(1)
            hi = np.where(fin, f, -np.inf).max(1)
            ok = n > 0
            out.append(np.column_stack([np.where(ok, m, np.nan), np.where(ok, sd, np.nan), np.where(ok, lo, np.nan),
                                        np.where(ok, hi, np.nan), n, tot_, sq_]))
        return np.vstack(out)
    rows = np.vstack([block_rows(t0, b) for t0, b in blocks]).reshape(-1, 7)
    return _volume_stats_plot(rows, times, kind, name, unit, solid_seen[0])


def _drop_solid(f, obj, coords, times, t0, seen) -> None:
    """NaN (in place, f is a float copy of frames t0.. flattened) at nodes inside obstructions: FDS writes
    ambient / zero values there, which pulled the domain mean towards ambient and set the minimum."""
    if coords is None:
        return
    for i in range(len(f)):
        if t0 + i >= len(times):
            break
        m = fds_utils._solid_nodes(obj, coords, float(times[t0 + i]))
        if m is not None and m.size == f.shape[1]:
            f[i, m.ravel()] = np.nan
            seen[0] = True


def _node_weights(c) -> np.ndarray:
    """Trapezoid weights of node coordinates: half a spacing at each end, so a node shared by two meshes
    gets its two halves and the sum over all meshes is the domain length."""
    c = np.asarray(c, float)
    if len(c) < 2:
        return np.ones(len(c))
    d = np.diff(c)
    w = np.empty(len(c))
    w[0], w[-1] = d[0] / 2, d[-1] / 2
    w[1:-1] = (d[:-1] + d[1:]) / 2
    return w


def _weighted_mesh_rows(subs, obj=None, times=None) -> tuple:
    """(rows, any solid excluded): per output time [mean, std, min, max, weight, weighted sum, weighted sum of
    squares] over all meshes, each node weighted by its share of the cell volume; nodes inside obstructions
    (obj, times given) left out."""
    datas = [s.data for s in subs]
    n_t = min(int(np.asarray(d).shape[0]) for d in datas)
    tot, sq, wsum = np.zeros(n_t), np.zeros(n_t), np.zeros(n_t)
    lo, hi = np.full(n_t, np.inf), np.full(n_t, -np.inf)
    seen = [False]
    for s, d in zip(subs, datas):
        shape = np.asarray(d).shape[1:]
        ws = [_node_weights(s.mesh.coordinates[a]) for a in "xyz"]
        if tuple(len(w) for w in ws) == tuple(shape):
            w = (ws[0][:, None, None] * ws[1][None, :, None] * ws[2][None, None, :]).ravel()
        else:                                          # data not on the mesh nodes: equal weights
            w = np.ones(int(np.prod(shape)))
        for t0 in range(0, n_t, 32):
            f = np.asarray(d[t0:min(t0 + 32, n_t)], dtype=float).reshape(-1, w.size)
            if obj is not None and times is not None and tuple(len(x) for x in ws) == tuple(shape):
                _drop_solid(f, obj, {a: np.asarray(s.mesh.coordinates[a], float) for a in "xyz"}, times, t0, seen)
            fin = np.isfinite(f)
            z = np.where(fin, f, 0.0)
            ww = fin * w
            tot[t0:t0 + len(f)] += (z * w).sum(1)
            sq[t0:t0 + len(f)] += (np.square(z) * w).sum(1)
            wsum[t0:t0 + len(f)] += ww.sum(1)
            lo[t0:t0 + len(f)] = np.minimum(lo[t0:t0 + len(f)], np.where(fin, f, np.inf).min(1))
            hi[t0:t0 + len(f)] = np.maximum(hi[t0:t0 + len(f)], np.where(fin, f, -np.inf).max(1))
    ok = wsum > 0
    with np.errstate(invalid="ignore", divide="ignore"):
        m = tot / wsum
        sd = np.sqrt(np.maximum(sq / wsum - m ** 2, 0.0))
    return np.column_stack([np.where(ok, m, np.nan), np.where(ok, sd, np.nan), np.where(ok, lo, np.nan),
                            np.where(ok, hi, np.nan), wsum, tot, sq]), seen[0]


def _volume_stats_plot(rows, times, kind, name, unit, solid: bool = False) -> dict:
    mean, std, fmin, fmax, cnt, tot, sq = rows.T
    n_all = cnt.sum()
    m_all = tot.sum() / n_all if n_all else np.nan
    s_all = float(np.sqrt(max(sq.sum() / n_all - m_all ** 2, 0.0))) if n_all else np.nan
    _apply_dark_style()
    fig, ax = plt.subplots(figsize=(12, 5.5))
    ax.fill_between(times[:len(mean)], fmin, fmax, color="#53d8fb", alpha=0.15, label="min–max")
    # clipped to min-max: on skewed fields (a hot plume in ambient air) mean - std fell below the minimum
    ax.fill_between(times[:len(mean)], np.maximum(mean - std, fmin), np.minimum(mean + std, fmax), color="#53d8fb",
                    alpha=0.3, label="± 1 std (within min–max)")
    ax.plot(times[:len(mean)], mean, color="#53d8fb", lw=2, marker="o" if len(mean) < 30 else None, label="domain mean")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel(f"{name} ({unit})" if unit else name)
    ax.grid(True, alpha=0.3)
    ax.legend()
    ax.set_title(f"{kind.upper()} {name}: domain statistics per output time"
                 + (" (nodes inside obstructions excluded)" if solid else ""), color="#e94560")
    return {"image_b64": fig_to_base64(fig), "unit": unit,
            "overall": {"mean": float(m_all), "std": float(s_all),
                        "min": float(np.nanmin(fmin)), "max": float(np.nanmax(fmax))}}


# ═══════════════════════════════════════════════════════════════════════════
#  NAMED CSV OUTPUTS: hrr / mass (MASS_FILE=T) / ctrl (CTRL functions)
# ═══════════════════════════════════════════════════════════════════════════

CSV_SOURCES = {"hrr": "CHID_hrr.csv", "mass": "CHID_mass.csv", "ctrl": "CHID_ctrl.csv"}


def _csv_source(sim, source: str) -> dict:
    data = getattr(sim, source, None) if source in CSV_SOURCES else None
    return data if isinstance(data, dict) and data else {}


def csv_sources(sim: fdsreader.Simulation) -> dict:
    out = {}
    for src in CSV_SOURCES:
        d = _csv_source(sim, src)
        t = np.asarray(d.get("Time", []), dtype=float)
        units = fds_utils.csv_units(sim, src) if d else {}
        out[src] = {"file": CSV_SOURCES[src], "columns": [k for k in d if k != "Time"],
                    "units": {k: units.get(k, "") for k in d if k != "Time"},
                    "t_start": float(t[0]) if len(t) else 0.0, "t_end": float(t[-1]) if len(t) else 0.0,
                    "n_points": int(len(t))}
    return out


def render_csv_source(sim: fdsreader.Simulation, source: str, columns: list[str],
                      time_range: Optional[list[float]] = None, show_grid: bool = True) -> dict:
    d = _csv_source(sim, source)
    if not d:
        raise ValueError(f"{CSV_SOURCES.get(source, source).replace('CHID', sim.chid)} was not written by this run")
    return fds_utils._render_csv_columns(sim, d, source, columns, time_range, show_grid,
                                         CSV_SOURCES[source].replace("CHID", sim.chid))


def csv_source_download(sim: fdsreader.Simulation, source: str) -> tuple[bytes, str]:
    import pandas as pd
    d = _csv_source(sim, source)
    if not d:
        raise ValueError(f"{CSV_SOURCES.get(source, source).replace('CHID', sim.chid)} was not written by this run")
    return (pd.DataFrame({k: np.asarray(v) for k, v in d.items()}).to_csv(index=False, float_format="%.7g").encode(),
            CSV_SOURCES[source].replace("CHID", sim.chid))



# ═══════════════════════════════════════════════════════════════════════════
#  LOAD DIAGNOSTICS (Simulation.load_errors)
# ═══════════════════════════════════════════════════════════════════════════

_MODULE_LABELS = {"bndf": "boundary data (BNDF)", "slcf": "slices", "geom": "GEOM data", "isof": "isosurfaces",
                  "part": "particles", "pl3d": "Plot3D", "smoke3d": "Smoke3D", "devc": "devices", "evac": "evacuation"}


def load_diagnostics(sim: fdsreader.Simulation) -> list[dict]:
    """Loaders fdsreader skipped while parsing the .smv (it only logs a warning).

    A failed loader means part of the output is silently missing, e.g. one mesh's boundary data.
    """
    counts: dict = {}
    empty_csv = None
    for module, err in _try(lambda: list(sim.load_errors), []) or []:
        mod = str(module).rsplit(".", 1)[-1]
        msg = f"{type(err).__name__}: {err}"
        if mod == "csv" and isinstance(err, IndexError):
            # fdsreader's CSV parser fails on a file with headers but no data rows
            if empty_csv is None:
                empty_csv = []
                for suffix in ("hrr", "steps", "cpu", "devc", "mass", "ctrl"):
                    f = os.path.join(sim.root_path, f"{sim.chid}_{suffix}.csv")
                    if os.path.isfile(f):
                        with open(f, errors="replace") as fh:
                            if sum(1 for _ in zip(range(3), fh)) <= 2:
                                empty_csv.append(os.path.basename(f))
            if empty_csv:
                msg = f"{', '.join(empty_csv)} has headers but no data rows (the run stopped before its first output)"
        key = (mod, msg)
        counts[key] = counts.get(key, 0) + 1
    return [{"module": m, "what": _MODULE_LABELS.get(m, m), "error": e, "count": n} for (m, e), n in counts.items()]


def boundary_fix_report(sim: fdsreader.Simulation) -> Optional[dict]:
    """What the app's boundary-loader fix did for this case (see fds_utils): patches kept,
    moved to the obstruction they lie on, or dropped."""
    st = getattr(sim, "_bndf_fix", None)
    return dict(st) if st else None


# ═══════════════════════════════════════════════════════════════════════════
#  DEVICE ACTIVATION (Device.activation_times)
# ═══════════════════════════════════════════════════════════════════════════

def device_activations(sim: fdsreader.Simulation) -> list[dict]:
    """Activation / deactivation events of every device (sprinklers, detectors, SETPOINT devices,
    timers), including control devices that write no column to CHID_devc.csv."""
    rows = []
    for did, d in fds_utils.device_index(sim).items():
        if did == "Time" or "[" in did:
            continue
        events = [(float(t), bool(s)) for t, s in (_try(lambda d=d: d.activation_times, []) or [])]
        changes = [e for i, e in enumerate(events) if i == 0 or e[1] != events[i - 1][1]]
        if changes and changes[0][0] > 0 and not changes[0][1]:
            changes.insert(0, (0.0, True))      # first event is a switch-off: ON from the start (INITIAL_STATE=T)
        switches = any(s for _, s in changes) or len(changes) > 1 or (changes and changes[0][0] > 0)
        if not switches:
            continue
        data = getattr(d, "data", None)
        rows.append({
            "id": did, "quantity": str(getattr(d, "quantity_name", "")),
            "events": [{"time": t, "state": s} for t, s in changes],
            "first_on": next((t for t, s in changes if s), None),
            "first_off": next((t for t, s in changes if not s and t > 0), None),
            "has_data": data is not None and np.size(data) > 0,
        })
    rows.sort(key=lambda r: (r["first_on"] is None, r["first_on"] or r["first_off"] or 0))
    return rows


def _last_output_time(sim: fdsreader.Simulation) -> float:
    """Last time the run actually wrote (devc/hrr rows), not T_END: a stopped run ends early."""
    ends = []
    for get in (lambda: fds_utils.device_index(sim)["Time"].data, lambda: sim.hrr["Time"]):
        t = _try(lambda: np.asarray(get(), dtype=float))
        if t is not None and t.size:
            ends.append(float(t[-1]))
    return max(ends) if ends else float(_try(lambda: sim.times[-1], 0) or 0)


def render_activation_timeline(sim: fdsreader.Simulation) -> dict:
    """Gantt chart: when each device is ON."""
    rows = device_activations(sim)
    if not rows:
        raise ValueError("No device changes state in this case (no sprinkler, detector, SETPOINT or timer events)")
    _apply_dark_style()
    t_end = max(_last_output_time(sim), max(e["time"] for r in rows for e in r["events"])) or 1.0
    fig, ax = plt.subplots(figsize=(12, 1.2 + 0.45 * len(rows)))
    for k, r in enumerate(rows):
        ev = r["events"]
        for i, e in enumerate(ev):
            t1 = ev[i + 1]["time"] if i + 1 < len(ev) else t_end
            if e["state"]:
                ax.barh(k, t1 - e["time"], left=e["time"], color=COLORS[k % len(COLORS)], height=0.6)
            ax.plot([e["time"]], [k], "|", color="#d0d0e0", ms=14)
        label = (f"on {r['first_on']:.2f} s" if r["first_on"] is not None else "") + \
                (f"  off {r['first_off']:.2f} s" if r["first_off"] is not None else "")
        ax.text(t_end * 1.01, k, label, va="center", fontsize=9, color="#d0d0e0")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([f"{r['id']} ({r['quantity']})" for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, t_end * 1.22)
    ax.set_xlabel("Time (s)")
    ax.grid(True, axis="x", alpha=0.3)
    ax.set_title("Device activation (Device.activation_times), bars = ON", fontsize=13, color="#e94560")
    return {"image_b64": fig_to_base64(fig), "rows": rows}


# ═══════════════════════════════════════════════════════════════════════════
#  WALL PROFILES (&PROF → Simulation.profiles)
# ═══════════════════════════════════════════════════════════════════════════

def profile_list(sim: fdsreader.Simulation) -> list[dict]:
    out = []
    for pid, p in (_try(lambda: sim.profiles, {}) or {}).items():
        times = _floats(p.times)
        depths = [_floats(d) for d in p.depths]
        out.append({"id": pid, "n_times": len(times), "t_start": times[0] if times else None,
                    "t_end": times[-1] if times else None,
                    "max_depth": max((d[-1] for d in depths if d), default=None),
                    "n_points": int(max(_floats(p.npoints) or [0]))})
    return out


def _prof_quantity(sim, profile_id: str) -> str:
    """'QUANTITY (unit)' of a &PROF from the case's .fds input: CHID_prof_n.csv does not name it."""
    import glob
    import os
    import re
    folder = getattr(sim, "root_path", "") or ""
    for f in glob.glob(os.path.join(folder, "*.fds")):
        try:
            txt = open(f, errors="replace").read()
        except OSError:
            continue
        for rec in re.findall(r"&PROF\b(.*?)/", txt, re.S | re.I):
            mid = re.search(r"\bID\s*=\s*['\"]([^'\"]+)['\"]", rec, re.I)
            mq = re.search(r"\bQUANTITY\s*=\s*['\"]([^'\"]+)['\"]", rec, re.I)
            if mid and mq and mid.group(1).strip() == profile_id:
                q = mq.group(1).strip().upper()
                unit = {"TEMPERATURE": "C", "DENSITY": "kg/m3"}.get(q, "")    # FDS units, as the other plots
                return f"{q} ({unit})" if unit else q
    return "Value (PROF quantity not found in the .fds)"


def _profile(sim, profile_id):
    profs = _try(lambda: sim.profiles, {}) or {}
    if profile_id not in profs:
        raise ValueError(f'Profile "{profile_id}" not found (needs &PROF output, CHID_prof_n.csv)')
    return profs[profile_id]


def render_profile(sim: fdsreader.Simulation, profile_id: str, mode: str = "depth",
                   times: Optional[list[float]] = None, n_curves: int = 6,
                   depths: Optional[list[float]] = None) -> dict:
    """mode="depth": value vs depth into the solid at several times.
    mode="time": value vs time at given depths (default: exposed face, mid-depth, back face)."""
    p = _profile(sim, profile_id)
    ptimes = np.asarray(p.times, dtype=float)
    if not len(ptimes):
        raise ValueError(f'Profile "{profile_id}" has no rows')
    _apply_dark_style()
    fig, ax = plt.subplots(figsize=(11, 6.5))
    if mode == "time":
        dmax = float(np.asarray(p.depths[-1], dtype=float)[-1])
        depths = depths or [0.0, dmax / 2, dmax]
        nodes = np.asarray(p.depths[-1], dtype=float)
        for k, dz in enumerate(depths):
            series = [float(np.interp(dz, np.asarray(d, float), np.asarray(v, float)))
                      for d, v in zip(p.depths, p.values)]
            # between the solid's nodes the value is interpolated linearly (no node at mid-depth on a 4-node wall)
            interp = "" if np.isclose(nodes, dz, atol=1e-9).any() else " (interpolated)"
            ax.plot(ptimes, series, color=COLORS[k % len(COLORS)], lw=1.8, label=f"depth {dz * 1000:.2f} mm{interp}")
        ax.set_xlabel("Time (s)")
        title = f"{profile_id}: history inside the solid"
    else:
        if times:
            idx = sorted({int(np.abs(ptimes - t).argmin()) for t in times})
        else:
            idx = sorted(set(np.linspace(0, len(ptimes) - 1, min(n_curves, len(ptimes))).round().astype(int).tolist()))
        cmap = plt.get_cmap("plasma")
        for j, i in enumerate(idx):
            d = np.asarray(p.depths[i], float) * 1000
            ax.plot(d, np.asarray(p.values[i], float), "o-", ms=3, lw=1.6,
                    color=cmap(j / max(1, len(idx) - 1)), label=f"t = {ptimes[i]:.1f} s")
        ax.set_xlabel("Depth from exposed surface (mm)")
        title = f"{profile_id}: profile through the solid"
    ax.set_ylabel(_prof_quantity(sim, profile_id))
    ax.legend(framealpha=0.7, fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_title(title + "  (&PROF)", fontsize=13, color="#e94560")
    return {"image_b64": fig_to_base64(fig)}


def profile_csv(sim: fdsreader.Simulation, profile_id: str) -> tuple[bytes, str]:
    """Long-format CSV: time, depth, value."""
    p = _profile(sim, profile_id)
    lines = ["time_s,depth_m,value"]
    for t, d, v in zip(p.times, p.depths, p.values):
        lines += [f"{float(t):g},{float(dz):g},{float(vz):g}" for dz, vz in zip(d, v)]
    return ("\n".join(lines) + "\n").encode(), f"{sim.chid}_{profile_id}_profile.csv"


# ═══════════════════════════════════════════════════════════════════════════
#  BOUNDARY VALUE AT A POINT (nearest patch, as Obstruction.get_nearest_patch)
# ═══════════════════════════════════════════════════════════════════════════

def boundary_point(sim: fdsreader.Simulation, obst_id, quantity: str, x: float, y: float, z: float) -> dict:
    """Time history of a boundary quantity at the surface cell nearest to (x, y, z).

    Obstruction.get_nearest_patch only searches the first quantity's patches, so the same
    nearest-patch search runs over the patches of the requested quantity (SubObstruction.get_data).
    """
    obst = _resolve_obst(sim, obst_id)
    q = next((qq for qq in obst.quantities if quantity in (_qname(qq), getattr(qq, "short_name", None))), None)
    if q is None:
        raise ValueError(f'Obstruction "{obst.id}" has no boundary quantity "{quantity}"')
    best = None
    for sub in obst._all_subobstructions:
        b = _try(lambda sub=sub: sub.get_data(q))
        if b is None:
            continue
        times = np.asarray(b.times, dtype=float)
        for patch in b._patches:
            e = patch.extent
            d = np.sqrt(max(e.x_start - x, 0, x - e.x_end) ** 2 + max(e.y_start - y, 0, y - e.y_end) ** 2 +
                        max(e.z_start - z, 0, z - e.z_end) ** 2)
            if best is None or d < best[0] - 1e-12:
                best = (d, patch, times)
    if best is None:
        raise ValueError("No boundary patches found")
    dist, patch, times = best
    coords = patch.get_coordinates()
    axes = [a for a in "xyz" if len(coords[a]) > 1]
    want = {"x": x, "y": y, "z": z}
    idx = tuple(int(np.abs(np.asarray(coords[a], float) - want[a]).argmin()) for a in axes)
    series = fds_utils.undetermined_to_nan(q, np.asarray(patch.data, dtype=float)[(slice(None),) + idx])
    at = {a: float(np.asarray(coords[a], float)[i]) for a, i in zip(axes, idx)}
    at.update({a: float(np.asarray(coords[a], float)[0]) for a in "xyz" if a not in axes})
    times = times[: len(series)]

    _apply_dark_style()
    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.plot(times, series, color="#e94560", lw=1.8)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel(f"{_qname(q)} ({_qunit(q)})")
    ax.grid(True, alpha=0.3)
    face = {-1: "-x", 1: "+x", -2: "-y", 2: "+y", -3: "-z", 3: "+z"}.get(int(patch.orientation), str(patch.orientation))
    ax.set_title(f'{obst.id}: {_qname(q)} at ({at["x"]:.3f}, {at["y"]:.3f}, {at["z"]:.3f}) m, face {face}',
                 fontsize=12, color="#e94560")
    has = np.isfinite(series)
    if not has.any():        # e.g. FIRE ARRIVAL TIME at a cell the fire never reached
        ax.text(0.5, 0.5, "no value at this cell during the run", transform=ax.transAxes, ha="center", va="center",
                color="#aaaaaa", fontsize=12)
    return {"image_b64": fig_to_base64(fig), "cell": at, "face": face, "mesh": patch.mesh.id,
            "distance": float(dist), "max": float(np.nanmax(series)) if has.any() else None,
            "t_max": float(times[int(np.nanargmax(series))]) if has.any() else None,
            "final": float(series[-1]) if np.isfinite(series[-1]) else None}


# ═══════════════════════════════════════════════════════════════════════════
#  POINT LOCATOR (Mesh.coordinate_to_index / get_nearest_coordinate / get_obstruction_mask)
# ═══════════════════════════════════════════════════════════════════════════

def locate_point(sim: fdsreader.Simulation, x: float, y: float, z: float, time: float = 0.0) -> dict:
    """Which mesh and cell contain (x, y, z), its size, whether it is solid at `time`,
    and the nearest devices: a check for DEVC / PROF / probe placement."""
    p = (float(x), float(y), float(z))
    hits = []
    for m in _try(lambda: list(sim.meshes), []):
        e = m.extent
        if e.x_start <= p[0] <= e.x_end and e.y_start <= p[1] <= e.y_end and e.z_start <= p[2] <= e.z_end:
            cell = tuple(int(v) for v in m.coordinate_to_index(p, cell_centered=True))
            node = [float(v) for v in m.get_nearest_coordinate(p)]
            centre = [float(v) for v in m.get_nearest_coordinate(p, cell_centered=True)]
            size = []
            for a, i in zip("xyz", cell):
                c = np.asarray(m.coordinates[a], float)
                i = min(i, len(c) - 2)
                size.append(float(c[i + 1] - c[i]))
            # Mesh.get_obstruction_mask ignores obstructions removed/created during the run (it relies on
            # get_visible_times' exact time match), so solid/gas comes from the bounding boxes of the
            # obstructions visible at `time`. The fdsreader mask (True = gas) is kept for t = 0 only.
            in_obst = [o.id for o in _try(lambda: list(sim.obstructions), [])
                       if (bb := _ext6(_try(lambda o=o: o.bounding_box))) and
                       bb[0] <= centre[0] <= bb[1] and bb[2] <= centre[1] <= bb[3] and bb[4] <= centre[2] <= bb[5]
                       and obstruction_visible(o, [time])[0]]
            mask0 = _try(lambda m=m: m.get_obstruction_mask([0.0], cell_centered=True))
            hits.append({"mesh": m.id, "cell_index": list(cell), "cell_centre": centre,
                         "nearest_node": node, "cell_size": size, "solid": bool(in_obst), "obstructions": in_obst,
                         "solid_at_t0_fdsreader": None if mask0 is None else bool(not mask0[0][cell])})
    devices = []
    for did, d in fds_utils.device_index(sim).items():
        pos = getattr(d, "position", None)
        if did == "Time" or pos is None:
            continue
        devices.append({"id": did, "quantity": str(getattr(d, "quantity_name", "")),
                        "distance": float(np.linalg.norm(np.asarray(pos, float) - p)), "position": _floats(pos)})
    devices.sort(key=lambda r: r["distance"])
    return {"point": list(p), "time": time, "meshes": hits,
            "note": None if hits else "The point is outside every mesh", "nearest_devices": devices[:5]}


# ═══════════════════════════════════════════════════════════════════════════
#  TRIANGLE-MESH EXPORT (isosurfaces, GEOM, geometry slices) → OBJ / STL / PLY
# ═══════════════════════════════════════════════════════════════════════════

def _triangle_sets(sim, kind: str, index: int, time: float):
    """[(name, vertices (n,3), triangles (m,3), per-face values or None)] and the time used."""
    if kind == "isosurface":
        iso = sim.isosurfaces[int(index)]
        n = fds_utils.iso_frame_count(iso)
        itimes = np.asarray(iso.times, dtype=float)[:n]
        it = int(np.abs(itimes - time).argmin())
        verts, tris, _ = iso.to_global(it)
        levels = _floats(_try(lambda: iso.levels))
        V = np.asarray(verts, float)
        sets = [(f"{_qname(iso.quantity)}_{levels[i] if i < len(levels) else i:g}".replace(" ", "_"),
                 V, np.asarray(t, int), None) for i, t in enumerate(tris) if len(t)]
        return sets, float(itimes[it])
    if kind == "geom":
        gb = geom_source(sim, index)
        F = np.asarray(gb.faces, int)
        vals, t_used = None, None
        times = _try(lambda: np.asarray(gb.times, dtype=float))
        if times is not None and len(times):
            it = int(np.abs(times - time).argmin())
            v = np.asarray(fds_utils.undetermined_to_nan(gb.quantity, gb.frame(it)), dtype=float)
            vals, t_used = (v if len(v) == len(F) else None), float(times[it])
        return [(f"GEOM_{_qname(gb.quantity)}".replace(" ", "_"), np.asarray(gb.vertices, float), F, vals)], t_used
    if kind == "geomslice":
        G = fds_utils.geomslice_parts(sim, int(index))
        F = np.asarray(G["F"], int)
        v, t_g = fds_utils.geomslice_frame(G, time)
        v = np.asarray(v, float)
        if G["per"] == "vertex":         # PLY carries one value per face
            v = v[F].mean(axis=1)
        return [(f"geomslice_{_qname(G['quantity'])}".replace(" ", "_"), np.asarray(G["V"], float), F,
                 None if G["type"] == "CUT_CELLS" else v)], t_g
    raise ValueError(f"Unknown mesh kind: {kind}")


def export_triangles(sim: fdsreader.Simulation, kind: str, index: int, time: float = 0.0,
                     fmt: str = "obj") -> tuple[bytes, str]:
    """Triangle surfaces for ParaView / Blender / MeshLab without pyvista or meshio
    (fdsreader's Isosurface.export needs both). PLY carries the per-face value."""
    sets, t_used = _triangle_sets(sim, kind, index, time)
    sets = [s for s in sets if len(s[2])]
    if not sets:
        when = f" at t = {t_used:g} s" if t_used is not None else ""
        raise ValueError(f"The surface is empty{when} (e.g. the isosurface level is not reached yet): choose a later time")
    fmt = fmt.lower()
    tag = f"{sim.chid}_{kind}{index if index >= 0 else '_shapes'}" + (f"_t{t_used:.1f}s" if t_used is not None else "")
    out = io.StringIO()
    if fmt == "obj":
        out.write(f"# {tag}, exported by FDSReader Webapp (fdsreader {fdsreader.__version__})\n")
        base = 0
        for name, V, T, _ in sets:
            out.write(f"o {name}\n")
            # np.savetxt formats the rows in C, not one Python f-string per triangle (2.27 M faces on a WUI terrain)
            np.savetxt(out, V, fmt="v %.6g %.6g %.6g")
            np.savetxt(out, T + 1 + base, fmt="f %d %d %d")
            base += len(V)
    elif fmt == "stl":
        for name, V, T, _ in sets:
            out.write(f"solid {name}\n")
            P = V[T]                                       # (m, 3 corners, 3)
            n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
            ln = np.linalg.norm(n, axis=1, keepdims=True)
            n = np.divide(n, ln, out=np.zeros_like(n), where=ln > 0)
            np.savetxt(out, np.hstack([n, P.reshape(-1, 9)]),
                       fmt=" facet normal %.6g %.6g %.6g\n  outer loop\n   vertex %.6g %.6g %.6g\n"
                           "   vertex %.6g %.6g %.6g\n   vertex %.6g %.6g %.6g\n  endloop\n endfacet")
            out.write(f"endsolid {name}\n")
    elif fmt == "ply":
        V = np.vstack([s[1] for s in sets])
        offs = np.cumsum([0] + [len(s[1]) for s in sets[:-1]])
        T = np.vstack([s[2] + o for s, o in zip(sets, offs)])
        has_val = all(s[3] is not None for s in sets)
        vals = np.concatenate([s[3] for s in sets]) if has_val else None
        out.write("ply\nformat ascii 1.0\n")
        out.write(f"comment {tag}\n")
        out.write(f"element vertex {len(V)}\nproperty float x\nproperty float y\nproperty float z\n")
        out.write(f"element face {len(T)}\nproperty list uchar int vertex_indices\n")
        if has_val:
            out.write("property float value\n")
        out.write("end_header\n")
        np.savetxt(out, V, fmt="%.6g %.6g %.6g")
        if has_val:
            np.savetxt(out, np.column_stack([T, vals]), fmt="3 %d %d %d %.6g")
        else:
            np.savetxt(out, T, fmt="3 %d %d %d")
    else:
        raise ValueError("Format must be obj, stl or ply")
    return out.getvalue().encode(), f"{tag}.{fmt}"


def geom_surface_colours(sim: fdsreader.Simulation, gb) -> Optional[dict]:
    """Per-face colour from GeomBoundary.surf_ind → Surface.rgb (FDS 6.10+ .gcf output)."""
    surf_ind = _try(lambda: np.asarray(gb.surf_ind, int))
    if surf_ind is None or not len(surf_ind):
        return None
    surfaces = _try(lambda: list(sim.surfaces), [])
    cache = {}
    colours, names = [], set()
    for si in surf_ind:
        if si not in cache:
            s = surfaces[si] if 0 <= si < len(surfaces) else None
            rgb = _floats(getattr(s, "rgb", None)) if s is not None else []
            if rgb and max(rgb) > 1:
                rgb = [c / 255 for c in rgb]
            rgb = (rgb or [0.7, 0.7, 0.75])[:3]
            cache[si] = ("rgb({:.0f},{:.0f},{:.0f})".format(*[c * 255 for c in rgb]),
                         getattr(s, "name", "?") if s is not None else "?")
        colours.append(cache[si][0])
        names.add(cache[si][1])
    return {"facecolor": colours, "surfaces": sorted(names)}
