"""
FDSReader — Flask Web Application
====================================
Multi-page Bootstrap 5 interface for fdsreader.
Routes are kept thin; all rendering lives in fds_utils.py.
"""

from __future__ import annotations

import math
import re
import os
import io
import threading
import traceback
import zipfile

from flask import (Flask, render_template, request, jsonify,
                   session, send_file, g)

import fdsreader.settings as _fds_settings

import fds_utils
import fds_extra
import smokeview

# fdsreader's default ENABLE_CACHING writes CHID.pickle into every case folder it opens.
# The viewer is read-only by default; turn caching on in Overview or with FDSVIEWER_CACHE=1.
_fds_settings.ENABLE_CACHING = os.environ.get("FDSVIEWER_CACHE", "0") == "1"

app = Flask(__name__)
app.secret_key = os.urandom(24)
app.config["MAX_CONTENT_LENGTH"] = 500 * 1024 * 1024

# matplotlib's pyplot state and rcParams (dark / print style) are process-global, and the
# HD exports temporarily redirect fig_to_base64; fdsreader's lazy loaders are not thread-safe
# either. API requests therefore run one at a time; page loads and static files stay parallel.
_api_lock = threading.RLock()


@app.before_request
def _serialise_api():
    if request.path.startswith("/api/"):
        _api_lock.acquire()
        g.api_locked = True


@app.teardown_request
def _release_api(exc=None):
    if g.pop("api_locked", False):
        _api_lock.release()


def _clamp_dpi(v) -> int:
    """Export resolution limited to 50-1200 DPI: 5000 DPI took 90 s and holds the app (one render at a time)."""
    try:
        v = int(float(v))
    except (TypeError, ValueError):
        v = 300
    return max(50, min(v, 1200))


def _safe_len(fn):
    """Return len of fn() or 0 on any error."""
    try:
        return len(fn())
    except Exception:
        return 0


#  ERRORS: the front end expects JSON from /api/*, never Flask's HTML error pages

def _body() -> dict:
    """The JSON request body as a dict; a missing, malformed or non-object body counts as {}."""
    d = request.get_json(silent=True)
    return d if isinstance(d, dict) else {}


# Python-internal messages (from int(None), "abc"[...], tuple[10**6], ...) that mean a request
# value was missing or of the wrong type; reported as such instead of verbatim.
_PY_INTERNAL = re.compile(
    r"index out of range|indices must be|NoneType|has no attribute|invalid literal|could not convert|"
    r"argument must be|not iterable|not subscriptable|not supported between|unsupported operand|"
    r"positional argument|cannot be interpreted|out of bounds|has no len|unhashable type|"
    r"iterable argument is empty|division or modulo by zero")


def _err(e: Exception):
    """JSON error response for an exception raised while handling an API request."""
    msg = str(e)
    if isinstance(e, fds_utils.SimulationPathError):
        return jsonify({"error": msg, "candidates": e.candidates}), 400
    if isinstance(e, KeyError):
        return jsonify({"error": f"Missing or unknown request value {msg}"}), 400
    if isinstance(e, (TypeError, ValueError, AttributeError, IndexError)) and _PY_INTERNAL.search(msg):
        return jsonify({"error": f"Invalid or out-of-range request value ({type(e).__name__}: {msg})"}), 400
    if isinstance(e, ValueError) and msg:
        # the app's own checks ("Slice 9 not found", "Select at least one output time", …): a request
        # the case cannot answer, not a server fault
        return jsonify({"error": msg}), 400
    traceback.print_exc()
    return jsonify({"error": msg or type(e).__name__}), 500


@app.errorhandler(404)
def _not_found(e):
    if request.path.startswith("/api/"):
        return jsonify({"error": f"Unknown API route {request.path}"}), 404
    return e


@app.errorhandler(413)
def _too_large(e):
    return jsonify({"error": "Request too large"}), 413


@app.errorhandler(Exception)
def _unhandled(e):
    from werkzeug.exceptions import HTTPException
    if isinstance(e, HTTPException):
        if request.path.startswith("/api/"):
            return jsonify({"error": f"{e.code} {e.name}: {e.description}"}), e.code
        return e
    if request.path.startswith("/api/"):
        r, code = _err(e)
        if code == 500:
            return jsonify({"error": f"Unexpected server error ({type(e).__name__}: {e}). "
                                     f"Details are in the terminal running app.py."}), 500
        return r, code
    traceback.print_exc()
    raise e


#  PAGE ROUTES

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/slices")
def slice_viewer():
    return render_template("slice_viewer.html")


@app.route("/boundaries")
def boundary_viewer():
    return render_template("boundary_viewer.html")


@app.route("/devices")
def device_viewer():
    return render_template("device_viewer.html")


@app.route("/hrr")
def hrr_viewer():
    return render_template("hrr_viewer.html")


@app.route("/plot3d")
def plot3d_viewer():
    return render_template("plot3d_viewer.html")


@app.route("/smoke3d")
def smoke3d_viewer():
    return render_template("smoke3d_viewer.html")


@app.route("/particles")
def particle_viewer():
    return render_template("particle_viewer.html")


@app.route("/isosurfaces")
def isosurface_viewer():
    return render_template("isosurface_viewer.html")


@app.route("/performance")
def performance_viewer():
    return render_template("performance_viewer.html")


@app.route("/overview")
def overview_page():
    return render_template("overview.html")


@app.route("/scene")
def scene_page():
    return render_template("scene.html")


@app.route("/smokeview")
def smokeview_page():
    return render_template("smokeview.html")


#  HELP PAGE

@app.route("/guide")
def guide():
    api = sorted(
        (r.rule, ", ".join(sorted(r.methods - {"HEAD", "OPTIONS"})))
        for r in app.url_map.iter_rules() if r.rule.startswith("/api/")
    )
    return render_template("guide.html", api_routes=api)


#  DIRECTORY BROWSER

@app.route("/api/browse", methods=["GET"])
def api_browse():
    path = request.args.get("path", "")
    try:
        return jsonify(fds_utils.list_directory(path))
    except Exception as e:
        return jsonify({"error": str(e)}), 400


#  LOAD SIMULATION

@app.route("/api/load", methods=["POST"])
def api_load():
    d = _body()
    path = (d.get("path") or "").strip()
    try:
        sim = fds_utils.load_simulation(path)
        session["sim_path"] = path
        # Gather HRR column count
        hrr = getattr(sim, "hrr", None)
        n_hrr = 0
        if hrr is not None:
            try:
                n_hrr = len([k for k in hrr.keys() if k != "Time"])
            except Exception:
                pass

        return jsonify({
            "success": True,
            # The resolved CHID.smv: the browser sends it back on every request, so a parent
            # folder is searched once here, not on each render
            "path": fds_utils.resolve_case_path(path),
            "info": {
                "chid": getattr(sim, "chid", "N/A"),
                "meshes": len(getattr(sim, "meshes", [])),
                "n_slices": len(getattr(sim, "slices", [])),
                "n_obstructions": len([o for o in (sim.obstructions or [])
                                       if getattr(o, "has_boundary_data", False)]),
                "n_devices": len([k for k in fds_utils.device_index(sim) if k != "Time"]),
                "n_profiles": _safe_len(lambda: sim.profiles),
                "load_errors": fds_extra.load_diagnostics(sim),
                "bndf_fix": fds_extra.boundary_fix_report(sim),
                "n_hrr_columns": n_hrr,
                "n_plot3d": _safe_len(lambda: sim.data_3d.times),
                "n_smoke3d": len(getattr(sim, "smoke_3d", []) or []),
                "n_particles": len(getattr(sim, "particles", []) or []),
                "n_isosurfaces": len(getattr(sim, "isosurfaces", []) or []),
                "has_cpu": bool(getattr(sim, "cpu", None)),
                "has_steps": bool(getattr(sim, "steps", None)),
            }
        })
    except fds_utils.SimulationPathError as e:
        return jsonify({"error": str(e), "candidates": e.candidates}), 400
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": f"fdsreader could not open this case: {e}"}), 400


# SLICE API

@app.route("/api/slices", methods=["GET"])
def api_slices():
    path = request.args.get("path") or session.get("sim_path")
    if not path:
        return jsonify({"error": "No simulation loaded"}), 400
    try:
        sim = fds_utils.load_simulation(path)
        return jsonify(fds_utils.get_slice_metadata(sim))
    except Exception as e:
        return _err(e)


@app.route("/api/slice/render", methods=["POST"])
def api_slice_render():
    d = _body()
    path = d.get("path") or session.get("sim_path")
    if not path:
        return jsonify({"error": "No simulation loaded"}), 400
    try:
        sim = fds_utils.load_simulation(path)
        result = fds_utils.render_slice(
            sim,
            slice_id=d.get("slice_id", 0),
            timestep_s=d.get("timestep", 0),
            vmin=d.get("vmin"),
            vmax=d.get("vmax"),
            cmap=d.get("cmap", "jet"),
            show_colorbar=d.get("show_colorbar", True),
            show_labels=d.get("show_labels", True),
            use_global=d.get("use_global", True),
            mesh_index=d.get("mesh_index"),
        )
        return jsonify(result)
    except Exception as e:
        return _err(e)


@app.route("/api/slice/render_multi", methods=["POST"])
def api_slice_render_multi():
    d = _body()
    path = d.get("path") or session.get("sim_path")
    if not path:
        return jsonify({"error": "No simulation loaded"}), 400
    try:
        sim = fds_utils.load_simulation(path)
        result = fds_utils.render_slice_multi(
            sim,
            slice_id=d.get("slice_id", 0),
            timesteps_s=d.get("timesteps", []),
            vmin=d.get("vmin"),
            vmax=d.get("vmax"),
            cmap=d.get("cmap", "jet"),
            use_global=d.get("use_global", True),
            mesh_index=d.get("mesh_index"),
        )
        return jsonify(result)
    except Exception as e:
        return _err(e)


@app.route("/api/download/slice/multi_pngs", methods=["POST"])
def download_slice_multi_pngs():
    """Download separate PNGs for each selected timestep with shared color scale."""
    d = _body()
    path = d.get("path") or session.get("sim_path")
    if not path:
        return jsonify({"error": "No simulation loaded"}), 400
    try:
        sim = fds_utils.load_simulation(path)
        zip_buf, fname = fds_utils.export_slice_multi_separate(
            sim,
            slice_id=d.get("slice_id", 0),
            timesteps_s=d.get("timesteps", []),
            vmin=d.get("vmin"),
            vmax=d.get("vmax"),
            cmap=d.get("cmap", "jet"),
            use_global=d.get("use_global", True),
            mesh_index=d.get("mesh_index"),
            dpi=_clamp_dpi(d.get("dpi", 300)),
            figsize=tuple(d.get("figsize", [12, 8])),
            theme=d.get("theme", "dark"),
        )
        return send_file(zip_buf, mimetype="application/zip",
                         as_attachment=True, download_name=fname)
    except Exception as e:
        return _err(e)


@app.route("/api/slice/animation_frames", methods=["POST"])
def api_slice_animation_frames():
    d = _body()
    path = d.get("path") or session.get("sim_path")
    if not path:
        return jsonify({"error": "No simulation loaded"}), 400
    try:
        sim = fds_utils.load_simulation(path)
        frames = fds_utils.render_slice_animation_frames(
            sim,
            slice_id=d.get("slice_id", 0),
            t_start=d.get("t_start", 0),
            t_end=d.get("t_end"),
            n_frames=d.get("n_frames", 20),
            vmin=d.get("vmin"),
            vmax=d.get("vmax"),
            cmap=d.get("cmap", "jet"),
            use_global=d.get("use_global", True),
            mesh_index=d.get("mesh_index"),
        )
        return jsonify({"frames": frames})
    except Exception as e:
        return _err(e)


@app.route("/api/slice/profile", methods=["POST"])
def api_slice_profile():
    d = _body()
    path = d.get("path") or session.get("sim_path")
    if not path:
        return jsonify({"error": "No simulation loaded"}), 400
    try:
        sim = fds_utils.load_simulation(path)
        result = fds_utils.render_slice_profile(
            sim,
            slice_id=d.get("slice_id", 0),
            direction=d.get("direction", "x"),
            position=d.get("position", 0),
            time_s=d.get("time", 100),
            use_global=d.get("use_global", True),
            mesh_index=d.get("mesh_index"),
        )
        return jsonify(result)
    except Exception as e:
        return _err(e)


@app.route("/api/slice/timeseries", methods=["POST"])
def api_slice_timeseries():
    d = _body()
    path = d.get("path") or session.get("sim_path")
    if not path:
        return jsonify({"error": "No simulation loaded"}), 400
    try:
        sim = fds_utils.load_simulation(path)
        result = fds_utils.render_slice_timeseries(
            sim,
            slice_id=d.get("slice_id", 0),
            point=d.get("point", {}),
            use_global=d.get("use_global", True),
            mesh_index=d.get("mesh_index"),
        )
        return jsonify(result)
    except Exception as e:
        return _err(e)


# BOUNDARY API

@app.route("/api/obstructions", methods=["GET"])
def api_obstructions():
    path = request.args.get("path") or session.get("sim_path")
    if not path:
        return jsonify({"error": "No simulation loaded"}), 400
    try:
        sim = fds_utils.load_simulation(path)
        return jsonify(fds_utils.get_obstruction_metadata(sim))
    except Exception as e:
        return _err(e)


@app.route("/api/boundary/render", methods=["POST"])
def api_boundary_render():
    d = _body()
    path = d.get("path") or session.get("sim_path")
    if not path:
        return jsonify({"error": "No simulation loaded"}), 400
    try:
        sim = fds_utils.load_simulation(path)
        result = fds_utils.render_boundary(
            sim,
            obst_id=d.get("obst_id", 0),
            quantity=d.get("quantity", ""),
            orientation=d.get("orientation", 3),
            timestep_s=d.get("timestep", 0),
            vmin=d.get("vmin"),
            vmax=d.get("vmax"),
            cmap=d.get("cmap", "hot"),
            show_colorbar=d.get("show_colorbar", True),
        )
        return jsonify(result)
    except Exception as e:
        return _err(e)


@app.route("/api/boundary/render_multi", methods=["POST"])
def api_boundary_render_multi():
    d = _body()
    path = d.get("path") or session.get("sim_path")
    if not path:
        return jsonify({"error": "No simulation loaded"}), 400
    try:
        sim = fds_utils.load_simulation(path)
        result = fds_utils.render_boundary_multi(
            sim,
            obst_id=d.get("obst_id", 0),
            quantity=d.get("quantity", ""),
            orientation=d.get("orientation", 3),
            timesteps_s=d.get("timesteps", []),
            vmin=d.get("vmin"),
            vmax=d.get("vmax"),
            cmap=d.get("cmap", "hot"),
        )
        return jsonify(result)
    except Exception as e:
        return _err(e)


@app.route("/api/download/boundary/multi_pngs", methods=["POST"])
def download_boundary_multi_pngs():
    """Download separate PNGs for each selected timestep with shared color scale."""
    d = _body()
    path = d.get("path") or session.get("sim_path")
    if not path:
        return jsonify({"error": "No simulation loaded"}), 400
    try:
        sim = fds_utils.load_simulation(path)
        zip_buf, fname = fds_utils.export_boundary_multi_separate(
            sim,
            obst_id=d.get("obst_id", 0),
            quantity=d.get("quantity", ""),
            orientation=d.get("orientation", 3),
            timesteps_s=d.get("timesteps", []),
            vmin=d.get("vmin"),
            vmax=d.get("vmax"),
            cmap=d.get("cmap", "hot"),
            dpi=_clamp_dpi(d.get("dpi", 300)),
            figsize=tuple(d.get("figsize", [12, 8])),
            theme=d.get("theme", "dark"),
        )
        return send_file(zip_buf, mimetype="application/zip",
                         as_attachment=True, download_name=fname)
    except Exception as e:
        return _err(e)


@app.route("/api/boundary/animation_frames", methods=["POST"])
def api_boundary_animation_frames():
    d = _body()
    path = d.get("path") or session.get("sim_path")
    if not path:
        return jsonify({"error": "No simulation loaded"}), 400
    try:
        sim = fds_utils.load_simulation(path)
        frames = fds_utils.render_boundary_animation_frames(
            sim,
            obst_id=d.get("obst_id", 0),
            quantity=d.get("quantity", ""),
            orientation=d.get("orientation", 3),
            t_start=d.get("t_start", 0),
            t_end=d.get("t_end"),
            n_frames=d.get("n_frames", 20),
            vmin=d.get("vmin"),
            vmax=d.get("vmax"),
            cmap=d.get("cmap", "hot"),
        )
        return jsonify({"frames": frames})
    except Exception as e:
        return _err(e)


@app.route("/api/boundary/timeseries", methods=["POST"])
def api_boundary_timeseries():
    d = _body()
    path = d.get("path") or session.get("sim_path")
    if not path:
        return jsonify({"error": "No simulation loaded"}), 400
    try:
        sim = fds_utils.load_simulation(path)
        result = fds_utils.render_boundary_timeseries(
            sim,
            obst_id=d.get("obst_id", 0),
            quantity=d.get("quantity", ""),
            orientation=d.get("orientation", 3),
        )
        return jsonify(result)
    except Exception as e:
        return _err(e)


# DEVICE API

@app.route("/api/devices", methods=["GET"])
def api_devices():
    path = request.args.get("path") or session.get("sim_path")
    if not path:
        return jsonify({"error": "No simulation loaded"}), 400
    try:
        sim = fds_utils.load_simulation(path)
        return jsonify(fds_utils.get_device_metadata(sim))
    except Exception as e:
        return _err(e)


@app.route("/api/device/render", methods=["POST"])
def api_device_render():
    d = _body()
    path = d.get("path") or session.get("sim_path")
    if not path:
        return jsonify({"error": "No simulation loaded"}), 400
    try:
        sim = fds_utils.load_simulation(path)
        result = fds_utils.render_devices(
            sim,
            device_ids=d.get("device_ids", []),
            time_range=d.get("time_range"),
            show_grid=d.get("show_grid", True),
        )
        return jsonify(result)
    except Exception as e:
        return _err(e)


@app.route("/api/device/compare", methods=["POST"])
def api_device_compare():
    d = _body()
    path = d.get("path") or session.get("sim_path")
    if not path:
        return jsonify({"error": "No simulation loaded"}), 400
    try:
        sim = fds_utils.load_simulation(path)
        result = fds_utils.render_device_comparison(
            sim,
            device_ids_left=d.get("device_ids_left", []),
            device_ids_right=d.get("device_ids_right", []),
            time_range=d.get("time_range"),
        )
        return jsonify(result)
    except Exception as e:
        return _err(e)


#  HRR API

@app.route("/api/hrr", methods=["GET"])
def api_hrr():
    path = request.args.get("path") or session.get("sim_path")
    if not path:
        return jsonify({"error": "No simulation loaded"}), 400
    try:
        sim = fds_utils.load_simulation(path)
        return jsonify(fds_utils.get_hrr_metadata(sim))
    except Exception as e:
        return _err(e)


@app.route("/api/hrr/render", methods=["POST"])
def api_hrr_render():
    d = _body()
    path = d.get("path") or session.get("sim_path")
    if not path:
        return jsonify({"error": "No simulation loaded"}), 400
    try:
        sim = fds_utils.load_simulation(path)
        result = fds_utils.render_hrr(
            sim,
            columns=d.get("columns", []),
            time_range=d.get("time_range"),
            show_grid=d.get("show_grid", True),
        )
        return jsonify(result)
    except Exception as e:
        return _err(e)


#  PLOT3D API

@app.route("/api/plot3d", methods=["GET"])
def api_plot3d():
    path = request.args.get("path") or session.get("sim_path")
    if not path:
        return jsonify({"error": "No simulation loaded"}), 400
    try:
        sim = fds_utils.load_simulation(path)
        return jsonify(fds_utils.get_plot3d_metadata(sim))
    except Exception as e:
        return _err(e)


@app.route("/api/plot3d/render", methods=["POST"])
def api_plot3d_render():
    d = _body()
    path = d.get("path") or session.get("sim_path")
    if not path:
        return jsonify({"error": "No simulation loaded"}), 400
    try:
        sim = fds_utils.load_simulation(path)
        result = fds_utils.render_plot3d_cutplane(
            sim,
            p3d_index=d.get("p3d_index", 0),
            time_idx=d.get("time_idx", 0),
            quantity_idx=d.get("quantity_idx", 0),
            axis=d.get("axis", "z"),
            position=d.get("position"),
            vmin=d.get("vmin"),
            vmax=d.get("vmax"),
            cmap=d.get("cmap", "jet"),
            show_colorbar=d.get("show_colorbar", True),
            mask_obstructions=d.get("mask_obstructions", True),
        )
        return jsonify(result)
    except Exception as e:
        return _err(e)


#  SMOKE3D API

@app.route("/api/smoke3d", methods=["GET"])
def api_smoke3d():
    path = request.args.get("path") or session.get("sim_path")
    if not path:
        return jsonify({"error": "No simulation loaded"}), 400
    try:
        sim = fds_utils.load_simulation(path)
        return jsonify(fds_utils.get_smoke3d_metadata(sim))
    except Exception as e:
        return _err(e)


@app.route("/api/smoke3d/render", methods=["POST"])
def api_smoke3d_render():
    d = _body()
    path = d.get("path") or session.get("sim_path")
    if not path:
        return jsonify({"error": "No simulation loaded"}), 400
    try:
        sim = fds_utils.load_simulation(path)
        result = fds_utils.render_smoke3d_cutplane(
            sim,
            smoke_index=d.get("smoke_index", 0),
            time_idx=d.get("time_idx", 0),
            axis=d.get("axis", "z"),
            position=d.get("position"),
            vmin=d.get("vmin"),
            vmax=d.get("vmax"),
            cmap=d.get("cmap", "hot"),
            show_colorbar=d.get("show_colorbar", True),
            mask_obstructions=d.get("mask_obstructions", True),
        )
        return jsonify(result)
    except Exception as e:
        return _err(e)


@app.route("/api/smoke3d/render_multi", methods=["POST"])
def api_smoke3d_render_multi():
    d = _body()
    path = d.get("path") or session.get("sim_path")
    if not path:
        return jsonify({"error": "No simulation loaded"}), 400
    try:
        sim = fds_utils.load_simulation(path)
        result = fds_utils.render_smoke3d_multi(
            sim,
            smoke_index=d.get("smoke_index", 0),
            timesteps_s=d.get("timesteps", []),
            axis=d.get("axis", "z"),
            position=d.get("position"),
            vmin=d.get("vmin"),
            vmax=d.get("vmax"),
            cmap=d.get("cmap", "hot"),
            mask_obstructions=d.get("mask_obstructions", True),
        )
        return jsonify(result)
    except Exception as e:
        return _err(e)


@app.route("/api/smoke3d/animation_frames", methods=["POST"])
def api_smoke3d_animation_frames():
    d = _body()
    path = d.get("path") or session.get("sim_path")
    if not path:
        return jsonify({"error": "No simulation loaded"}), 400
    try:
        sim = fds_utils.load_simulation(path)
        frames = fds_utils.render_smoke3d_animation_frames(
            sim,
            smoke_index=d.get("smoke_index", 0),
            t_start=d.get("t_start", 0),
            t_end=d.get("t_end"),
            n_frames=d.get("n_frames", 20),
            axis=d.get("axis", "z"),
            position=d.get("position"),
            vmin=d.get("vmin"),
            vmax=d.get("vmax"),
            cmap=d.get("cmap", "hot"),
            mask_obstructions=d.get("mask_obstructions", True),
        )
        return jsonify({"frames": frames})
    except Exception as e:
        return _err(e)


@app.route("/api/smoke3d/profile", methods=["POST"])
def api_smoke3d_profile():
    d = _body()
    path = d.get("path") or session.get("sim_path")
    if not path:
        return jsonify({"error": "No simulation loaded"}), 400
    try:
        sim = fds_utils.load_simulation(path)
        result = fds_utils.render_smoke3d_profile(
            sim,
            smoke_index=d.get("smoke_index", 0),
            time_idx=d.get("time_idx", 0),
            axis=d.get("axis", "z"),
            position=d.get("position"),
            profile_direction=d.get("profile_direction", "x"),
            profile_position=d.get("profile_position"),
            mask_obstructions=d.get("mask_obstructions", True),
        )
        return jsonify(result)
    except Exception as e:
        return _err(e)


@app.route("/api/smoke3d/timeseries", methods=["POST"])
def api_smoke3d_timeseries():
    d = _body()
    path = d.get("path") or session.get("sim_path")
    if not path:
        return jsonify({"error": "No simulation loaded"}), 400
    try:
        sim = fds_utils.load_simulation(path)
        result = fds_utils.render_smoke3d_timeseries(
            sim,
            smoke_index=d.get("smoke_index", 0),
            axis=d.get("axis", "z"),
            position=d.get("position"),
            point=d.get("point", {}),
            mask_obstructions=d.get("mask_obstructions", True),
        )
        return jsonify(result)
    except Exception as e:
        return _err(e)


#  PARTICLE API

@app.route("/api/particles", methods=["GET"])
def api_particles():
    path = request.args.get("path") or session.get("sim_path")
    if not path:
        return jsonify({"error": "No simulation loaded"}), 400
    try:
        sim = fds_utils.load_simulation(path)
        return jsonify(fds_utils.get_particle_metadata(sim))
    except Exception as e:
        return _err(e)


@app.route("/api/particle/scatter", methods=["POST"])
def api_particle_scatter():
    d = _body()
    path = d.get("path") or session.get("sim_path")
    if not path:
        return jsonify({"error": "No simulation loaded"}), 400
    try:
        sim = fds_utils.load_simulation(path)
        result = fds_utils.render_particle_scatter(
            sim,
            class_index=d.get("class_index", 0),
            time_idx=d.get("time_idx", 0),
            plane=d.get("plane", "xy"),
            color_quantity=d.get("color_quantity"),
            cmap=d.get("cmap", "jet"),
            show_colorbar=d.get("show_colorbar", True),
        )
        return jsonify(result)
    except Exception as e:
        return _err(e)


@app.route("/api/particle/histogram", methods=["POST"])
def api_particle_histogram():
    d = _body()
    path = d.get("path") or session.get("sim_path")
    if not path:
        return jsonify({"error": "No simulation loaded"}), 400
    try:
        sim = fds_utils.load_simulation(path)
        result = fds_utils.render_particle_histogram(
            sim,
            class_index=d.get("class_index", 0),
            quantity=d.get("quantity", ""),
            time_idx=d.get("time_idx", 0),
            bins=d.get("bins", 50),
        )
        return jsonify(result)
    except Exception as e:
        return _err(e)


#  ISOSURFACE API

@app.route("/api/isosurfaces", methods=["GET"])
def api_isosurfaces():
    path = request.args.get("path") or session.get("sim_path")
    if not path:
        return jsonify({"error": "No simulation loaded"}), 400
    try:
        sim = fds_utils.load_simulation(path)
        return jsonify(fds_utils.get_isosurface_metadata(sim))
    except Exception as e:
        return _err(e)


@app.route("/api/isosurface/render", methods=["POST"])
def api_isosurface_render():
    d = _body()
    path = d.get("path") or session.get("sim_path")
    if not path:
        return jsonify({"error": "No simulation loaded"}), 400
    try:
        sim = fds_utils.load_simulation(path)
        result = fds_utils.render_isosurface_scatter(
            sim,
            iso_index=d.get("iso_index", 0),
            time_idx=d.get("time_idx", 0),
            plane=d.get("plane", "xy"),
            cmap=d.get("cmap", "hot"),
            show_colorbar=d.get("show_colorbar", True),
        )
        return jsonify(result)
    except Exception as e:
        return _err(e)


# PERFORMANCE API (CPU + STEPS)

@app.route("/api/cpu", methods=["GET"])
def api_cpu():
    path = request.args.get("path") or session.get("sim_path")
    if not path:
        return jsonify({"error": "No simulation loaded"}), 400
    try:
        sim = fds_utils.load_simulation(path)
        return jsonify(fds_utils.get_cpu_metadata(sim))
    except Exception as e:
        return _err(e)


@app.route("/api/cpu/render", methods=["POST"])
def api_cpu_render():
    d = _body()
    path = d.get("path") or session.get("sim_path")
    if not path:
        return jsonify({"error": "No simulation loaded"}), 400
    try:
        sim = fds_utils.load_simulation(path)
        result = fds_utils.render_cpu(
            sim,
            columns=d.get("columns", []),
            time_range=d.get("time_range"),
            show_grid=d.get("show_grid", True),
        )
        return jsonify(result)
    except Exception as e:
        return _err(e)


@app.route("/api/steps", methods=["GET"])
def api_steps():
    path = request.args.get("path") or session.get("sim_path")
    if not path:
        return jsonify({"error": "No simulation loaded"}), 400
    try:
        sim = fds_utils.load_simulation(path)
        return jsonify(fds_utils.get_steps_metadata(sim))
    except Exception as e:
        return _err(e)


@app.route("/api/steps/render", methods=["POST"])
def api_steps_render():
    d = _body()
    path = d.get("path") or session.get("sim_path")
    if not path:
        return jsonify({"error": "No simulation loaded"}), 400
    try:
        sim = fds_utils.load_simulation(path)
        result = fds_utils.render_steps(
            sim,
            columns=d.get("columns", []),
            time_range=d.get("time_range"),
            show_grid=d.get("show_grid", True),
        )
        return jsonify(result)
    except Exception as e:
        return _err(e)


#  DOWNLOAD ENDPOINTS

@app.route("/api/download/slice/gif", methods=["POST"])
def download_slice_gif():
    d = _body()
    path = d.get("path") or session.get("sim_path")
    if not path:
        return jsonify({"error": "No simulation loaded"}), 400
    try:
        sim = fds_utils.load_simulation(path)
        gif_buf, fname = fds_utils.export_slice_gif(
            sim,
            slice_id=d.get("slice_id", 0),
            t_start=d.get("t_start", 0),
            t_end=d.get("t_end"),
            n_frames=d.get("n_frames", 20),
            fps=d.get("fps", 4),
            vmin=d.get("vmin"),
            vmax=d.get("vmax"),
            cmap=d.get("cmap", "jet"),
            use_global=d.get("use_global", True),
            mesh_index=d.get("mesh_index"),
        )
        return send_file(gif_buf, mimetype="image/gif",
                         as_attachment=True, download_name=fname)
    except Exception as e:
        return _err(e)


@app.route("/api/download/boundary/gif", methods=["POST"])
def download_boundary_gif():
    d = _body()
    path = d.get("path") or session.get("sim_path")
    if not path:
        return jsonify({"error": "No simulation loaded"}), 400
    try:
        sim = fds_utils.load_simulation(path)
        gif_buf, fname = fds_utils.export_boundary_gif(
            sim,
            obst_id=d.get("obst_id", 0),
            quantity=d.get("quantity", ""),
            orientation=d.get("orientation", 3),
            t_start=d.get("t_start", 0),
            t_end=d.get("t_end"),
            n_frames=d.get("n_frames", 20),
            fps=d.get("fps", 4),
            vmin=d.get("vmin"),
            vmax=d.get("vmax"),
            cmap=d.get("cmap", "hot"),
        )
        return send_file(gif_buf, mimetype="image/gif",
                         as_attachment=True, download_name=fname)
    except Exception as e:
        return _err(e)


#  EXTENDED FDSREADER API (fds_extra.py)

def _finite(obj):
    """Replace NaN/inf by None so the response is valid JSON."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _finite(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_finite(v) for v in obj]
    return obj


def _num(v):
    return None if v in (None, "") else float(v)


class NoSimulation(Exception):
    """Raised when a request carries no simulation path."""


def _sim_from(d):
    path = (d or {}).get("path") or request.args.get("path") or session.get("sim_path")
    if not path:
        raise NoSimulation("No simulation loaded")
    return path, fds_utils.load_simulation(path)


def _json_call(fn):
    """Run fn(sim, payload) and return JSON; errors become {"error": ...}."""
    d = _body()
    try:
        _, sim = _sim_from(d)
        return jsonify(_finite(fn(sim, d)))
    except (NoSimulation, fds_utils.SimulationPathError) as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        return _err(e)


def _file_call(fn, mimetype):
    d = _body()
    try:
        _, sim = _sim_from(d)
        data, fname = fn(sim, d)
        buf = data if hasattr(data, "read") else io.BytesIO(data)
        return send_file(buf, mimetype=mimetype, as_attachment=True, download_name=fname)
    except (NoSimulation, fds_utils.SimulationPathError) as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        return _err(e)


@app.route("/api/overview", methods=["GET", "POST"])
def api_overview():
    return _json_call(lambda sim, d: fds_extra.simulation_overview(sim))


@app.route("/api/geometry/layout", methods=["POST"])
def api_geometry_layout():
    return _json_call(lambda sim, d: fds_extra.render_geometry_layout(
        sim, time=_num(d.get("time")), show_devices=d.get("show_devices", True)))


@app.route("/api/settings", methods=["GET", "POST"])
def api_settings():
    if request.method == "POST":
        return jsonify(fds_extra.set_settings((request.get_json(silent=True) or {}).get("settings", {})))
    return jsonify(fds_extra.get_settings())


@app.route("/api/reload", methods=["POST"])
def api_reload():
    d = _body()
    path = d.get("path") or session.get("sim_path")
    if not path:
        return jsonify({"error": "No simulation loaded"}), 400
    try:
        return jsonify(fds_extra.reload_simulation(path, bool(d.get("clear_persistent", False))))
    except Exception as e:
        return _err(e)


@app.route("/api/export/raw", methods=["POST"])
def api_export_raw():
    return _file_call(lambda sim, d: fds_extra.export_raw(sim, d.get("kind", "all"), d.get("index")),
                      "application/zip")


@app.route("/api/device/stats", methods=["POST"])
def api_device_stats():
    return _json_call(lambda sim, d: {"rows": fds_extra.device_statistics(
        sim, d.get("device_ids", []), d.get("time_range"))})


@app.route("/api/download/devices_csv", methods=["POST"])
def api_devices_csv():
    return _file_call(lambda sim, d: fds_extra.devices_csv(sim, d.get("device_ids") or None), "text/csv")


@app.route("/api/slice/advanced", methods=["POST"])
def api_slice_advanced():
    return _json_call(lambda sim, d: fds_extra.render_slice_advanced(
        sim, d.get("slice_id", 0), mode=d.get("mode", "frame"), timestep=float(d.get("timestep") or 0),
        t_range=d.get("time_range"), stat=d.get("stat", "mean"), masked=bool(d.get("masked")),
        cut_axis=d.get("cut_axis") or None, cut_value=_num(d.get("cut_value")),
        vectors=bool(d.get("vectors")), vector_stride=int(d.get("vector_stride") or 2),
        vmin=_num(d.get("vmin")), vmax=_num(d.get("vmax")), cmap=d.get("cmap", "jet")))


@app.route("/api/download/slice_csv", methods=["POST"])
def api_slice_csv():
    return _file_call(lambda sim, d: fds_extra.slice_csv(
        sim, d.get("slice_id", 0), float(d.get("timestep") or 0), bool(d.get("masked")),
        d.get("cut_axis") or None, _num(d.get("cut_value"))), "text/csv")


@app.route("/api/boundary/stat", methods=["POST"])
def api_boundary_stat():
    return _json_call(lambda sim, d: fds_extra.render_boundary_stat(
        sim, d.get("obst_id", 0), d.get("quantity", ""), int(d.get("orientation", 3)),
        stat=d.get("stat", "max"), t_range=d.get("time_range"), cmap=d.get("cmap", "hot")))


@app.route("/api/download/boundary_csv", methods=["POST"])
def api_boundary_csv():
    return _file_call(lambda sim, d: fds_extra.boundary_csv(
        sim, d.get("obst_id", 0), d.get("quantity", ""), int(d.get("orientation", 3))), "text/csv")


@app.route("/api/particle/tracks", methods=["POST"])
def api_particle_tracks():
    return _json_call(lambda sim, d: fds_extra.render_particle_tracks(
        sim, int(d.get("class_index", 0)), int(d.get("n_tracks") or 25), d.get("plane", "xz"),
        d.get("color_quantity") or None, d.get("cmap", "viridis")))


@app.route("/api/particle/timeseries", methods=["POST"])
def api_particle_timeseries():
    return _json_call(lambda sim, d: fds_extra.render_particle_timeseries(
        sim, int(d.get("class_index", 0)), d.get("quantity") or None))


@app.route("/api/scene/options", methods=["GET", "POST"])
def api_scene_options():
    return _json_call(lambda sim, d: fds_extra.scene_options(sim))


# ── Smokeview-style viewer (smokeview.py): binary frames ────────────────────

def _binary_call(fn):
    """Run fn(sim, payload) -> (meta, bytes); the response body is a 4-byte little-endian length, the meta
    as JSON (space-padded to a multiple of 4 bytes), then the bytes."""
    import json
    import struct
    from flask import Response
    d = _body()
    try:
        _, sim = _sim_from(d)
        meta, data = fn(sim, d)
        head = json.dumps(_finite(meta)).encode()
        head += b" " * (-len(head) % 4)
        return Response(struct.pack("<I", len(head)) + head + data, mimetype="application/octet-stream")
    except (NoSimulation, fds_utils.SimulationPathError) as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        return _err(e)


def _opt_int(v):
    return None if v in (None, "") else int(v)


@app.route("/api/sv/manifest", methods=["GET", "POST"])
def api_sv_manifest():
    return _json_call(lambda sim, d: smokeview.manifest(sim))


@app.route("/api/sv/smoke", methods=["POST"])
def api_sv_smoke():
    return _binary_call(lambda sim, d: smokeview.smoke_frame(
        sim, int(d["index"]), float(d.get("time") or 0), max_voxels=int(d.get("max_voxels") or 2_000_000)))


@app.route("/api/sv/slice", methods=["POST"])
def api_sv_slice():
    return _binary_call(lambda sim, d: smokeview.slice_frame(
        sim, int(d["index"]), float(d.get("time") or 0), axis=d.get("axis"),
        value=None if d.get("value") in (None, "") else float(d["value"])))


@app.route("/api/sv/geom_mesh", methods=["POST"])
def api_sv_geom_mesh():
    return _binary_call(lambda sim, d: smokeview.geom_mesh(sim, int(d["index"])))


@app.route("/api/sv/geom", methods=["POST"])
def api_sv_geom():
    return _binary_call(lambda sim, d: smokeview.geom_frame(sim, int(d["index"]), float(d.get("time") or 0)))


@app.route("/api/sv/vectors", methods=["POST"])
def api_sv_vectors():
    return _binary_call(lambda sim, d: smokeview.vector_frame(
        sim, int(d["index"]), float(d.get("time") or 0),
        stride=int(d["stride"]) if str(d.get("stride") or "").isdigit() and int(d["stride"]) > 0 else None))


@app.route("/api/sv/gslice_mesh", methods=["POST"])
def api_sv_gslice_mesh():
    return _binary_call(lambda sim, d: smokeview.gslice_mesh(sim, int(d["index"])))


@app.route("/api/sv/gslice", methods=["POST"])
def api_sv_gslice():
    return _binary_call(lambda sim, d: smokeview.gslice_frame(sim, int(d["index"]), float(d.get("time") or 0)))


@app.route("/api/sv/boundary", methods=["POST"])
def api_sv_boundary():
    return _binary_call(lambda sim, d: smokeview.boundary_frame(sim, str(d["quantity"]), float(d.get("time") or 0)))


@app.route("/api/sv/iso", methods=["POST"])
def api_sv_iso():
    return _binary_call(lambda sim, d: smokeview.iso_frame(
        sim, int(d["index"]), float(d.get("time") or 0), level=_opt_int(d.get("level"))))


@app.route("/api/sv/particles", methods=["POST"])
def api_sv_particles():
    return _binary_call(lambda sim, d: smokeview.particle_frame(
        sim, int(d["index"]), float(d.get("time") or 0), quantity=d.get("quantity") or None))


@app.route("/api/scene", methods=["POST"])
def api_scene():
    def opt_int(v):
        return None if v in (None, "") else int(v)
    return _json_call(lambda sim, d: fds_extra.scene_payload(
        sim, time=float(d.get("time") or 0), layers=d.get("layers"),
        iso_index=opt_int(d.get("iso_index")), iso_level=opt_int(d.get("iso_level")),
        geom_index=opt_int(d.get("geom_index")), gslice_index=opt_int(d.get("gslice_index")),
        slice_index=opt_int(d.get("slice_index")), part_index=opt_int(d.get("part_index")),
        geom_colour=d.get("geom_colour") or "data", smoke_index=opt_int(d.get("smoke_index")),
        smoke_detail=d.get("smoke_detail") or "medium",
        smoke_opacity=float(d.get("smoke_opacity") or 0.5),
        smoke_threshold=float(d.get("smoke_threshold") if d.get("smoke_threshold") not in (None, "") else 0.05),
        obst_opacity=float(d.get("obst_opacity") or 0.55)))


# ── docs-driven additions (fdsreader 1.13 API) ────────────────────────────

@app.route("/profiles")
def profiles_page():
    return render_template("profile_viewer.html")


@app.route("/api/load_errors", methods=["GET", "POST"])
def api_load_errors():
    return _json_call(lambda sim, d: fds_extra.load_diagnostics(sim))


@app.route("/api/device/activations", methods=["GET", "POST"])
def api_device_activations():
    return _json_call(lambda sim, d: fds_extra.device_activations(sim))


@app.route("/api/device/activations/render", methods=["POST"])
def api_device_activations_render():
    return _json_call(lambda sim, d: fds_extra.render_activation_timeline(sim))


@app.route("/api/profiles", methods=["GET", "POST"])
def api_profiles():
    return _json_call(lambda sim, d: fds_extra.profile_list(sim))


@app.route("/api/profile/render", methods=["POST"])
def api_profile_render():
    return _json_call(lambda sim, d: fds_extra.render_profile(
        sim, d["profile_id"], mode=d.get("mode", "depth"), times=d.get("times") or None,
        n_curves=int(d.get("n_curves") or 6), depths=d.get("depths") or None))


@app.route("/api/download/profile_csv", methods=["POST"])
def api_profile_csv():
    return _file_call(lambda sim, d: fds_extra.profile_csv(sim, d["profile_id"]), "text/csv")


@app.route("/api/boundary/point", methods=["POST"])
def api_boundary_point():
    return _json_call(lambda sim, d: fds_extra.boundary_point(
        sim, d.get("obst_id"), d.get("quantity", ""), float(d["x"]), float(d["y"]), float(d["z"])))


@app.route("/api/locate", methods=["POST"])
def api_locate():
    return _json_call(lambda sim, d: fds_extra.locate_point(
        sim, float(d["x"]), float(d["y"]), float(d["z"]), time=float(d.get("time") or 0)))


@app.route("/api/download/triangles", methods=["POST"])
def api_download_triangles():
    return _file_call(lambda sim, d: fds_extra.export_triangles(
        sim, d.get("kind", "isosurface"), int(d.get("index") or 0), time=float(d.get("time") or 0),
        fmt=d.get("format", "obj")), "application/octet-stream")


@app.route("/api/volume/stats", methods=["POST"])
def api_volume_stats():
    return _json_call(lambda sim, d: fds_extra.volume_statistics(sim, d.get("kind", "plot3d"), int(d.get("index", 0))))


@app.route("/api/csvdata", methods=["GET", "POST"])
def api_csvdata():
    return _json_call(lambda sim, d: fds_extra.csv_sources(sim))


@app.route("/api/csvdata/render", methods=["POST"])
def api_csvdata_render():
    return _json_call(lambda sim, d: fds_extra.render_csv_source(
        sim, d.get("source", "hrr"), d.get("columns", []), d.get("time_range"), d.get("show_grid", True)))


@app.route("/api/download/csvdata", methods=["POST"])
def api_csvdata_download():
    return _file_call(lambda sim, d: fds_extra.csv_source_download(sim, d.get("source", "hrr")), "text/csv")


#  COLORMAPS

@app.route("/api/colormaps")
def colormaps():
    return jsonify({"colormaps": [
        "jet", "hot", "inferno", "magma", "plasma", "viridis",
        "turbo", "coolwarm", "RdYlBu_r", "Spectral_r", "RdBu",
        "gnuplot2", "YlOrRd", "cividis",
    ]})


#  HIGH-RES PNG DOWNLOAD — UNIVERSAL SINGLE FRAME

@app.route("/api/download/png", methods=["POST"])
def download_highres_png():
    """Universal high-res PNG download for any data type."""
    d = _body()
    path = d.get("path") or session.get("sim_path")
    if not path:
        return jsonify({"error": "No simulation loaded"}), 400
    data_type = d.get("data_type", "").strip()
    if not data_type:
        return jsonify({"error": "Missing 'data_type' parameter"}), 400
    try:
        sim = fds_utils.load_simulation(path)
        dpi = _clamp_dpi(d.get("dpi", 300))
        figsize = tuple(d.get("figsize", [12, 8]))
        theme = d.get("theme", "dark")

        # Build type-specific params from the request
        params = {}
        if data_type == "slice":
            params = {
                "slice_id": d.get("slice_id", 0),
                "timestep": d.get("timestep", 0),
                "vmin": d.get("vmin"),
                "vmax": d.get("vmax"),
                "cmap": d.get("cmap", "jet"),
                "use_global": d.get("use_global", True),
                "mesh_index": d.get("mesh_index"),
            }
        elif data_type == "boundary":
            params = {
                "obst_id": d.get("obst_id", 0),
                "quantity": d.get("quantity", ""),
                "orientation": d.get("orientation", 3),
                "timestep": d.get("timestep", 0),
                "vmin": d.get("vmin"),
                "vmax": d.get("vmax"),
                "cmap": d.get("cmap", "hot"),
            }
        elif data_type == "device":
            params = {
                "device_ids": d.get("device_ids", []),
                "time_range": d.get("time_range"),
            }
        elif data_type == "hrr":
            params = {
                "columns": d.get("columns", []),
                "time_range": d.get("time_range"),
            }
        elif data_type == "plot3d":
            params = {
                "p3d_index": d.get("p3d_index", 0),
                "time_idx": d.get("time_idx", 0),
                "quantity_idx": d.get("quantity_idx", 0),
                "axis": d.get("axis", "z"),
                "position": d.get("position"),
                "vmin": d.get("vmin"),
                "vmax": d.get("vmax"),
                "cmap": d.get("cmap", "jet"),
                "mask_obstructions": d.get("mask_obstructions", True),
            }
        elif data_type == "smoke3d":
            params = {
                "smoke_index": d.get("smoke_index", 0),
                "time_idx": d.get("time_idx", 0),
                "axis": d.get("axis", "z"),
                "position": d.get("position"),
                "vmin": d.get("vmin"),
                "vmax": d.get("vmax"),
                "cmap": d.get("cmap", "hot"),
                "mask_obstructions": d.get("mask_obstructions", True),
            }
        elif data_type == "particle":
            params = {
                "class_index": d.get("class_index", 0),
                "time_idx": d.get("time_idx", 0),
                "plane": d.get("plane", "xy"),
                "color_quantity": d.get("color_quantity"),
                "cmap": d.get("cmap", "jet"),
            }
        elif data_type == "isosurface":
            params = {
                "iso_index": d.get("iso_index", 0),
                "time_idx": d.get("time_idx", 0),
                "plane": d.get("plane", "xy"),
                "cmap": d.get("cmap", "hot"),
            }
        elif data_type == "cpu":
            params = {
                "columns": d.get("columns", []),
                "time_range": d.get("time_range"),
            }
        elif data_type == "steps":
            params = {
                "columns": d.get("columns", []),
                "time_range": d.get("time_range"),
            }

        png_buf, fname = fds_utils.export_highres_png(
            sim, data_type, dpi=dpi, figsize=figsize, theme=theme, **params
        )
        return send_file(png_buf, mimetype="image/png",
                         as_attachment=True, download_name=fname)
    except Exception as e:
        return _err(e)


#  HD PNG OF THE VIEW ON SCREEN — re-runs the request that drew the plot, at export DPI / theme

_HD_VIEWS = {
    "/api/slice/render", "/api/slice/render_multi", "/api/slice/profile", "/api/slice/timeseries",
    "/api/slice/advanced", "/api/boundary/render", "/api/boundary/render_multi", "/api/boundary/timeseries",
    "/api/boundary/stat", "/api/boundary/point", "/api/device/render", "/api/device/compare",
    "/api/device/activations/render", "/api/hrr/render", "/api/csvdata/render", "/api/profile/render",
    "/api/plot3d/render", "/api/smoke3d/render", "/api/smoke3d/render_multi", "/api/smoke3d/profile",
    "/api/smoke3d/timeseries", "/api/particle/scatter", "/api/particle/histogram", "/api/particle/tracks",
    "/api/particle/timeseries", "/api/isosurface/render", "/api/volume/stats", "/api/cpu/render", "/api/steps/render",
}


@app.route("/api/download/view", methods=["POST"])
def download_view_png():
    """HD PNG of exactly the plot a viewer shows: its render request is replayed with the figures
    captured at `dpi` and `theme` (multi-time grids, profiles, time series, comparisons, ... included)."""
    d = _body()
    route, body = d.get("route", ""), d.get("body")
    if route not in _HD_VIEWS:
        return jsonify({"error": f"No HD export for {route or 'this view'}"}), 400
    body = dict(body) if isinstance(body, dict) else {}
    body.setdefault("path", d.get("path") or session.get("sim_path"))
    if not body["path"]:
        return jsonify({"error": "No simulation loaded"}), 400
    dpi, theme = _clamp_dpi(d.get("dpi", 300)), "light" if d.get("theme") == "light" else "dark"
    try:
        endpoint, args = app.url_map.bind("localhost").match(route, method="POST")
        with app.test_request_context(route, method="POST", json=body):
            with fds_utils._capture_figures(theme, dpi, None) as figs:
                rv = app.make_response(app.view_functions[endpoint](**args))
        if rv.status_code != 200:
            return rv
        if not figs:
            return jsonify({"error": "This view has no image to export"}), 400
        sim = fds_utils.load_simulation(body["path"])
        chid = fds_utils._safe_filename(getattr(sim, "chid", "fds"))
        name = re.sub(r"[^A-Za-z0-9_.\-]+", "_", str(d.get("name") or route.split("/api/")[-1])).strip("_.")[:80]
        figs[-1].seek(0)
        return send_file(figs[-1], mimetype="image/png", as_attachment=True,
                         download_name=f"{chid}_{name}_{dpi}dpi.png")
    except Exception as e:
        return _err(e)


#  HIGH-RES PNG SEQUENCE — MULTI-TIMESTEP (ZIP)

@app.route("/api/download/png/sequence", methods=["POST"])
def download_png_sequence():
    """Multi-timestep PNG sequence as ZIP archive."""
    d = _body()
    path = d.get("path") or session.get("sim_path")
    if not path:
        return jsonify({"error": "No simulation loaded"}), 400
    data_type = d.get("data_type", "").strip()
    if not data_type:
        return jsonify({"error": "Missing 'data_type' parameter"}), 400
    try:
        sim = fds_utils.load_simulation(path)
        dpi = _clamp_dpi(d.get("dpi", 300))
        figsize = tuple(d.get("figsize", [12, 8]))
        theme = d.get("theme", "dark")
        t_start = d.get("t_start", 0)
        t_end = d.get("t_end")
        n_frames = d.get("n_frames", 20)

        params = {}
        if data_type == "slice":
            params = {
                "slice_id": d.get("slice_id", 0),
                "vmin": d.get("vmin"),
                "vmax": d.get("vmax"),
                "cmap": d.get("cmap", "jet"),
                "use_global": d.get("use_global", True),
                "mesh_index": d.get("mesh_index"),
            }
        elif data_type == "boundary":
            params = {
                "obst_id": d.get("obst_id", 0),
                "quantity": d.get("quantity", ""),
                "orientation": d.get("orientation", 3),
                "vmin": d.get("vmin"),
                "vmax": d.get("vmax"),
                "cmap": d.get("cmap", "hot"),
            }
        elif data_type == "smoke3d":
            params = {
                "smoke_index": d.get("smoke_index", 0),
                "axis": d.get("axis", "z"),
                "position": d.get("position"),
                "vmin": d.get("vmin"),
                "vmax": d.get("vmax"),
                "cmap": d.get("cmap", "hot"),
                "mask_obstructions": d.get("mask_obstructions", True),
            }
        elif data_type == "particle":
            params = {
                "class_index": d.get("class_index", 0),
                "plane": d.get("plane", "xy"),
                "color_quantity": d.get("color_quantity"),
                "cmap": d.get("cmap", "jet"),
            }

        zip_buf, fname = fds_utils.export_multi_timestep_pngs(
            sim, data_type,
            t_start=t_start, t_end=t_end, n_frames=n_frames,
            dpi=dpi, figsize=figsize, theme=theme, **params
        )
        return send_file(zip_buf, mimetype="application/zip",
                         as_attachment=True, download_name=fname)
    except Exception as e:
        return _err(e)




if __name__ == "__main__":
    print("=" * 60)
    print("  FDS Viewer — Fire Dynamics Simulation Explorer")
    print(f"  http://localhost:{os.environ.get('FDSVIEWER_PORT', '5000')}")
    print("=" * 60)
    # Local-only by default: debug=True with host 0.0.0.0 exposes the Werkzeug debugger
    # (arbitrary code execution) and the folder browser to the whole network.
    host = os.environ.get("FDSVIEWER_HOST", "127.0.0.1")
    port = int(os.environ.get("FDSVIEWER_PORT", "5000"))
    debug = os.environ.get("FDSVIEWER_DEBUG", "0") == "1"
    if host != "127.0.0.1" and debug:
        print("  Refusing debug mode on a network interface; starting without the debugger.")
        debug = False
    app.run(debug=debug, host=host, port=port, threaded=True)
