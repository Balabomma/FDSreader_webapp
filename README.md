# FDSReader Webapp: a web interface for fdsreader

A Flask web application for looking at the output of FDS (Fire Dynamics Simulator) cases in the browser. It reads the
files with the [`fdsreader`](https://github.com/FireDynamics/fdsreader) Python module and shows them as 2-D plots and
3-D views. It draws slices, boundary data, devices, HRR, Plot3D, Smoke3D, particles, isosurfaces, wall profiles and
run performance, and has a Smokeview-style 3-D player. Every plot can be exported as a 300 DPI PNG for reports and
papers.

The app also corrects several problems in fdsreader 1.13.0 that silently give wrong or missing data. They were
found on real cases (large multi-mesh runs, terrain runs, multi-resolution meshes) and checked against the raw FDS
files; see [fdsreader problems fixed inside the app](#fdsreader-problems-fixed-inside-the-app).

## Contents

1. [What the app shows](#what-the-app-shows)
2. [Requirements](#requirements)
3. [Installation](#installation)
4. [Running the app](#running-the-app)
5. [Step-by-step guide](#step-by-step-guide)
6. [Exporting figures and data](#exporting-figures-and-data)
7. [FDS input needed for each viewer](#fds-input-needed-for-each-viewer)
8. [Large cases and performance](#large-cases-and-performance)
9. [Troubleshooting](#troubleshooting)
10. [Feature reference](#feature-reference)
11. [fdsreader problems fixed inside the app](#fdsreader-problems-fixed-inside-the-app)
12. [Project structure](#project-structure)
13. [API reference](#api-reference)
14. [Dependencies](#dependencies)
15. [Acknowledgments](#acknowledgments)
16. [Citing](#citing)
17. [License](#license)

## What the app shows

| Page | What it shows |
|---|---|
| **Home** | Load a case, recent cases, a count of what the case contains, tiles for each viewer (dimmed when the case has no such output) |
| **Overview** | Case metadata, `.out` run status, data inventory, meshes, obstructions, surfaces, vents, geometry layout, point locator, fdsreader settings, raw-data export |
| **Slice Viewer** | `&SLCF` slices: single time, multi-time grid, animation, line profile, point time series, time statistics, velocity vectors, CSV |
| **Boundary Viewer** | `&BNDF` data on obstruction faces: single time, multi-time grid, animation, face time series, value at a point, statistic maps, CSV |
| **Devices** | `&DEVC` time series (one panel per unit), dual-axis comparison, statistics table, activation timeline, CSV |
| **HRR** | `CHID_hrr.csv` columns, plus `CHID_mass.csv` and `CHID_ctrl.csv` when written |
| **Plot3D** | `.q` files: cut planes through the full 3-D field, domain statistics vs time |
| **Smoke3D** | `.s3d` files in physical units: cut planes, multi-time grid, animation, line profile, point time series, domain statistics |
| **Particles** | `.prt5` files: scatter, histogram, tracks, quantity vs time |
| **Isosurfaces** | `&ISOF` surfaces projected onto a plane, triangle export (OBJ/STL/PLY) |
| **Wall Profiles** | `&PROF` in-depth solid profiles: value vs depth, value vs time, CSV |
| **Performance** | `CHID_cpu.csv` (time per routine and MPI rank) and `CHID_steps.csv` (time-step history) |
| **3D Scene** | Interactive Plotly scene: meshes, obstructions, devices, slices, isosurfaces, particles, Smoke3D volume, GEOM surfaces and cut-cell slices |
| **Smokeview** | three.js player in the style of Smokeview: smoke, fire and temperature volumes, slices, vectors, boundary colours, isosurfaces, particles, devices, clipping, high-resolution PNG |
| **Help** | Every control explained, the FDS input each viewer needs, the equivalent fdsreader code, troubleshooting |

## Requirements

| Item | Needed |
|---|---|
| Python | **3.10 or newer** (fdsreader 1.13 requires ≥ 3.10). Developed and tested on Python 3.12.9 |
| Operating system | Windows 10/11 (main test platform), Linux or macOS |
| Browser | A current Chrome, Edge or Firefox with WebGL (the Smokeview page uses WebGL 2) |
| Internet access in the browser | Bootstrap, three.js and Plotly are loaded from the jsDelivr CDN; without it the pages load unstyled and the 3-D pages stay empty |
| FDS output | A case folder with its `CHID.smv` and output files. Outputs of FDS 6.7 to 6.11 have been tested; completed, stopped and still-running cases all open |
| Memory | Depends on the case: large multi-mesh Smoke3D/Plot3D runs need several GB of RAM (see [Large cases](#large-cases-and-performance)) |

FDS itself is **not** needed: the app only reads the files FDS wrote.

## Installation

### Option 1: quick install (one command)

Needs Python 3.10+ and Git already installed. The installer clones the repository into `FDSreader_webapp`, creates a
virtual environment `venv` in it and installs the dependencies.

**Windows (Command Prompt or PowerShell):**
```cmd
curl -fsSL https://raw.githubusercontent.com/Balabomma/FDSreader_webapp/master/install.bat -o install.bat && install.bat
```

**Linux / macOS:**
```bash
curl -fsSL https://raw.githubusercontent.com/Balabomma/FDSreader_webapp/master/install.sh | bash
```

Then go to [Running the app](#running-the-app).

### Option 2: manual installation, step by step

#### Step 1: install Git (optional, only for cloning)

- **Windows:** download from <https://git-scm.com/install/windows>, run the installer with the default options,
  then check in a new Command Prompt: `git --version`
- **Ubuntu / Debian:** `sudo apt-get update && sudo apt-get install git`
- **macOS:** `xcode-select --install` (or `brew install git`)

#### Step 2: get the code

```bash
git clone https://github.com/Balabomma/FDSreader_webapp.git
cd FDSreader_webapp
```

Without Git: on the GitHub page click **Code → Download ZIP**, extract it, and open a terminal in the extracted
folder.

#### Step 3: install Python 3.10+ and create a virtual environment

Use **either** plain Python (venv) **or** Anaconda/Miniconda.

**A. Plain Python (venv)**

*Windows (Command Prompt):*
```cmd
:: Install Python 3.12 from https://www.python.org/downloads/ and tick "Add Python to PATH"
python --version
python -m venv venv
venv\Scripts\activate
```

*Windows (PowerShell):* the same, but activate with `venv\Scripts\Activate.ps1`. If PowerShell refuses to run the
script, run once: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

*Linux / macOS:*
```bash
sudo apt-get install python3 python3-venv python3-pip   # Ubuntu/Debian; on macOS use the python.org installer or brew
python3 --version                                       # must print 3.10 or newer
python3 -m venv venv
source venv/bin/activate
```

The prompt starts with `(venv)` while the environment is active.

**B. Anaconda / Miniconda** (<https://www.anaconda.com/download>)

```bash
conda create -n fdsreader python=3.12
conda activate fdsreader
```

#### Step 4: install the dependencies

With the environment active:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Use `pip` inside the conda environment too: fdsreader is published on PyPI, not on conda-forge.

#### Step 5: check the installation

```bash
python -c "import fdsreader, flask, matplotlib; print('fdsreader', fdsreader.__version__)"
```

It should print `fdsreader 1.13.0` or newer.

### Updating

```bash
cd FDSreader_webapp
git pull
venv\Scripts\activate          # Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
```

Restart the app afterwards (and reload open browser tabs).

### Uninstalling

Delete the `FDSreader_webapp` folder (the virtual environment is inside it). With conda, also run
`conda env remove -n fdsreader`. The app writes nothing elsewhere, except an optional `CHID.pickle` cache in case
folders when you switch fdsreader caching on.

## Running the app

1. Open a terminal in the app folder and activate the environment:
   - Windows: `venv\Scripts\activate`
   - Linux / macOS: `source venv/bin/activate`
   - conda: `conda activate fdsreader`
2. Start the server:
   ```bash
   python app.py
   ```
3. Open **<http://localhost:5000>** in the browser.
4. To stop the server, press **Ctrl+C** in the terminal.

By default the server listens on this computer only (127.0.0.1) and the Flask debugger is off. API requests are
handled one at a time (matplotlib and fdsreader are not thread-safe), so a long render delays the next one.

**Settings (environment variables, all optional):**

| Variable | Default | Meaning |
|---|---|---|
| `FDSVIEWER_PORT` | `5000` | Port of the web server |
| `FDSVIEWER_HOST` | `127.0.0.1` | `0.0.0.0` shares the app on your network. Anyone who can reach it can browse folders on this PC, so only do this on a trusted network. The debugger is then always off |
| `FDSVIEWER_DEBUG` | `0` | `1` turns on the Flask debugger (local only) |
| `FDSVIEWER_CACHE` | `0` | `1` turns fdsreader caching on (writes `CHID.pickle` into each case folder) |
| `FDSVIEWER_BNDF_CACHE_MB` | `1024` | Memory for boundary-file reads |
| `FDSVIEWER_GLOBAL_CACHE_MB` | `2048` | Memory for merged multi-mesh arrays |

Examples:
```cmd
:: Windows Command Prompt
set FDSVIEWER_PORT=8080
python app.py
```
```powershell
# Windows PowerShell
$env:FDSVIEWER_PORT = "8080"; python app.py
```
```bash
# Linux / macOS
FDSVIEWER_PORT=8080 python app.py
```

## Step-by-step guide

### 1. Load a case

On **Home**, paste the path of the case folder into the box and click **Load**. Any of these works:

- the folder FDS wrote into (it holds `CHID.smv`);
- the `CHID.smv` file itself, or any other file of the case (`.fds`, `.out`, a CSV);
- a parent folder: a single case below it opens directly, several are listed to pick from;
- a path copied with Windows "Copy as path" (the quotes are fine).

The folder button opens a browser of your drives (case folders are flagged; double-click to load). Cases you
opened before are listed under **Recent cases**. After loading, Home shows how many slices, obstructions, devices,
etc. the case has, a warning if fdsreader skipped part of the output, and the viewer tiles (dimmed when the case has
no such output). The badge at the top right shows the loaded CHID; click it for the Overview.

A case that is still running can be opened; use **Reload case** on the Overview to pick up new output.

### 2. Check the case on the Overview

The **Overview** shows the FDS version, title, time range and whether the run finished (from the end of
`CHID.out`), the data inventory, and tables of meshes, obstructions, surfaces and vents. It also has:

- **Geometry layout** (**Draw**): top, front and side views of the obstructions and devices at any time;
- **Point locator** (**Locate**): which mesh and cell holds an (x, y, z) point and whether it is inside an obstruction;
- **fdsreader settings**: caching, lazy loading, error handling, debug;
- **Raw data export** (**Export ZIP**): fdsreader's exporters (raw arrays + YAML) for the whole case, one slice, one obstruction or
  one Smoke3D quantity.

### 3. Use the viewers

Every viewer opens with its first dataset selected. Pick what to show in the left panel and click the render
button; the plot appears on the right. Typical workflows:

- **Slices.** Choose a slice (the list names the plane FDS wrote, e.g. `TEMPERATURE (y = 0.5 m)`), *Global (merged)*
  or *Single mesh*, then a **View mode**: *Single Timestep* (time slider), *Multi Timestep* (pick several times
  for a grid with one colour scale), *Animation* (frames in the browser with play, pause, step and seek), *Line
  Profile* or *Point Time-Series*. Set the colour map and min/max if needed. *More fdsreader options* adds masking
  of obstructions, velocity vectors (needs `VECTOR=T`), time statistics (mean, standard deviation, minimum, maximum,
  time of maximum) and a CSV of the frame.
- **Boundaries.** Choose an obstruction, the quantity and the face orientation (±x, ±y, ±z), then *Single*, *Multi
  timestep*, *Animation* or *Time-series (centre)*. Extra options: **Plot point history** at any point on the face,
  **Render statistic map** (e.g. peak wall temperature) and face mean/max/min vs time as CSV.
- **Devices.** Tick devices (filter by quantity), set an optional time window and click **Plot Devices**. Devices in
  different units go to separate panels. *Dual-Axis Comparison* mode puts one set on the left axis and another on the right.
  **Statistics table** gives min, max, time of max, mean, standard deviation and final value; **Activation events** shows
  when sprinklers, detectors, SETPOINT devices and timers switched.
- **HRR.** Choose the data file (HRR, mass, control functions), tick columns or use a preset, and click **Plot HRR**.
- **Plot3D / Smoke3D.** Choose the dataset and quantity, the cut-plane axis and position, the time, and render.
  Nodes inside obstructions are greyed out. **Domain statistics** plots the mean, ±1 standard deviation and min-max
  over the whole domain against time.
- **Particles.** Scatter of positions on a plane (coloured by a particle quantity), histogram, tracks of individual
  particles, or a quantity against time.
- **Isosurfaces.** Projection of each level onto XY, XZ or YZ; export the triangles as OBJ, STL or PLY, or open
  them in the 3D Scene.
- **Wall Profiles.** Temperature (or another quantity) through the solid against depth at chosen times, or against
  time at chosen depths.
- **Performance.** CPU time per routine for each MPI rank (load imbalance), or the time-step history.
- **3D Scene.** Tick layers (meshes, obstructions, devices, slice, isosurface, particles, Smoke3D volume, GEOM,
  cut-cell slice), set the time and click **Render**; rotate with the mouse.
- **Smokeview** (3D Data menu). Plays the case in 3-D: smoke (soot, Beer-Lambert), fire (HRRPUV above a cut-off),
  temperature volume, any number of slices, vectors, boundary colours on obstructions, isosurfaces, particles and
  devices. Keys: **Space** play/pause, **←/→** step. Use the clip planes and the view presets, and **Save PNG** at
  1×, 2× or 4× resolution.

**Help** (top right) explains every control in more detail.

### 4. Choose the look of the figures

The three buttons at the top right switch the theme: **dark**, **light** and **sky blue**. Exports follow it: with
the dark theme the PNG is dark; with the light or sky-blue theme the PNG is a white, print-ready figure with dark
text and darker line colours.

## Exporting figures and data

| What | Where | Result |
|---|---|---|
| HD PNG (300 DPI) of exactly the plot on screen | **Download HD PNG** on each viewer | `CHID_<what>_300dpi.png`; multi-time grids, profiles, time series, comparisons and statistics included |
| Current frame as shown | **Download Current Frame (PNG)** | the on-screen image |
| One PNG per selected time, shared colour scale | Multi Timestep mode → **Download Separate PNGs (ZIP, 300 DPI)** | ZIP of PNGs (slices, boundaries) |
| Animation | **GIF**, **PNGs** (animation panel) | GIF (slices, boundaries) or ZIP of frames (slices, boundaries, Smoke3D, particles); one colour range for all frames |
| Smokeview picture | Smokeview → **Save PNG** (1×/2×/4×) | PNG with colour bars, device labels and time drawn at that resolution |
| Data | CSV buttons | slice frame, boundary face statistics, devices (selected or all), HRR/mass/ctrl, wall profiles |
| Raw arrays | Overview → **Raw data export** | ZIP of fdsreader's raw export (NumPy arrays + YAML metadata) |
| Triangles | Isosurfaces / 3D Scene → export | OBJ, STL or PLY |

For a scripted Smokeview figure, run `smokeview.capture(4)` in the browser console: it returns the PNG as a data URL.

## FDS input needed for each viewer

| Viewer | FDS input | Files read |
|---|---|---|
| Slices | `&SLCF PBY=0.5, QUANTITY='TEMPERATURE' /` (add `VECTOR=T` for velocity arrows, `CELL_CENTERED=T` for cell values) | `.sf` |
| Boundaries | `&BNDF QUANTITY='WALL TEMPERATURE' /` and `BNDF_DEFAULT` / `BNDF_OBST` | `.bf` |
| Devices | `&DEVC ID=..., XYZ=..., QUANTITY=... /` (line devices: `POINTS=`) | `CHID_devc.csv`, `CHID_line.csv` |
| HRR | always written; `&DUMP MASS_FILE=T` for `CHID_mass.csv`; `&CTRL` for `CHID_ctrl.csv` | `CHID_hrr.csv`, `CHID_mass.csv`, `CHID_ctrl.csv` |
| Plot3D | `&DUMP DT_PL3D=..., PLOT3D_QUANTITY(1:5)=... /` | `.q` |
| Smoke3D | on by default (`&DUMP SMOKE3D=T`); `&SMOKE3D` for more quantities | `.s3d`, `.s3dd`, `.sz` |
| Particles | `&PART ...` (sprinklers, nozzles, tracers) | `.prt5` |
| Isosurfaces | `&ISOF QUANTITY='TEMPERATURE', VALUE(1)=300. /` | `.iso` |
| Wall Profiles | `&PROF ID=..., XYZ=..., IOR=..., QUANTITY='TEMPERATURE' /` | `CHID_prof_n.csv` |
| Performance | always written (`CHID_cpu.csv` at the end of the run or every `DT_CPU`) | `CHID_cpu.csv`, `CHID_steps.csv` |
| 3D Scene / Smokeview GEOM | `&GEOM`, terrain, `&BNDF` on GEOM, `&SLCF SLICETYPE='INCLUDE_GEOM'` / `'CUT_CELLS'` | `.ge`, `.be`, `.gsf`, `.sf` |

FDS+Evac (evacuation) output is not supported: it exists only in FDS 6.7.7 and older.

## Large cases and performance

- The first load of a case parses the `.smv` and can take tens of seconds on large multi-mesh runs; after
  that the case stays in memory and switching viewers is quick.
- Smoke3D and Plot3D views merge only the frames they draw; whole-run passes (domain statistics, point time series)
  work through the frames block by block, so very large runs do not exhaust memory.
- Boundary files are read once into a memory cache (`FDSVIEWER_BNDF_CACHE_MB`), so pages that touch every face stay
  fast.
- fdsreader caching (`CHID.pickle`) is **off** by default because it writes into every case folder; switch it on in
  the Overview or with `FDSVIEWER_CACHE=1` to speed up reopening very large cases.
- Exports are limited to 50-1200 DPI and 1000 frames.

## Troubleshooting

| Problem | Cause and fix |
|---|---|
| `ModuleNotFoundError: No module named 'fdsreader'` (or flask) | The virtual environment is not active. Activate it (`venv\Scripts\activate`) and run `python app.py` again |
| `pip` fails on fdsreader, or "requires a different Python" | Python is older than 3.10. Install Python 3.12 and recreate `venv` |
| `Address already in use` / port 5000 busy | Another program uses the port: start with `FDSVIEWER_PORT=8080` (see [Running the app](#running-the-app)) |
| Page has no styling, or the 3D Scene / Smokeview stays blank | The browser cannot reach the jsDelivr CDN (offline or blocked by a proxy) |
| Smokeview is black or very slow | WebGL is off or the browser uses software rendering: enable hardware acceleration in the browser settings |
| "Path not found" | Check the path; on Windows a path copied with "Copy as path" works, quotes included |
| "N cases in … Pick one" | The folder holds several `.smv` files: click the one you want |
| A viewer says the case has no such output | The case has no output of that type; the FDS input table above shows what to add |
| "the run ended before its first … output" | The run stopped before the first `DT_SLCF` / `DT_BNDF` / `DT_DEVC` output |
| Warning "fdsreader skipped part of this case" | fdsreader could not parse some files (listed in the warning); everything else loaded normally |
| A plot looks out of date after the run continued | Overview → **Reload case** |
| Changed the code or templates | Restart the server; reload the browser tab |

## Feature reference

### Full fdsreader coverage (tested with fdsreader 1.13.0)
| fdsreader feature | Where in the app |
|---|---|
| `Simulation` metadata: version, title, time range, HRRPUV cut-off, `.out` status | **Overview** |
| `meshes`, `obstructions` (bounding box, faces, quantities, hide/show times), `surfaces`, `ventilations` | **Overview** tables + geometry layout (top/front/side views at any time) |
| `slices`: `to_global` (merged / single mesh / `masked=True`), 3-D slices cut at any x/y/z, `vector_data` (velocity arrows), time statistics (mean, std, min, max, time of max), CSV of a frame | **Slice Viewer** (+ "More fdsreader options") |
| `geomslices` (cut-cell slices through `&GEOM`) and `geom_data` (GEOM boundary data) | **3D Scene** |
| `obstructions` boundary data: statistic maps (peak wall temperature etc.), face mean/max/min CSV | **Boundary Viewer** |
| `devices` incl. line devices (`POINTS=`), statistics table, CSV (`to_pandas_dataframe`) | **Devices** |
| `hrr`, `mass` (`MASS_FILE=T`), `ctrl` (control functions) CSV outputs, CSV download | **HRR** (data-file selector) |
| `data_3d` (Plot3D) and `smoke_3d`: cut planes and domain statistics vs time | **Plot3D**, **Smoke3D** |
| `smoke_3d` as semi-transparent volume (Plotly) | **3D Scene** |
| Smokeview-style 3-D playback: smoke + fire + temperature volumes, slices, boundary colours on obstructions, isosurfaces, particles, devices, clip planes, view presets, PNG | **Smokeview** (3D Data menu) |
| `particles`: scatter, histogram, tracks by `tags`, count & quantity vs time, 3-D view | **Particles**, **3D Scene** |
| `isosurfaces`: 2-D projection and full triangle meshes per level, coloured by `QUANTITY2` | **Isosurfaces**, **3D Scene** |
| `cpu` (per-rank routine timings), `steps` (time-step history) | **Performance** |
| `settings` (`ENABLE_CACHING`, `LAZY_LOAD`, `IGNORE_ERRORS`, `DEBUG`), `clear_cache` / reload | **Overview** |
| `fdsreader.export` raw arrays + YAML (whole case, one slice, obstruction or Smoke3D) | **Overview** → Raw data export |
| `Simulation.load_errors` (modules fdsreader skipped while parsing) | warning on **Home** and **Overview** |
| `Device.activation_times` (sprinklers, detectors, SETPOINT devices, timers) | **Devices** → Activation events |
| `Simulation.profiles` (`&PROF` wall profiles) | **Wall Profiles** (More menu) |
| nearest boundary patch (`Obstruction.get_nearest_patch`) | **Boundary Viewer** → value vs time at a point |
| `Mesh.coordinate_to_index`, `get_nearest_coordinate`, `get_obstruction_mask` | **Overview** → Point locator |
| `Isosurface.to_global`, GEOM / geometry-slice triangles → OBJ, STL, PLY | **Isosurfaces**, **3D Scene** |
| `GeomBoundary.surf_ind` (GEOM faces by SURF_ID colour) | **3D Scene** |
| Large GEOM / isosurface meshes thinned for the browser by merging nearby vertices (closed surface kept; boundary values averaged per merged face); GEOM layer on by default | **3D Scene** |
| Obstruction opacity slider (× the FDS `TRANSPARENCY`); AGL slices drawn opaque on the terrain; isosurface levels share one `QUANTITY2` colour range; time slider ends where a stopped run stopped (last `CHID_hrr.csv` row), not at `T_END` | **3D Scene** |
| Slice list names the plane FDS wrote (`x = 1.5625 m` for `PBX=1.55` cell-centred, "5 m above terrain" for AGL); line profile defaults to the mid-plane at the last output; boundary colour bars carry the unit, titles the obstruction ID, and a face with one value everywhere says so | **Slices**, **Boundaries** |
| Device and CSV plots never share an axis between units (one panel per unit; kW and kg/s columns of `CHID_hrr.csv` read from its units row, which fdsreader drops); `CHID_ctrl.csv` status drawn as F/T steps; quantity filter by quantity + unit (point U-VELOCITY m/s vs an AREA INTEGRAL m³/s); line-device profiles with a second unit on their own axis; legends hidden above 40 series; a time window of "to 0 s" honoured and an empty window explained; activation chart ends at the last written output and shows `INITIAL_STATE=T` devices as ON from 0 s | **Devices**, **HRR** |
| Smoke3D colour range scanned once per quantity and cached (was a whole-run pass on every render); an all-zero Smoke3D HRRPUV is explained (FDS writes it as bytes of 0–`HRRPUV_MAX_SMV`) | **3D Scene** |
| Explorer `color_limits` rule (zero-centred scale for signed quantities) | colormap *auto* on Slices, Boundaries, Plot3D |
| `fdsreader.explorer` (CLI / terminal UI / Jupyter) | run `venv\Scripts\fdsreader-explorer-cli CASE [-i]`, see Help |

### Device Data (DEVC)
- Select and compare multiple device time-series
- Line devices (`POINTS=`) listed per point as `ID[k]` and plotted as end-of-run profiles
- Dual-axis comparison mode (left/right axes, each labelled with every quantity and unit on it)
- Quantity filtering by quantity and unit
- Customizable time range filtering
- One panel per unit, so devices in different units never share a scale

### Heat Release Rate (HRR)
- Plot HRR and energy balance columns (Q_RADI, Q_CONV, Q_COND, etc.); kW and kg/s (MLR_*) columns in separate panels
- `CHID_mass.csv` (`MASS_FILE=T`) and `CHID_ctrl.csv` (control functions, drawn as F/T steps)
- Quick presets (HRR Only, All Q_*, All Columns)
- Customizable time range

### Slice Data (SLCF)
- **2D contour visualization** with time slider
- **Multi-time snapshot grids** (panels sized to the plane's shape, one colour scale)
- **Time-step animation** with play/pause/seek controls
- **Line profile extraction** along any spatial direction
- **Point time-series** at any (x,y,z) location
- **Multi-mesh support** via `to_global()` merging
- Customizable colormaps and value ranges

### Boundary Data (BNDF)
- **2D boundary field visualization** by obstruction
- **Orientation and quantity selection**
- **Multi-time snapshot grids** with shared colour scale
- **Time-step animation** with playback controls
- **Center-point time-series**
- Customizable colormaps and value ranges

### Plot3D Data (PL3D)
- 3D volumetric cut-plane visualization; all meshes merged, also of different resolution (a 5 cm + 10 cm test case:
  29,850 interior nodes equal to the raw `.q` values)
- Axis selection (X, Y, Z) with position control
- Customizable colormaps and value ranges
- Obstructions greyed out (on by default): FDS writes ambient temperature and zero velocity at Plot3D nodes inside a
  solid, which the cut plane drew like air. Nodes strictly inside an obstruction present at that time (HIDE/SHOW
  followed) are grey, and each obstruction the plane crosses is outlined at its grid-snapped bounds; nodes on its
  faces keep their gas-averaged values. A one-cell-thick wall has no interior node and is outlined only
- Times shown with two decimals when needed (an output at 2.01 s read as 2.0 s)
- Domain statistics vs time leave out nodes inside obstructions (they pulled the mean towards ambient); the ± 1 std
  band is clipped to the min-max range

### Smokeview (3D Data → Smokeview)
- three.js page that plays the case like Smokeview: soot drawn by Beer–Lambert attenuation exp(−K ρ Δs) with the
  `SMOKF3D` mass extinction coefficient, fire where HRRPUV exceeds a cutoff (200 kW/m³ default, 50 % opacity depth
  adjustable), optional temperature volume; the rays stop at opaque obstructions
- Slices (several at once), boundary quantity coloured on the obstruction faces (on by default, WALL TEMPERATURE
  first; a face disappears with its obstruction), isosurfaces, particles (coloured by a particle quantity), devices
  with labels, obstructions hidden/created in time, mesh outlines
- 3-D slices (`&SLCF XB=` over a volume) as one plane through the volume: pick x/y/z and drag the position (it snaps
  to the slice's nodes, or cell centres when cell-centred). Each mesh contributes its own nearest plane and only those
  are merged, never the whole 4-D slice; the colour range is the whole 3-D slice's, so it does not change as the
  plane moves. Checked against the raw `.sf` on 5 cm + 10 cm meshes, node and cell-centred (9,906 values, 0
  difference). FDS writes 3-D slices every `DT_SL3D` (default a fifth of the run), so the panel shows the frame time
  in use
- Cut-cell (GEOM) slices, `&SLCF SLICETYPE='INCLUDE_GEOM'` (a plane including the cut-cell triangles) and
  `'CUT_CELLS'` (the cut cells themselves; FDS writes 0 for every value, so they are drawn as a grey grid). Read from
  the `.gsf`/`.sf` records directly: fdsreader 1.13 takes their times from the one-line `.sf.bnd` (1 frame) and
  reads one value per face where a node-centred slice holds one per vertex. The 3D Scene layer and the OBJ/PLY
  export use the same reader
- Velocity vectors on 2-D slices written with `VECTOR=T`: arrows from all three components FDS writes (U/V/W),
  coloured by speed or white/black, density and length adjustable; "arrows only" hides the slice plane, as Smokeview
  shows a vector slice. One frame is read at a time (memory map of the `.sf` records, not fdsreader's whole-run
  `vector_data`) and merged over the meshes with the scalar slices' assembly; checked equal to fdsreader per mesh and
  to the validated scalar merge on a 10-mesh case with 12.5-92 mm cells (cell-centred)
- Obstructions in their FDS colours, as Smokeview draws them from the `.smv`: each face its SURF colour, or the
  `&OBST COLOR`/`RGB` (with `TRANSPARENCY`) when given; `COLOR='INVISIBLE'` (on the OBST, or on the SURF of
  every face) and obstructions FDS hides inside a finer mesh are not drawn. The 3D Scene and the Overview geometry
  layout use the same colours. The layout draws the pieces in one collection per view (6787 terrain blocks 26 s → 5 s),
  far to near so each view shows the nearest face, and INVISIBLE obstructions as dashed outlines (still solid in FDS).
  Checked against a small case using every colour route (`&SURF COLOR`/`RGB`/`TRANSPARENCY`/`INVISIBLE`, `SURF_IDS`,
  `&OBST COLOR`/`RGB`/`TRANSPARENCY`/`INVISIBLE`): 9/9 match the `.smv`
- GEOM surfaces (terrain, `&GEOM`): drawn with relief shading, coloured by a GEOM boundary quantity (on by default,
  the first one, e.g. FIRE ARRIVAL TIME; faces without a value grey) or by their SURF colours; one frame of face
  values per time step (2.3 M faces: ~9 MB). A run that stopped before its first GEOM boundary output still shows
  its GEOM shapes in their SURF colours, read from the `.ge` file (fdsreader keeps only its path); the 3D Scene
  offers the same as "GEOM shapes"
- Cells and faces without a value (solid cells, fire not arrived) are left out. They are sent as -1, not NaN:
  WebGL on Windows (ANGLE / Direct3D 11) filters a NaN texel to 0, which drew them in the lowest colour
- Play/pause, step, frame skip, 2-30 fps, loop (Space and ←/→ keys); x/y/z clip planes; front/back/left/right/top/3-D
  views; colour maps; background
- **Save PNG** renders the view again at screen, 2× (default) or 4× resolution (up to the GPU's largest drawing
  buffer, e.g. 7500 × 4040 px for a 1500 × 808 view), with the colour bars, device labels (moved apart, with a leader
  line, where devices sit a few cm apart) and case / time drawn at that resolution. Edges, mesh outlines and the
  cut-cell grid are screen-space lines that keep their width, and velocity arrows are filled, so neither fades out in a
  large picture. For scripted figures, `smokeview.capture(4)` in the browser console returns the PNG as a data URL
- Layers in the same unit (temperature slices, wall temperature, the temperature volume: all °C) share one colour
  range — the union of their whole-run ranges — and one colour bar, so a colour means the same value everywhere and
  in every frame; a min/max typed for slices or boundary sets the range of its whole unit group. The 3D Scene does the same
- `/smokeview?path=CASE` opens a case in that tab only; volumes larger than the *Volume detail* limit are reduced by
  block maximum (the status line says so)

### Smoke3D Data (S3D)
- Values in physical units (kg/m³, kW/m³, °C), decoded from the 8-bit `.s3d` data (see fdsreader problem 6);
  resolution is one byte step: 7.8 °C for temperature, 4.7 kW/m³ for HRRPUV with FDS defaults
- Volumetric smoke cut-plane visualization: single time, multi-time grid (shared colour range, panels sized to the
  plane), animation, line profile and point time series
- Axis selection with position control; obstructions greyed out and outlined as for Plot3D
- Customizable colormaps and value ranges
- FDS clips Smoke3D HRRPUV at `HRRPUV_MAX_SMV` (1200 kW/m³ default) and temperature at `TEMP_MAX_SMV` (2000 °C) on
  `&DUMP`; when a view reaches that cap the colour bar / plot says so, since the flat top is the cap and not the peak
- Line profile and point time series default to the middle of the domain (blank inputs) instead of 0 m, which put
  them on the domain edge and drew a flat zero line; the title gives the node actually used. A point or line inside
  an obstruction gets a clear message
- Point time series read the node nearest the point from the mesh that holds it (the mesh's own grid, not values
  interpolated onto the merged grid): 0.2 s instead of 28 s and 274 s on two large multi-mesh cases

### Particle Data (PART)
- 2D scatter plot of particle positions (XY, XZ, YZ planes)
- Colour-by-quantity support; colour bar and histogram axis carry the quantity's unit
- Histogram visualization of particle quantities

### Isosurface Data (ISOF)
- 2D projection of isosurface vertex positions
- Each `VALUE(n)` level drawn separately (own marker, legend "100 C", "300 C"); they were mixed in one cloud
- Colour data (`QUANTITY2`) when available, with its name and unit on the colour bar (it had no label, so the
  velocity colours read as temperature)

### Performance (CPU & Steps)
- CPU time per routine for each MPI rank (stacked bars; shows load imbalance)
- Time-step history vs. simulation time, including derived wall-clock time and simulated-seconds-per-wall-second
- Customizable time range and column selection; Step Size and CPU Time labelled in s; an empty time window says
  what range the data covers
- No `CHID_cpu.csv` (FDS writes it only when the run ends, or every DT_CPU): the page falls back to the time-step
  data and Render says why instead of "Select at least one column"

### High-Resolution PNG Export
- **HD PNG download** (300 DPI) of exactly the plot on screen, on every viewer: multi-time grids, profiles, time series, device comparisons, activation timelines, mass/ctrl CSV and wall profiles included (the request that drew the plot is replayed at export resolution). Light / sky-blue app theme → white print figure with dark text and darkened line colours
- **Multi-timestep separate PNGs** — one PNG per selected timestep with **shared colour scale** and embedded colorbar, packaged as a ZIP
- **Animation PNG sequences** — evenly-spaced frames as ZIP for slices, boundaries, smoke3d, and particles
- Figure style follows the app theme: dark, or light/print-friendly when the light or sky-blue theme is active
- Available from every viewer page via dedicated download buttons

### GIF Animation Export
- Animations, GIFs and PNG sequences use one colour range for all frames (the min/max over the frames shown,
  unless you set them), so a colour means the same value in every frame
- Animated GIF export for slice and boundary animations
- Configurable frame count and FPS

### General
- Dark theme optimized for fire engineering analysis
- Keyboard shortcuts on animations (Space: play/pause, ←/→: step, Home/End: first/last frame)
- Simulation caching for fast re-access
- Directory browser for simulation folder selection (case folders flagged, double-click to load)
- A parent folder can be given: a single case below it opens directly, several are listed to pick from
- Recent cases on Home; the navbar badge shows the loaded CHID and links to the Overview
- Each viewer opens with its first dataset selected; long time lists get a slider; particles and isosurfaces open on the first output time that has data
- HD exports are named after what they show (e.g. `CHID_slice0_TEMPERATURE_t5.0s_300dpi.png`)
- Errors show as non-blocking notifications (no browser pop-ups) and say what to do; a moved or deleted case is detected on Home
- Responsive sidebar + main plot layout
- 15 pages, each with its own HTML template

## fdsreader problems fixed inside the app

Found on real multi-mesh FDS cases and by checking against the raw files.
All of these affect results read with fdsreader 1.13.0 directly, e.g. in your own scripts. Every value the app
serves (slice/boundary CSVs, Plot3D volumes, device/HRR columns) was checked against an independent reader of the
raw `.sf` / `.bf` / `.q` / `.s3d` / `.csv` files on the Fire Simulation lecture example cases, small purpose-built test cases and a large multi-mesh case.

1. **Boundary patches on mesh interfaces** (`Simulation._load_boundary_data`). FDS writes the boundary patch of an
   obstruction face lying on a mesh interface into the mesh holding the gas cell, numbered as in the neighbouring
   mesh. fdsreader looks the number up in the wrong mesh: numbers past that mesh's list raise `IndexError` and the
   whole `.bf` file is dropped (`Simulation.load_errors`); numbers that exist attach the patch to an unrelated
   obstruction, where its constant ambient values can replace a real heated face. On one large multi-mesh case:
   30 of 50 `.bf` files dropped, 1415 patches on the wrong obstruction, and 16 faces that reach over 800 °C
   served as ambient (18 °C).
   The app checks every patch against the face of its obstruction and moves it to the obstruction it lies on
   (`fds_utils._install_boundary_loader_fix`); Home/Overview report how many patches were moved.
2. **Stretched meshes** (`TRNX`/`TRNZ`, e.g. meshes refined towards a narrow cavity). `Slice.to_global`,
   `Obstruction.get_global_boundary_data_arrays`, `Plot3D.to_global` and `Smoke3D.to_global` take the first cell
   size as the spacing of the whole mesh and fail. The old app then silently showed only the first mesh,
   stretched over the whole slice. `slice_to_global` / `volume_to_global` keep fdsreader's result when all meshes
   are uniform with one cell size and otherwise interpolate every mesh onto one uniform grid with the finest spacing
   (grid nodes that coincide are copied exactly; see 13 for mixed resolutions).
3. **Last row and column of every boundary face** (`Obstruction.get_global_boundary_data_arrays`). For node-based
   boundary data it trims the last node row/column of each face and then appends the trimmed array's last row as the
   "border", so the real edge values are replaced by a copy of the row before (e.g. a burner corner of 6.5 kW/m²
   read as 8.3). `_get_bndf_arr` assembles every face from its patches instead. Where an obstruction is split
   across meshes, FDS also writes the internal face between its parts (zeros); only the outer face is shown.
4. **Cell-centred slice coordinates** (`Slice.to_global(return_coordinates=True)`, `CELL_CENTERED=T`). The
   coordinates are spread from the first to the last grid node, so each value sits up to half a cell from its
   cell centre (slice CSV, line profiles, point time-series). `slice_to_global` returns the cell centres.
5. **Obstructions sharing a name** (`Simulation._load_obstructions`). fdsreader takes a name repeated within a
   mesh for hole fragments, renames the copies `NAME_from-hole-1`, `-2`, … per mesh, and then joins obstructions
   of different meshes by that renamed ID. On one large case, wall strips (each one `&OBST` line
   carved by holes) became 40 `_from-hole` obstructions, e.g. `NAME_from-hole-1` = four unrelated blocks at
   z = 0.2, 2.6, 4.8 and 7.0 m. `regroup_obstructions` builds one obstruction per `&OBST` input line (name +
   ordinal from the `.smv`; MULT copies and hole fragments stay together); a name used by several input lines
   becomes `NAME #ordinal`. 85 → 49 obstructions on that case. `Mesh.get_obstruction_mask` is patched to mask
   every piece of an obstruction in a mesh, not only the first.
6. **Smoke3D values are raw bytes** (`SubSmoke3D.data`). fdsreader returns the 0-254 codes of the `.s3d` file, not
   physical values, and leaves frames with no bytes as uninitialised memory. The app decodes them the way FDS
   (`smvv.f90`, `SMOKE3D_TO_FILE`) encoded them (`fds_utils._install_smoke3d_fix`, `set_smoke3d_scales`):
   HRRPUV = byte/254 × `HRRPUV_MINMAX`, temperature = `TEMP_MINMAX` low + byte/254 × range (FDS ≤ 6.10 truncates, so
   each byte is decoded to the middle of its step), soot = the `.s3dd` density file × `.sz` column 6 (FDS 6.10),
   or the opacity byte 254 (1 − exp(−K ρ Δx)) inverted with the `SMOKF3D` mass extinction coefficient (older FDS),
   or byte/254 × the per-frame maximum (newer FDS, `.sz` version 1). FDS ≤ 6.7.6 writes no K and picks the type
   by file number (`CHID_m_N.s3d`: 1 soot opacity, 2 HRRPUV, 3 temperature from 20 °C, 4 CO₂ 0–0.1); the soot K is
   taken from `MASS_EXTINCTION_COEFFICIENT` in the case's `.fds`, else the FDS default 8700 m²/kg. Checked: the decode equals an independent decode
   of the raw bytes on 4 cases; Smoke3D temperature equals node TEMPERATURE slices at all-gas nodes within half a
   byte step (mean bias −0.04 °C); the `.s3dd` density and the inverted opacity agree on 12 M nodes; decoded soot
   equals the SOOT DENSITY slices of `compartment_appartment_01` (FDS 6.7.9) to a median ratio of 0.99–1.02.
7. **Obstructions at the input XB, not where FDS put them.** FDS moves every obstruction face to the nearest grid
   line; `SubObstruction.extent` (and `Obstruction.bounding_box`) keep the requested XB. Off-grid obstructions were
   drawn up to half a cell from their real position and from their own boundary data (one large case: 73 of
   3168 pieces, up to 5 cm). `fds_utils.snap_obstructions_to_grid` sets each extent
   from the OBST grid indices at load; the input XB stays in `extent_input`.
8. **A starred `CHID_steps.csv` field loses the whole file.** FDS writes `**********` when a value overflows its
   field (CPU Time of long runs); `np.loadtxt` fails and `sim.steps` is empty. The app reads those fields as NaN
   (`_install_steps_fix`; `gc_3_3`: 64 rows back, 4 CPU times NaN).
9. **Boundary files read once per face.** `Patch.data` reads the whole `.bf` file to pick out one patch, so a file
   with N faces is read N times by anything touching every face (colour ranges, the Smokeview boundary layer, raw
   export): the full export of a large case took 308 s at ~1 GB/s of reads. `_install_patch_read_fix` reads each file
   once into a 1 GB LRU (`FDSVIEWER_BNDF_CACHE_MB`) and slices the patches from it, bit-identical to fdsreader:
   all patches of two large cases ~400 s → 7 s and ~1600 s → 6 s, that export 308 s → 56 s. The patch headers
   also rebuilt a numpy dtype from text per face (`_install_dtype_cache`; the second case's load 8.9 s → 1.9 s).
10. **`CHID_devc.csv` with 0 or 1 data rows loses every device.** `_load_DEVC_data` indexes `values[:, k]`, but
   `np.genfromtxt` returns 1-D for one row (a run stopped at its first output) and empty for none (a `T_END=0`
   geometry check): every `Device.data` raised and the Devices page failed. `_install_devc_fix` keeps it 2-D.
   A set-up-only run (`STOP: Set-up only`) writes no `CHID_devc.csv` at all: devices now load empty and the
   device views say the file was not written.
11. **GEOM boundary data (`.be`, terrain and `&GEOM`) keeps only frame 0.** From FDS 6.10 the `CHID_m_n.be.bnd`
   file is a single line (time of the last bound change, running min, max) that FDS rewrites, but fdsreader reads
   it as the frame list: `n_t = 1`. A WUI run with 181 fire-arrival frames (0-10800 s) came back as one frame
   labelled `t = 6060 s` holding the t = 0 values. `_install_geom_boundary_fix` takes the times from the STIME
   records in the `.be` itself (checked against a record-by-record reader: all 181 frames identical), loads the
   triangles without the data, reads a single frame from disk, and keeps one read-only copy of the full series
   instead of a new copy per `.data` call.
12. **Opening a case deleted its `CHID.pickle`.** With `ENABLE_CACHING` off, `Simulation.__new__` removes any
   pickle already in the folder, so loading a case here threw away the cache your own fdsreader scripts had
   written. `_install_keep_pickle_fix` leaves it (Reload with "clear persistent cache" still removes it).
13. **Meshes of different resolution** (`Slice.to_global`, `Plot3D/Smoke3D.to_global`). With every mesh uniform but
   of different cell sizes (12.5 mm meshes inside 25 mm room meshes) fdsreader returns only the meshes
   matching the first one's cell size: a z-slice through the house showed 4 of its 10 meshes. The app now uses
   fdsreader's result only when all meshes share one cell size, and otherwise merges them itself. For cell-centred
   slices the merge fills each cell to its faces (it left a NaN line at every mesh interface, 6.7 % of one
   slice), places the grid on the finest mesh's cell centres and takes each cell's own value (before, a 22 mm cell
   between 11 mm nodes was blended with its neighbour: 677 °C read as 535 °C). Checked: every cell of every mesh of
   the merged slices of that case equals the raw `.sf` value. On such runs the Smoke3D colour range is taken from each
   mesh's own values and the Plot3D/Smoke3D domain statistics are volume-weighted per mesh (trapezoid node weights)
   instead of merging every frame first: that case's Smoke3D statistics 33-37 s instead of over 10 minutes, means
   within 1.1 % of the merged-grid mean, maxima identical.
14. **`Mesh.get_obstruction_mask_slice` is very slow.** It builds the 3-D mask of the whole mesh for every output time
   and matches visibility times in a Python loop: masking 6 sub-slices of that case took 6 minutes.
   `_plane_mask` marks only the slice plane, with the same index ranges and HIDE/SHOW events (identical masks on the
   checked meshes, and identical visibility on all 186 hidden/shown obstructions of three test cases): 0.05 s for the same 6.

Large runs: Smoke3D and Plot3D views merge only the frames they draw (`LazyVolume`); merging a whole 14-mesh,
623-frame Smoke3D at once (4 GB float32 plus float64 temporaries) ran the PC out of memory. Passes over
every frame (point time series, domain statistics) merge a block at a time unless the whole run fits the 2 GB
cache (`FDSVIEWER_GLOBAL_CACHE_MB`), which is also bounded by size now. Runs that ended before their first slice,
boundary or device output say so instead of failing on empty arrays.

WUI / terrain runs (checked on an OBST-block terrain case and a GEOM terrain case, FDS 6.10.1 and
6.11.0): `AGL_SLICE` slices (`SLCT` in the `.smv`) are draped on the terrain heights FDS writes to `CHID_m.ter`
(terrain + AGL) in Smokeview and the 3D Scene, instead of a flat plane at the placeholder k index that sat inside
the hills; their labels say "5 m above terrain". On OBST terrain each node sits AGL above the highest block
within half a node spacing (FDS puts the slice above the top solid face of each column and averages the 4 columns
round a node), so the 30 m terrain steps no longer cut through the sheet. FIRE ARRIVAL TIME values above 9e5 s (FDS's "not reached yet",
initialised to 1e6) are shown as no data, as FDS itself treats them, rather than stretching the colour range to 1e6.

Images: pixels are centred on their grid nodes (slices, boundaries, Plot3D, Smoke3D); stretching n node values
edge to edge, as before, drew each value up to half a cell off.

fdsreader caching (`ENABLE_CACHING`) is **off** by default in the app because it writes `CHID.pickle` into every
case folder it opens; switch it on in Overview or with `FDSVIEWER_CACHE=1`.

Known fdsreader issues the app works around: `Mesh.get_obstruction_mask` ignores obstructions removed or created
during the run (the point locator uses the obstructions visible at t instead), obstruction visibility (`get_visible_times` only matches exact
event times — the app evaluates the HIDE/SHOW intervals itself), isosurface time lists that are longer than the
loaded frames, `to_pandas_dataframe` failing on some line devices, and the exporters' 32-process pool (run
in-process instead).

Wall profiles (`&PROF`): fdsreader reads the profile ID from line 2 of `CHID_prof_n.csv`, as newer FDS writes it
("ID, IOR, ..." header first). Older FDS writes the ID on line 1, so every such profile was named "Time(s)" and,
with several `&PROF`, all but one were lost (same key). `_install_profile_fix` reads line 1 when it is not that
header (checked on HeatTransfer_2_1 and on synthetic files of both layouts). The plots name the quantity from the
case's `&PROF` input (the CSV does not), and a depth between the solid's nodes is marked "(interpolated)".

## Project structure

```
FDSreader_webapp/
├── app.py                          # Flask application: pages and all API endpoints
├── fds_utils.py                    # fdsreader data access, fdsreader fixes, matplotlib rendering, HD export
├── fds_extra.py                    # Overview, 3D scene, statistics, CSV/raw export, wall profiles, extra fixes
├── smokeview.py                    # Smokeview page: manifest + binary frames (volumes, slices, faces, iso, particles)
├── requirements.txt                # Python dependencies
├── install.bat / install.sh        # One-line installers (Windows / Linux, macOS)
├── README.md
├── LICENSE
├── templates/
│   ├── base.html                   # Shared layout: navbar, themes, notifications
│   ├── index.html                  # Home: load a case, recent cases, viewer tiles
│   ├── overview.html               # Case overview, geometry layout, point locator, settings, raw export
│   ├── slice_viewer.html           # Slices (SLCF)
│   ├── boundary_viewer.html        # Boundary data (BNDF)
│   ├── device_viewer.html          # Devices (DEVC)
│   ├── hrr_viewer.html             # HRR, mass and control CSV files
│   ├── plot3d_viewer.html          # Plot3D
│   ├── smoke3d_viewer.html         # Smoke3D
│   ├── particle_viewer.html        # Particles (PART)
│   ├── isosurface_viewer.html      # Isosurfaces (ISOF)
│   ├── profile_viewer.html         # Wall profiles (PROF)
│   ├── performance_viewer.html     # CPU and time-step data
│   ├── scene.html                  # Interactive 3D scene (Plotly)
│   ├── smokeview.html              # Smokeview-style 3-D player (three.js)
│   └── guide.html                  # Help page
└── static/
    ├── css/style.css               # Dark / light / sky-blue themes
    └── js/
        ├── viewer.js               # Viewer logic, loading, notifications, download helpers
        ├── extra.js                # Overview, 3D scene, wall profiles and the extra fdsreader options
        └── smokeview.js            # Smokeview page: WebGL volume ray-marching, playback, clipping, capture
```

Folders and files listed in `.gitignore` (`venv/`, `__pycache__/`, `_removed_learn/`, `_removed_evac/`, FDS output
files) are not part of the app.

## API reference

All endpoints take and return JSON unless noted. POST bodies carry `path` (the case) or use the case loaded in the
session. Render endpoints return `{"image_b64": "data:image/png;base64,..."}` plus details.

### Case and navigation
| Endpoint | Method | Description |
|---|---|---|
| `/api/load` | POST | Load a case from a folder or file path |
| `/api/reload` | POST | Reload the case (optionally clearing fdsreader's cache) |
| `/api/browse` | GET | List folders for the folder browser |
| `/api/overview` | GET/POST | Metadata, run status, inventory, meshes, obstructions, surfaces, vents |
| `/api/geometry/layout` | POST | Top/front/side geometry views |
| `/api/locate` | POST | Mesh, cell and obstruction at a point |
| `/api/settings` | GET/POST | fdsreader settings |
| `/api/load_errors` | GET/POST | Parts of the case fdsreader skipped |
| `/api/colormaps` | GET | Available colour maps |

### Slices
| Endpoint | Method | Description |
|---|---|---|
| `/api/slices` | GET | Slice list and metadata |
| `/api/slice/render` | POST | One time |
| `/api/slice/render_multi` | POST | Multi-time grid |
| `/api/slice/animation_frames` | POST | Animation frames |
| `/api/slice/profile` | POST | Line profile |
| `/api/slice/timeseries` | POST | Point time series |
| `/api/slice/advanced` | POST | Masked frame, vectors, time statistics |

### Boundaries
| Endpoint | Method | Description |
|---|---|---|
| `/api/obstructions` | GET | Obstructions with boundary data |
| `/api/boundary/render` | POST | One time |
| `/api/boundary/render_multi` | POST | Multi-time grid |
| `/api/boundary/animation_frames` | POST | Animation frames |
| `/api/boundary/timeseries` | POST | Face-centre time series |
| `/api/boundary/point` | POST | Value vs time at a point (nearest patch) |
| `/api/boundary/stat` | POST | Statistic map (max, mean, min, std, time of max) |

### Devices, HRR and CSV files
| Endpoint | Method | Description |
|---|---|---|
| `/api/devices` | GET | Device list |
| `/api/device/render` | POST | Device time series |
| `/api/device/compare` | POST | Dual-axis comparison |
| `/api/device/stats` | POST | Statistics table |
| `/api/device/activations` | GET/POST | Activation times |
| `/api/device/activations/render` | POST | Activation timeline |
| `/api/hrr`, `/api/hrr/render` | GET, POST | HRR columns, plot |
| `/api/csvdata`, `/api/csvdata/render` | GET/POST, POST | HRR / mass / ctrl files, plot |
| `/api/profiles`, `/api/profile/render` | GET/POST, POST | Wall profiles, plot |
| `/api/cpu`, `/api/cpu/render` | GET, POST | CPU data, plot |
| `/api/steps`, `/api/steps/render` | GET, POST | Time-step data, plot |

### Plot3D, Smoke3D, particles, isosurfaces
| Endpoint | Method | Description |
|---|---|---|
| `/api/plot3d`, `/api/plot3d/render` | GET, POST | Plot3D list, cut plane |
| `/api/smoke3d`, `/api/smoke3d/render` | GET, POST | Smoke3D list, cut plane |
| `/api/smoke3d/render_multi`, `/api/smoke3d/animation_frames` | POST | Multi-time grid, animation frames |
| `/api/smoke3d/profile`, `/api/smoke3d/timeseries` | POST | Line profile, point time series |
| `/api/volume/stats` | POST | Plot3D / Smoke3D domain statistics vs time |
| `/api/particles` | GET | Particle classes |
| `/api/particle/scatter`, `/histogram`, `/tracks`, `/timeseries` | POST | Particle plots |
| `/api/isosurfaces`, `/api/isosurface/render` | GET, POST | Isosurface list, projection |

### 3D Scene and Smokeview
| Endpoint | Method | Description |
|---|---|---|
| `/api/scene/options`, `/api/scene` | GET/POST, POST | Layers available, Plotly scene |
| `/api/sv/manifest` | GET/POST | Smokeview page: everything the case offers |
| `/api/sv/smoke`, `/slice`, `/vectors`, `/boundary`, `/iso`, `/particles`, `/geom`, `/geom_mesh`, `/gslice`, `/gslice_mesh` | POST | Smokeview data for one frame (binary) |

### Downloads and export
| Endpoint | Method | Description |
|---|---|---|
| `/api/download/view` | POST | HD PNG of the plot on screen: `{route, body, dpi, theme}` replays that render request |
| `/api/download/png` | POST | Single-frame HD PNG for a data type |
| `/api/download/png/sequence` | POST | PNG sequence (ZIP) |
| `/api/download/slice/multi_pngs`, `/api/download/boundary/multi_pngs` | POST | One PNG per time, shared colour scale (ZIP) |
| `/api/download/slice/gif`, `/api/download/boundary/gif` | POST | Animated GIF |
| `/api/download/slice_csv`, `/boundary_csv`, `/devices_csv`, `/csvdata`, `/profile_csv` | POST | CSV files |
| `/api/download/triangles` | POST | Isosurface / GEOM / cut-cell triangles as OBJ, STL or PLY |
| `/api/export/raw` | POST | fdsreader raw export (ZIP of arrays + YAML) |

## Dependencies

Installed by `pip install -r requirements.txt`:

| Package | Minimum version | Used for |
|---|---|---|
| fdsreader | 1.13.0 | Reading FDS output |
| Flask | 3.0.0 | Web server |
| NumPy | 1.24.0 | Arrays |
| Matplotlib | 3.7.0 | 2-D plots and PNG export (Agg backend) |
| Pillow | 9.0.0 | GIF export, images |
| pandas | 2.0 | Device tables, CSV downloads |
| PyYAML | 6.0 | Metadata of the raw export |
| pathos | 0.3 | Imported by `fdsreader.export` |
| windows-curses | 2.3 (Windows only) | fdsreader's terminal explorer |

Loaded in the browser from the jsDelivr CDN: Bootstrap 5.3 and Bootstrap Icons, three.js 0.160 (Smokeview),
Plotly.js 2.35 (3D Scene).

Tested with Python 3.12.9, fdsreader 1.13.0, Flask 3.1, NumPy 2.5, Matplotlib 3.11, pandas 3.0 and Pillow 12.3 on
Windows 11.

## Acknowledgments

This app would not exist without the work of others:

- **fdsreader**: the Python module that reads every FDS output file here, developed at Forschungszentrum Jülich
  (IAS-7) by **Jan Vogelsang**, **Prof. Dr. Lukas Arnold** and **Tristan Hehnen**.
  Source: <https://github.com/FireDynamics/fdsreader>.
- **FDS and Smokeview**: developed by the National Institute of Standards and Technology (NIST) with the UL Research
  Institutes' Fire Safety Research Institute and international collaborators; principal developers of FDS
  **Kevin McGrattan, Simo Hostikka, Jason Floyd, Randall McDermott, Marcos Vanella, Eric Mueller, Chandan Paul**;
  principal developer of Smokeview **Glenn Forney**. The Smokeview page follows Smokeview's way of drawing smoke,
  fire, slices and boundary data, and the Smoke3D decoding follows the FDS source (`smvv.f90`).
  Source: <https://github.com/firemodels/fds>, <https://pages.nist.gov/fds-smv/>.
- **Fire Simulation lecture** (Prof. Dr. Lukas Arnold and co-authors): the
  [fdsreader tutorial](https://firedynamics.github.io/LectureFireSimulation/content/tools/03_analysis/02_fdsreader.html)
  that the app's features started from, and the example cases (McCaffrey plumes, Steckler compartment, heat
  transfer, pool fires and others) used to test it.
- **Open-source libraries**: Flask, NumPy, Matplotlib, pandas, Pillow, PyYAML, Bootstrap, three.js and Plotly.js.
- **Claude (Anthropic)**: the app was developed with the help of Claude, Anthropic's AI assistant, used through
  Claude Code for writing and refactoring code, finding and fixing bugs (including the fdsreader problems listed
  above), testing against real FDS cases and writing documentation. Design decisions, the FDS test cases and the
  checking of results against the raw FDS files were directed and reviewed by the author.

## Citing

If you use the app in published work, please cite the tools it is built on:

- J. Vogelsang, L. Arnold, T. Hehnen. *fdsreader*, Forschungszentrum Jülich. <https://github.com/FireDynamics/fdsreader>
- K. McGrattan et al. *Fire Dynamics Simulator User's Guide*,
  NIST Special Publication 1019, Sixth Edition. National Institute of Standards and Technology.

and this repository: S. P. Balabomma, *FDSReader Webapp*, <https://github.com/Balabomma/FDSreader_webapp>.

## License

The app is released under the MIT License (see `LICENSE`). fdsreader is a separate package with its own licence
(GNU GPL v3), installed from PyPI; FDS and Smokeview are NIST software, not subject to copyright in the United States.

## Author

Sai Pavan Balabomma, University of Central Lancashire (UCLan). Issues and suggestions:
<https://github.com/Balabomma/FDSreader_webapp/issues>.
