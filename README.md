# MotionTrack v1.0.0

MotionTrack is a scientific desktop application for estimating the motion of a
single selected object in video. It builds an object trajectory and reports
displacement, speed, direction, tracking coverage, and per-frame measurements.

**Academic context:** Project 1 — single-object motion estimation in computer vision. **Author:** Outhmane BELGASIM. **Application language:** French.

**Tested locally:** Fedora/Linux, Python 3.14.8. Windows CI is configured but
has not yet completed, so Windows compatibility is not claimed as validated.

## Features

- Import a video, inspect its metadata and first frame, and select an object ROI.
- Compare pyramidal Lucas–Kanade tracking with dense Farnebäck optical flow;
  Shi–Tomasi detects the sparse features used by Lucas–Kanade.
- View motion overlays, trajectories, positions, speed in px/s, direction,
  cumulative distance, tracking coverage, and measurement tables.
- Run six deterministic laboratory scenarios (E01–E06), with repeated-seed
  summaries and ground-truth evaluation for rigid objects.
- Keep deformable-object results qualitative; unavailable measurements remain
  explicitly unavailable.
- Export CSV, JSON, PNG figures, and annotated video. Detailed laboratory
  exports are optional.
- Use a dark PySide6 workspace with locally stored Lucide SVG icons and
  cooperative task cancellation.

## Screenshots

These are actual Qt offscreen captures of the application. They do not
constitute native desktop validation.

![MotionTrack home page](docs/screenshots/accueil.png)

![Video analysis page](docs/screenshots/analyse-video.png)

![Scientific laboratory page](docs/screenshots/laboratoire.png)

![Results page at 1280 by 720](docs/screenshots/resultats-1280x720.png)

![Results page at 1920 by 1080](docs/screenshots/resultats-1920x1080.png)

## Technology stack

- Python 3.14
- OpenCV and NumPy for video and optical-flow processing
- Matplotlib for scientific plots and figure export
- PySide6 and Qt for the desktop interface and worker threads
- pytest and Ruff for automated validation and linting

## Architecture

### 1. System overview

```mermaid
flowchart LR
    User[Researcher] --> GUI[PySide6 desktop application]
    User --> CLI[main.py command line]
    GUI --> Worker[TaskWorker QThread]
    Worker --> Pipeline[core video pipeline]
    Worker --> Lab[scientific experiment runner]
    Worker --> Export[analysis exports]
    CLI --> Pipeline
    CLI --> Lab
    Pipeline --> Video[VideoReader and frame validation]
    Pipeline --> Flow[optical-flow algorithms]
    Pipeline --> Motion[trajectory and kinematic measurements]
    Lab --> Generator[synthetic video and ground truth]
    Lab --> Evaluation[aligned evaluation and aggregation]
    Pipeline --> Results[measurements and figures]
    Lab --> Results
    Export --> Results
```

### 2. Computer-vision processing pipeline

Each method maintains its own tracking state. Frames are decoded
incrementally, and both methods receive the same initial ROI and source frames.

```mermaid
flowchart LR
    V[Input video] --> R[Incremental VideoReader]
    R --> F[Consecutive frame pair]
    F --> P[Grayscale conversion and selected ROI]
    P --> LK1[Shi-Tomasi feature detection]
    LK1 --> LK2[Pyramidal Lucas-Kanade sparse flow]
    LK2 --> LK3[Robust translation estimate]
    P --> FB1[Farneback dense flow]
    FB1 --> FB2[Select valid vectors in tracked ROI]
    FB2 --> FB3[Robust translation estimate]
    LK3 --> LKS[Independent LK position and tracking state]
    FB3 --> FBS[Independent Farneback position and tracking state]
    LKS --> M[Per-frame motion measurements]
    FBS --> M
    M --> K[Trajectory, speed, direction, distance, coverage]
    K --> O[Overlays, plots, tables and optional exports]
```

### 3. Scientific experiments

```mermaid
flowchart LR
    S[Seed and E01-E06 scenario] --> G[Synthetic generator]
    G --> V[Video, ROI and rendered positions]
    V --> A1[Lucas-Kanade analysis]
    V --> A2[Farneback analysis]
    V --> GT[Rigid ground truth, when defined]
    A1 --> E[Frame-aligned evaluation]
    A2 --> E
    GT --> E
    E --> R[Per-run metrics and tracking coverage]
    R --> AG[Repeated-seed mean, sample SD and valid-run counts]
    AG --> C[CSV tables and representative comparison figures]
    G -. deformable E04 has no rigid ground truth .-> Q[Qualitative field observation only]
```

### 4. Desktop threading

```mermaid
flowchart LR
    U[User action] --> GUI[GUI thread: widgets and interactive Qt plot canvas]
    GUI -->|start task| W[TaskWorker on QThread]
    W --> T[Video analysis, experiments or exports]
    T -->|progress / completed / failed signals| GUI
    GUI -->|cancel action| E[Cooperative cancellation Event]
    E --> W
    T -->|optional detailed artifacts| X[Agg figures, CSV, JSON and annotated video]
    X -->|result signal| GUI
```

`TaskWorker` performs long-running work outside the GUI thread and emits Qt
signals for progress and completion. The GUI owns its interactive Matplotlib
canvas; background figure rendering uses Agg with a shared rendering lock.
Cancellation is cooperative. Full experiment artifacts are generated only
when explicitly requested.

## Simplified project structure

```text
main.py                  CLI entry point and desktop launcher
config.py                Shared algorithm and application settings
core/                    Video reader, optical flow, motion analysis, pipeline
experiments/             Synthetic generator and scientific evaluation
visualization/           Overlays, Matplotlib plots and exports
gui/                     PySide6 pages, reusable widgets and QThread worker
assets/icons/            Local Lucide SVG icons and license
tests/                   Unit, integration and offscreen GUI tests
docs/                    French methodology, results, validation and demo
data/                    Input locations; personal videos are Git-ignored
outputs/                 Generated metrics, figures and videos
.github/workflows/       Linux and Windows GitHub Actions CI
```

## Installation

The lock file was resolved and verified with Python 3.14.8 on Linux. Windows
uses the same pinned package versions; its automated CI result is pending.

### Fedora / Linux

```bash
python3.14 -m venv .venv
.venv/bin/python -m pip install -r requirements-lock.txt
.venv/bin/python main.py --version
```

### Windows PowerShell

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\.venv\Scripts\python.exe main.py --version
```

The pinned dependencies include the desktop and test requirements. Use Python
3.14 on both platforms; the Windows matrix job is the pending compatibility
check.

## Launch and usage

Start the desktop application:

```bash
.venv/bin/python main.py --gui
```

```powershell
.\.venv\Scripts\python.exe main.py --gui
```

The GUI workflow is: import a video, inspect its metadata and first frame,
select an ROI, choose Lucas–Kanade, Farnebäck, or both, then inspect the motion
field, trajectory, speed, direction, coverage, and results. The **Laboratoire
scientifique** page runs E01–E06 and supports cooperative cancellation.

The following CLI examples use new output directories because MotionTrack
protects existing results from accidental overwrite. Paths use forward slashes
in both shells; Python's `pathlib` accepts them on Windows.

Generate the reference video and ground truth, analyze both methods, then run
the three-seed laboratory campaign:

```bash
.venv/bin/python main.py --experiment reference --seed 17 --headless --output-dir outputs/metrics/demo-source
.venv/bin/python main.py --video outputs/metrics/demo-source/E01_reference/reference/video.avi --roi 40 40 48 48 --algorithm both --full-analysis --headless --export-all --output-dir outputs/metrics/demo-analysis
.venv/bin/python main.py --experiment all --seeds 17 42 123 --headless --output-dir outputs/metrics/demo-multiseed
```

PowerShell equivalents:

```powershell
.\.venv\Scripts\python.exe main.py --experiment reference --seed 17 --headless --output-dir outputs/metrics/demo-source
.\.venv\Scripts\python.exe main.py --video outputs/metrics/demo-source/E01_reference/reference/video.avi --roi 40 40 48 48 --algorithm both --full-analysis --headless --export-all --output-dir outputs/metrics/demo-analysis
.\.venv\Scripts\python.exe main.py --experiment all --seeds 17 42 123 --headless --output-dir outputs/metrics/demo-multiseed
```

Use `--algorithm lucas-kanade` or `--algorithm farneback` to run one method.
Full CLI analysis and exports are explicit; the GUI presents interactive
results before optional export. See the French [demonstration guide](docs/demo.md)
for the step-by-step GUI workflow.

## Measured multi-seed results

These are actual synthetic E01 measurements for seeds **17, 42, and 123**.
Values are mean ± sample standard deviation across three runs. The coverage
denominator is 21 expected intervals. Runtime includes decoding and analysis;
it is environment-dependent.

| Method | Mean position error (px) | Position RMSE (px) | Global EPE (px) | Speed MAE (px/s) | Final position error (px) | Coverage | Processing time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Lucas–Kanade | 0.00284 ± 0.00047 | 0.00310 ± 0.00049 | 0.00362 ± 0.00072 | 0.04088 ± 0.01386 | 0.00189 ± 0.00123 | 21/21 | 0.01365 ± 0.00314 |
| Farnebäck | 0.00512 ± 0.00106 | 0.00579 ± 0.00114 | 0.00626 ± 0.00085 | 0.08946 ± 0.01029 | 0.00547 ± 0.00391 | 21/21 | 0.07147 ± 0.00139 |

At 40 px/image, Farnebäck had **0/21** valid intervals and its EPE is
unavailable. Under the strong E03 illumination offset, both methods had 0/21.
Missing results are not reported as zero. These observations apply only to the
tested synthetic conditions and do not establish general algorithm superiority.
See the complete French [experimental report](docs/experiments.md) and
[raw and aggregate CSV tables](docs/seeded_summary.csv).

## Automated tests and CI

Run the full test suite, lint, and dependency check locally:

```bash
QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest -v
.venv/bin/python -m ruff check .
.venv/bin/python -m pip check
git diff --check
```

On Windows PowerShell:

```powershell
$env:QT_QPA_PLATFORM = "offscreen"
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m pip check
git diff --check
```

The latest local regression run passed **99 tests**. GitHub Actions runs the
same dependency installation, `pip check`, offscreen pytest suite, and Ruff
check on `ubuntu-latest` and `windows-latest` using Python 3.14. Windows
compatibility remains unverified until that matrix job succeeds.

## Limitations

- `data/real/` contains no real video, so real-scene validation is pending.
- No spatial calibration is provided; positions are in pixels and speeds in
  pixels per second. Accuracy is reported only where ground truth exists.
- Video writing depends on codecs available in the OpenCV build. Synthetic
  generation requires MJPG; annotated export also tries XVID as a fallback.
- The global tracker estimates one object's translation. Deformable objects
  receive qualitative field observations only.
- The saved GUI screenshots are Qt offscreen captures. Native desktop review is
  pending.
- Synthetic conclusions depend on the rendered texture, scenario parameters,
  compression, and tested seeds.

## Author and license

Created by **Outhmane BELGASIM** for Project 1 — single-object motion estimation
in computer vision. The application is distributed under the [MIT License](LICENSE).
Local Lucide icons are provided under the [ISC license](assets/icons/LICENSE).
