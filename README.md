# Delta Force AI — YOLO detection, labelling, training & aim assist

A complete toolkit around a YOLOv8 detector for *Delta Force* gameplay: extract frames from
recordings, label them in-app, build a dataset, train, export to TensorRT/ONNX, and run a
PID-driven aim assist with a live preview. Ships as a GUI app and as a one-folder Windows `.exe`.

> Educational / research use. Use at your own risk; the original author accepts no liability for
> account bans. Respect the game's terms of service.

Built on [advent259141/YOLO_DeltaForce](https://github.com/advent259141/YOLO_DeltaForce), which
provided the original detection, capture and PID aim-assist approach. Licensed under
[AGPL-3.0](LICENSE) — see [License](#license) for why, and [NOTICE](NOTICE) for third-party terms.

---

## What was broken (and is now fixed)

Every item below was reproduced on the machine this was built on (RTX 5060 Ti, 1920×1080,
Python 3.11, ultralytics 8.4.224).

| # | Problem | Cause | Fix |
|---|---------|-------|-----|
| 1 | Capture box sat off-centre | `SCREEN_WIDTH/HEIGHT` hardcoded to 2560×1440 on a 1920×1080 desktop, so the grab region started at (960, 400) instead of (640, 220) | Region is computed from the live monitor every start; per-monitor DPI awareness |
| 2 | Startup crash `ModuleNotFoundError: No module named 'tensorrt'` | `MODEL_PATH` pointed at a `.engine` file | Backend auto-negotiation: engine → onnx → pt, with graceful fallback |
| 3 | Shipped `.engine` files unusable | TensorRT engines are locked to the TRT version **and** GPU that built them (`AttributeError: 'NoneType' object has no attribute 'create_execution_context'`) | Detector detects this and falls back; Export tab rebuilds engines locally |
| 4 | Crosshair stalled short of the target | `move_mouse(int(x), int(y))` truncated every sub-pixel correction — with Kp=0.6 a 1 px error became 0 | `ResidualMouse` carries the fractional remainder into the next frame |
| 5 | Mouse yanked across the screen on first lock | Derivative term computed `(error - 0) / dt` on the first frame, producing a spike clamped to max step | First frame after reset starts with a zero derivative |
| 6 | `PID_KI` did nothing | Integral term was never applied in the output | Full PID with anti-windup and output clamping |
| 7 | Inconsistent aim between sessions | Windows "Enhance pointer precision" curve was ignored (it is **on** on this machine: thresholds 6/10, speed 10/20) | `PointerAcceleration` reads `SPI_GETMOUSE`/`SPI_GETMOUSESPEED` and inverts the curve |
| 8 | Possible stale/undefined `cy` | `cy` was only assigned for `cls` 0/1; any other class reused the previous box's value | Aim point computed per detection, class-agnostic |
| 9 | Chinese video filenames silently broke training | `cv2.VideoCapture` cannot open non-ASCII paths on Windows; ultralytics reads images with `cv2.imread`, so non-ASCII **frame** names are skipped too | ASCII temp copy for videos; ASCII-only frame stems |
| 10 | Stale images kept training after re-split | `split_data.py` copied into existing folders and never cleaned them | `train/` and `val/` are rebuilt from scratch |
| 11 | Runs were not comparable | `random.shuffle` without a seed | Seeded split, recorded in the log |
| 12 | Model never saw a negative example | Empty label files were always dropped | Backgrounds are optional and included by default |
| 13 | Aim loop could not be stopped | Only `VK_END`, and only when the window had focus | Configurable global panic key checked inside the loop |
| 14 | `mss.mss()` / `half=` deprecation noise | mss 10 renamed the class; ultralytics 8.4 replaced `half` with `quantize` | Uses `mss.MSS()`; picks `quantize` or `half` per installed version |
| 15 | Every tweak meant editing source | All config was module-level constants | `config.json` + GUI, with CLI overrides |
| 16 | Training crashed inside the packaged exe | A `console=False` build has `sys.stdout is None`; ultralytics' tqdm calls `self.file.write` and raised `AttributeError: 'NoneType' object has no attribute 'write'` | `ensure_std_streams()` redirects stdout/stderr to `logs/runtime.log` when there is no console |
| 17 | Worker results could be lost in a windowed child | The parent only read the result from stdout | The worker also mirrors it to a result file, and the runner falls back to that file |

---

## Frame rate

The loop used to sit at 40–80 FPS with the GPU mostly idle. It was never the model: **screen
capture was the bottleneck.** Measured on the machine this was built on (RTX 5060 Ti, 1920×1080,
640×640 grab, YOLOv8n TensorRT fp16):

| Stage | Before | After | What changed |
|-------|--------|-------|--------------|
| Screen grab | 14.8 ms | 0.8 ms | `mss`/GDI → `dxcam`/DXGI desktop duplication |
| Inference call | 5.0 ms | 2.8 ms | dropped 6 CUDA syncs per frame; one device→host copy |
| **Loop** | **~50 FPS ceiling** | **182–191 FPS** | capture no longer serialises with inference |

Three separate causes, all of them stall rather than work:

1. **GDI capture.** `mss` costs ~14.8 ms for a 640×640 region, and the loop was strictly serial,
   so `capture + infer` put a hard ceiling of ~50 FPS on everything. DXGI duplication delivers
   the same region in ~0.8 ms and keeps its own capture thread, so the grab overlaps with
   inference instead of preceding it.
2. **Ultralytics synchronises the GPU six times per frame.** `predict()` wraps preprocess,
   inference and postprocess in `Profile()`, and `Profile.time()` calls
   `torch.cuda.synchronize()` on both enter *and* exit. That is ~1.4 ms of pure stall per frame,
   and it defeats exactly the pipelining that keeps the GPU busy. `dfa/detector.py` disables the
   synchronisation, since the timings are only used for ultralytics' own "speed" log line.
3. **Three device→host copies per frame.** Reading `boxes.xyxy`, `boxes.conf` and `boxes.cls`
   separately issued three syncs; they now come from a single `boxes.data.cpu()`.

For scale: of the original 5.4 ms inference call, only about 1.4 ms was actual GPU work. That
is why the GPU looked idle — the CPU was busy synchronising with it.

If the loop is still slower than you expect, check the **Capture** chip on the Run tab. A
`mss` reading means DXGI duplication failed to open (exclusive fullscreen, a remote session, or
an older driver) and you are on the slow path; the Settings tab lets you force either backend.

`python tools/bench_loop.py` reproduces these numbers, and
`python tools/profile_pipeline.py` breaks the stages down individually.

## Smooth aiming

A detector is never exact. Box corners wander a couple of pixels between frames
even on a motionless target, and boxes drop out for a frame or two. Steering at
the newest box passes all of that to the cursor, and the PID's derivative term
then *differentiates the noise*, which makes it much worse than it looks:
simulating the real selector + PID loop with 2 px of box noise produces **17 px
of crosshair shake**.

`dfa/tracking.py` therefore treats each box as a *measurement* rather than the
truth, and tracks the target's position and velocity with a steady-state Kalman
(alpha-beta) filter:

```
predicted = position + velocity * dt
residual  = measurement - predicted
position  = predicted + alpha * residual
velocity += (beta / dt) * residual        with beta = alpha^2 / (2 - alpha)
```

A constant-velocity model matters for two reasons. It averages the noise away,
and it *predicts* - so a strafing enemy is tracked with no steady-state lag,
which a plain exponential average cannot do (it always trails by about its own
time constant). A dropped detection becomes a predict step with no update, so a
one-frame flicker no longer stops the aim.

Measured with `python tools/selftest_tracking.py` at 180 Hz, 2 px of box noise:

| Smooth strength | Box jitter removed | Lag on a 300 px/s strafe | Trail after a hard reversal |
|---|---|---|---|
| 0.0 (twitchy) | 29% | ~0 px | 3.7 px |
| 0.6 (default) | 64% | ~0 px | 9.9 px |
| 1.0 (very smooth) | 81% | ~0 px | 33.7 px |

Closed loop, through the real selector and PID: **17.0 px of shake → 0.85 px**,
and the settled offset from the target drops from 13.8 px to 0.57 px.

The remaining cost is honest and unavoidable: a constant-velocity model cannot
anticipate acceleration, so a hard direction change is followed late. That is
what *Smooth strength* trades. *Lead (ms)* adds deliberate anticipation on top
(useful against a target that keeps strafing one way, at the risk of
overshooting when it turns); *Coast (ms)* is how long a prediction is kept alive
after the detections stop, so brief flickers do not stutter the aim.

## Install

```powershell
pip install -r requirements.txt
```

Trained weights are **not** in this repository (they are ~150 MB and an `.engine` only works on
the GPU that built it). Train your own with the **Train** tab, or drop a `.pt` into
`runs/detect/<run>/weights/`. `yolov8n.pt` — the pretrained COCO starting point — is included.

`requirements.txt` pulls in both capture backends: `dxcam` (DXGI desktop duplication, the fast
path) and `mss` (GDI, the fallback). The app negotiates between them at startup; see
[Frame rate](#frame-rate) for why that matters.

TensorRT is optional but recommended. Pick the wheel that matches your driver:

```powershell
pip install tensorrt==10.16.1.11
```

## Run the GUI

```powershell
python run_gui.py
```

Six tabs:

- **Run** — live aim assist. Model/backend picker, trigger key + mode, panic key, PID and FOV
  tuning, dry-run toggle, and a preview showing exactly what the model sees (boxes, FOV ring,
  crosshair, lock line). Start with *Dry run* checked to verify detection without moving the mouse.
  Three trigger modes: **Hold** aims only while the key is down, **Toggle** latches on one press,
  and **Latch** is the one-click mode — one right-click engages the assist and it keeps aiming
  until you click again. Combined with *Keep lock* (on by default) that is the "click once, then
  ride the body" behaviour: the assist holds the enemy it acquired and tracks its head every frame.
  *Keep lock on the acquired body* is on by default: the crosshair stays on the enemy it already
  has instead of re-picking the nearest box each frame, so it no longer flicks between two
  overlapping targets. The lock is held on the **body** and the head is aimed at relative to it:
  where the head sits on that body is learned and reused on frames where the detector misses the
  head box, so the aim point no longer jumps between head and chest. *Smooth aim* is also on by
  default — see [Smooth aiming](#smooth-aiming) for why the crosshair stops shaking.
- **Label** — built-in box editor. Drag to draw, right-click to delete, `1`–`9` pick a class,
  `A`/`D` or arrows move between frames, `Ctrl+S` saves. *Auto-label* pre-fills boxes from the
  current model so you only correct mistakes.
- **Dataset** — extract frames from videos (interval, full frame or centre-square crop, per-video
  cap), then build a seeded train/val split and `data.yaml`.
- **Train** — epochs, batch, image size, device, augmentation, AMP. Live progress from
  `results.csv` and a streaming log. Runs in a child process so the UI never freezes.
- **Export** — `.pt` → TensorRT engine or ONNX, with a benchmark button (median ms / FPS).
- **Settings** — monitor selection, capture size and offset, class names, environment report.

| Run | Label |
|-----|-------|
| ![Run tab](docs/screenshots/run.png) | ![Label tab](docs/screenshots/label.png) |

| Dataset | Train |
|---------|-------|
| ![Dataset tab](docs/screenshots/dataset.png) | ![Train tab](docs/screenshots/train.png) |

| Export | Settings |
|--------|----------|
| ![Export tab](docs/screenshots/export.png) | ![Settings tab](docs/screenshots/settings.png) |

Regenerate with `python tools/make_screenshots.py` after rendering the tabs via
`python tools/render_tabs.py`.

## Command line

```powershell
python main.py --dry-run --preview          # aim assist, no mouse movement
python main.py --key shift --fov 240        # override settings for one run
python video.py --interval 0.5              # video -> frames
python split_data.py --ratio 0.85           # frames -> dataset
python train.py --epochs 150 --batch 24     # train
python export.py                            # .pt -> .onnx
python convert_trt.py --benchmark           # .pt -> .engine, then benchmark
```

All CLI tools read and honour `config.json`, so GUI and CLI stay in sync.

## Build the .exe

```powershell
powershell -ExecutionPolicy Bypass -File build_exe.ps1
```

Produces `dist/DeltaForceAI/DeltaForceAI.exe` (one-folder build). Copy the whole folder — the
exe alone will not run. `config.json`, `runs/`, `video/`, `battle_images/` and `my_yolo_dataset/`
are created next to the exe on first launch, so the folder is portable.

Expect roughly **7.4 GB**, almost all of it unavoidable: `torch` ships ~4.1 GB of CUDA 12.8
libraries (`torch_cuda.dll`, cuBLAS, cuDNN, cuSPARSE…) and `tensorrt` adds ~2.2 GB. Dropping
TensorRT from `app.spec` takes it to about 5.2 GB, at the cost of the fastest backend. The first
launch takes 5–8 s while torch warms up.

### Verify a build

```powershell
dist\DeltaForceAI\DeltaForceAI.exe --selftest frozen_test --train
python tools\verify_frozen_worker.py
```

The first renders every tab to PNG, loads the model, benchmarks it, and (with `--train`) runs one
epoch through the child-process path; results land in `frozen_test\selftest.json`. The second runs
a training job through the exe exactly like the Train tab does. Both must report `ok: true` /
`PASS`.

---

## Suggested workflow

1. Record gameplay → drop `.mp4`/`.mkv` into `video/`.
2. **Dataset** tab → *Extract frames* (1 frame/s is a good start; use centre-square crop so
   training frames match the 640×640 capture window).
3. **Label** tab → open `battle_images/`, auto-label, then fix boxes by hand.
4. **Dataset** tab → *Build dataset* (90/10 split, backgrounds on).
5. **Train** tab → start from `yolov8n.pt`, batch 16–24 at 640 on 16 GB, 100+ epochs.
6. **Export** tab → export the best weights to TensorRT, benchmark it.
7. **Run** tab → select the exported model, dry-run once, then go live.

## Tuning the aim

- `Kp` (0.4–0.8) is how hard it pulls. Too high and it overshoots and oscillates.
- `Kd` (0.002–0.01) damps the pull. Too high and it feels sticky/jittery.
- `Ki` is usually best left at 0; it only helps with a persistent steady-state offset.
- `Max step` caps pixels per frame — lower it for a more human-looking glide.
- `Deadzone` stops micro-corrections once you are on target.
- `Mouse scale` is your DPI/sensitivity match. Tune it before anything else.
- Leave *Compensate pointer acceleration* on unless you have turned Windows pointer precision off.
- `Stickiness` is how far a body may move between frames and still count as the same target;
  `Lock memory` is how long the assist holds fire after the target disappears instead of
  snapping to whoever is nearby. Both only matter while *Keep lock* is on.
- With *Keep lock* on, the assist tracks the **body** it acquired and aims at that body's head.
  Turn it off if you would rather it always take whatever is nearest the crosshair.
- *Smooth strength* is the main jitter knob: raise it until the crosshair stops shaking, then
  back off if the aim feels slow to catch a target that changes direction. 0.6 is the default.
- *Lead* is for targets that keep strafing one way; leave it at 0 unless you are overshooting
  and want anticipation, because it will overshoot when they turn.

## Layout

```
dfa/            core library
  capture.py    monitor-aware grab, DXGI fast path + GDI fallback
  detector.py   backend negotiation + inference
  aim.py        PID, residual mouse, target lock and selection
  tracking.py   Kalman aim tracker: smoothing, velocity, dropout coasting
  input.py      SendInput, pointer-accel inversion, keys
  loop.py       threaded aim loop
  dataset.py    video extraction + split
  labels.py     YOLO label IO, auto-label
  trainer.py    training orchestration
  runner.py     subprocess job runner
  exporter.py   ONNX / TensorRT export
gui/            PySide6 interface
tools/          icon generation, tab screenshots, live test
  bench_loop.py     end-to-end loop FPS, per capture backend
  profile_pipeline.py  stage-by-stage timing breakdown
  selftest_aim.py   lock/latch logic checks, no game required
  selftest_tracking.py  jitter/lag measurements for the aim tracker
```

## Notes and limits

- An `.engine` file is only valid on the GPU + TensorRT version that produced it. Rebuild it on
  each machine — the app does this automatically when the engine fails to load.
- Training and the aim loop both want the GPU. Stop the aim loop before training.
- The detector is only as good as the labels. Small, consistent boxes on heads and bodies matter
  more than epochs.

## License

[GNU Affero General Public License v3.0](LICENSE) — Copyright (C) 2026 kl-charizard.

AGPL-3.0 is not an arbitrary pick here. This project calls [Ultralytics
YOLOv8](https://github.com/ultralytics/ultralytics), which is itself AGPL-3.0, and ships it inside
the packaged `.exe`. Distributing that build means distributing Ultralytics code, so the whole
combined work has to carry the same license and the same source-availability obligation. Since
AGPL is copyleft, section 13 also entitles anyone interacting with the app over a network to its
source.

The packaged build is covered: the source is this repository, and the [NOTICE](NOTICE) file is
included with it.

**A note on the upstream project.** [YOLO_DeltaForce](https://github.com/advent259141/YOLO_DeltaForce)
has no license file, which by default means all rights reserved, and its README asks for
educational, non-commercial use. It is credited as the origin of the approach rather than
relicensed here — if you intend to build on the upstream code itself rather than on this project,
ask its author for terms first.

If you need a permissive license, the blocker is Ultralytics, not this project: Ultralytics sells a
commercial license that would let you relicense the combination.
