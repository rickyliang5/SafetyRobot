# SAFER Raspberry Pi 5 vision results

Measured on the robot's Raspberry Pi 5 on 2026-12-06. Both runs below use the tested branch
and its checked-in configuration. Windows results are reported separately in the
[evidence README](README.md) and are not comparable one-to-one: different hardware, input
and scan settings.

## Test settings

| Setting | Value |
|---|---|
| Branch | `robot/safetyvision-nano` |
| Commit | [`876b8773693c8c11ab7f4831f9a7ee4df72c5461`](https://github.com/rickyliang5/SafetyRobot/tree/876b8773693c8c11ab7f4831f9a7ee4df72c5461) |
| Configuration | [`Code/Server/ppe_config.json`](https://github.com/rickyliang5/SafetyRobot/blob/876b8773693c8c11ab7f4831f9a7ee4df72c5461/Code/Server/ppe_config.json), passed with `--config` (no local overrides) |
| PPE detector | SafetyVision v1 nano, `models/ppe_safetyvision_nano_640.onnx`, 640 × 640 input |
| Person detector | SH17 nano, `models/ppe_yolo8n_640.onnx`, 640 × 640 input |
| Thresholds | as committed: global confidence 0.25, NMS IoU 0.45; helmet, vest, person and explicit `NO-*` thresholds per the [setup guide](https://github.com/rickyliang5/SafetyRobot/blob/bfc2c2b25ec4add914519c458740e034f275a95b/docs/ROBOT_SAFETYVISION_TEST.md) |
| Required PPE | helmet, safety-vest |
| Temporal confirmation | 5 / 10 frames present, 8 / 10 absent, minimum 4 track hits |
| ONNX Runtime threads | 3 (`intra_op_threads`) |
| Camera | Arducam IMX519, 640 × 480 stream (sensor mode 1280 × 720), hflip + vflip |
| ONNX Runtime | 1.31.0 |
| Software | Debian 13 (trixie), kernel 6.18.50+rpt-rpi-2712, Python 3.13.5, NumPy 2.2.4, OpenCV 4.10.0, picamera2 0.3.37 |
| Hardware | Raspberry Pi 5 Model B Rev 1.1, 8 GB; **no cooler fitted** |

Local setup note: the board's hardware-settings file `params.json` is gitignored and was not
present in this checkout, so the live test would not start. It was copied from the robot's
other checkout (`Pcb_Version 2`, `Pi_Version 2`, `Connect_Version 2`). No other file was changed.

## Results

### Detector inference time

`ppe_detector.py --bench --runs 50`. Each timed call runs **both** detector passes
(SafetyVision PPE + SH17 person) on a random-noise 640 × 640 frame, after 3 warm-up runs.

| Statistic | Time (ms) |
|---|---:|
| Median (p50) | 407.8 |
| p90 | 437.4 |
| Mean | 402.1 |
| Min | 347.5 |
| Max | 445.5 |

Pi temperature: 76.3 °C before, 84.5 °C after; the soft temperature limit was active at the end
of the run (`throttled=0xf0008`).

### Live scan rate (stationary camera)

`ppe_main.py --config ppe_config.json --no-motors --no-upload --duration 60 -v`, wheels
disabled. The program's own log has no per-scan timestamps, so the run was repeated with each
output line timestamped as it was received; the rate below comes from that run
([`live_timestamped.log`](pi5-logs/live_timestamped.log)). Program and settings were identical.

| Measurement | Value |
|---|---:|
| Scans | 139 |
| Observation interval (first to last scan) | 58.62 s |
| **Live scan rate** | **2.35 scans/s** |
| Gap between scans, median / p95 | 431 ms / 460 ms |
| Per-frame time reported by the program, median / p95 / max | 430 / 458 / 529 ms |

The first run without timestamps ([`live.log`](pi5-logs/live.log)) also processed 139 frames in
its 61 s session and reported a 427 ms median per-frame time (p95 458 ms).

Pi temperature during the timestamped run: 64.2 °C → 81.8 °C (first run: 66.4 °C → 80.1 °C),
without hitting the soft limit.

### Limitations

- **No person was in view** during the live runs (`people=0` on every scan), so scans exercised
  the full detection pipeline but never the rule engine's per-person checks or temporal
  confirmation. A person in frame may lower the scan rate slightly.
- With wheels disabled the robot stays in its driving state, so **no frames were recorded
  toward PPE confirmation** (`0 counted toward confirmation`). These runs measure speed, not
  detection accuracy.
- The benchmark uses random noise as input; detector time on real camera frames is the
  per-frame time in the live run.
- No cooler was fitted. The Pi reached 82–85 °C and briefly throttled; a cooled Pi will likely
  run faster.
- No precision or recall is measured here. The optional replay comparison was not run: the
  evaluator and original clips were not available on the Pi.

## Camera-to-portal alert latency

**Not yet measured.** This needs staged trials with a person removing a helmet and then a
vest while the portal is recorded, which has to be done in person. The table will be filled in
from those trials.

| Trial | PPE item removed | Alert arrived? | Latency (first visible missing-PPE frame → portal alert) |
|---|---|---|---|
| 1 | helmet | _pending_ | _pending_ |
| 2 | safety-vest | _pending_ | _pending_ |

Missed alerts: _pending_. False alerts: _pending_.

## Supporting logs

Credentials, private addresses and home-directory paths are redacted.

- [Detector benchmark](pi5-logs/bench.log)
- [Live camera run](pi5-logs/live.log)
- [Live camera run, timestamped](pi5-logs/live_timestamped.log)

## Reproduce

From `Code/Server` on the tested commit, with `params.json` present:

~~~sh
~/ppe-venv/bin/python ppe_detector.py --bench --runs 50
~/ppe-venv/bin/python ppe_main.py --config ppe_config.json --no-motors --no-upload --duration 60 -v
~~~
