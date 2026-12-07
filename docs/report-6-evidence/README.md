# SAFER Report 6 evaluation evidence

## Local deployment

The portal runs locally on Flask and SQLite. The default port is 5050. Set the robot portal address through the PPE configuration. The repository contains the deployment files and instructions.

- [Robot and portal setup](../../README.md)
- [Robot configuration](../../Code/Server/ppe_config.json)
- [Portal entry point](../../Portal/app.py)
- [Portal dependencies](../../Portal/requirements.txt)

## Portal load test

A Windows localhost benchmark used a threaded Werkzeug server and a disposable SQLite database. Each round seeded 50 events and then measured 200 requests across authenticated gallery and statistics routes and simulated robot snapshot uploads. The measured requests per round were 100 gallery views, 60 statistics requests, and 40 JPEG uploads. Each concurrency level used a fresh database. These are short local runs with synthetic snapshots.

| Concurrent clients | Requests | Failed | Requests/s | p95 latency (ms) |
|---:|---:|---:|---:|---:|
| 1 | 200 | 0 | 57.44 | 35.53 |
| 5 | 200 | 0 | 158.64 | 51.90 |
| 10 | 200 | 0 | 172.58 | 99.32 |
| 20 | 200 | 0 | 173.82 | 253.21 |

The portal completed 800 measured requests without failures and stored all 160 measured uploads. Throughput was nearly flat between 10 and 20 concurrent clients, while p95 response time increased from 99.32 ms to 253.21 ms.

- [Results by endpoint](portal-load-results.csv)
- [Raw benchmark summary](portal-load-summary.json)
- [Reproduction script](../../evaluation/portal_load_test.py)

Run the following from the repository root in a Python environment with the portal dependencies installed.

~~~sh
python -m pip install -r Portal/requirements.txt
python evaluation/portal_load_test.py --out evaluation/results/portal-load
~~~

## Raspberry Pi 5 vision

Measured on the robot's Raspberry Pi 5 with the `robot/safetyvision-nano` branch (commit
`876b877`) and its checked-in configuration. Detector inference covers both passes
(SafetyVision PPE + SH17 person) at 640 × 640.

| Measurement | Result |
|---|---:|
| Detector inference, median (p90) | 407.8 ms (437.4 ms), n = 50 |
| Live scan rate, stationary camera | 2.35 scans/s (139 scans over 58.62 s) |
| Camera-to-portal alert latency | not yet measured |

No cooler was fitted (82–85 °C) and nobody was in view during the live run. Full settings,
limitations and logs:

- [Pi 5 vision results](pi5-vision-results.md)
- [Tested configuration](https://github.com/rickyliang5/SafetyRobot/blob/876b8773693c8c11ab7f4831f9a7ee4df72c5461/Code/Server/ppe_config.json)
- [Pi setup guide](https://github.com/rickyliang5/SafetyRobot/blob/bfc2c2b25ec4add914519c458740e034f275a95b/docs/ROBOT_SAFETYVISION_TEST.md)

## Desktop vision replay

The Windows CPU replay covered 25 unique videos over approximately 447.5 seconds. SAFER decoded 13,663 frames and processed 2,754 at 4.60 vision FPS, excluding decoding and input resizing. It emitted 11 alerts. Manual review supported five alerts, contradicted four and left two unresolved. This run measures vision throughput and emitted alerts. Recall requires separately labeled evidence.

- [Per-video replay statistics](vision-replay-per-clip.csv)
