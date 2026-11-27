# DetectionX5

Offline Moroccan licence-plate reading platform. DetectionX5 locates plates with YOLOv10n (ONNX),
reads them with a grammar-constrained CRNN+CTC recogniser, fuses multiple photos of one vehicle in
probability space, attaches calibrated confidences and conformal prediction sets, and routes
uncertain reads to a human review queue whose corrections export as training data. A Vue 3 console
supports both server mode and on-device in-browser inference (ONNX Runtime Web).

<!-- BEGIN RENDER ocr-benchmark-status -->
[OCR accuracy is benchmarked on 258 street photos of vehicles, held out from every training set](#real-photos), with 219 readable plates labelled. The best recogniser, the CRNN with the constrained beam, reads 11% (6 to 16) of those plates exactly from their labelled boxes and 14% (9 to 20) of the photos end to end with the shipped detector. The detector is not independent of these photos: every camera photo behind this split also has copies in the split the detector was trained on. The confidence and the conformal sets are still calibrated on synthetic plates.
<!-- END RENDER ocr-benchmark-status -->

```bash
just setup                        # .venv (Python 3.12 via uv) + git hooks
just demo                         # start the Docker Compose stack; prints the console URL
uv run plate read samples/car.jpg # quick CLI read (EasyOCR baseline)
```

## Architecture

```mermaid
flowchart LR
  P["1–10 photos"] --> D["YOLOv10n (ONNX)"]
  D --> R["CRNN + CTC<br/>grammar-constrained beam"]
  R --> F["temperature scaling +<br/>probabilistic fusion"]
  F --> S["conformal set"]
  S -->|"single & confident"| L[(read log)]
  S -->|"uncertain"| V["review queue"]
  V -->|"export"| E["data/ocr/train"]
  E -.->|"fine-tune & recalibrate"| R
```

- **Core (`plate_reader/`):** plate grammar automaton (standard `digits-letter-region` with the six
  accepted letters `أ ب د ه و ط`, plus temporary `digits WW`), CRNN + constrained CTC beam search,
  temperature scaling, conformal sets, probabilistic multi-view fusion, synthetic generator, and
  evaluation harness.
- **Service (`services/api/`):** torch-free FastAPI API + RQ worker (ONNX Runtime), PostgreSQL
  (SQLite fallback), Redis, OpenTelemetry, Prometheus, Grafana, and optional Tempo tracing.
- **Console (`apps/dashboard/`):** Vue 3 + TypeScript UI (Read, Jobs, Review queue, Evaluation,
  Models, Methods, Browser parity) with a TypeScript/ONNX Runtime Web port verified against Python
  parity fixtures in CI.

## Quick start

Requires Python 3.12 ([uv](https://docs.astral.sh/uv/)), Node 20+, Docker, and
[just](https://github.com/casey/just). On Windows, `uv` installs CUDA 12.6 PyTorch; on Linux, CPU
PyTorch. The API and worker images are torch-free (ONNX Runtime).

**Full stack (Docker Compose):**

```bash
just demo                                    # docker compose up --build -d --wait
docker compose --profile tracing up -d       # optional: add Tempo trace store
```

| Service | Host port |
|---|---|
| Console (nginx proxying `/api`) | `5174` |
| API (`services.api.main:app`) | `8100` |
| PostgreSQL / Redis | `5433` / `6380` |
| Prometheus / Grafana | `9100` / `3100` |
| OpenTelemetry collector | `4319` (gRPC), `4320` (HTTP) |

**Local without Docker:** `just api` (SQLite under `storage/`), `just worker` (against Redis), and
`just dashboard` (Vite on `http://localhost:5174`).

## Interfaces

**HTTP API (`services/api/`):**

| Endpoint | Purpose |
|---|---|
| `POST /read` | Read 1 to 10 photos of one car (`detect=false` for pre-cropped plates) |
| `GET /reads`, `GET /reads/{id}` | Query the read log |
| `GET /review/queue`, `POST /review/{id}`, `POST /review/export` | Human review and export to `data/ocr/train` |
| `POST /jobs`, `POST /jobs/upload`, `GET /jobs`, `GET /jobs/{id}`, `GET /jobs/{id}/events` | Background folder/video jobs (RQ + IoU tracking + SSE progress) |
| `GET /results`, `GET /results/{name}`, `GET /models`, `GET /health`, `GET /metrics` | Evaluation JSONs, active model registry, health, Prometheus metrics |

**CLI (`uv run plate --help`):** `read`, `synth` (`crops|views|scenes|pseudo-real`), `eval`,
`eval-detector`, `train` (`crnn|calibrate|calibrate-fused|detector`), `export`
(`onnx|detector|fixtures|web`), `sweep`, `compare-crnn`, `registry` (`promote|list`), `data`
(`validate|init`), and `docs` (`render|check`).

**Legacy entry points:** `python cli.py samples/car.jpg`, `python gui.py`, `uvicorn api:app`, and
`plate_reader.read_images(["samples/car.jpg"])` remain as compatibility shims for the original
EasyOCR path.

## Results

### Real photos

Every published metric is generated from `results/*.json` and
[`docs/training_results.csv`](docs/training_results.csv) via `uv run plate docs render` and checked
against drift in CI (`uv run plate docs check`). Synthetic results are not real-world accuracy.

- Full real-photo benchmarks (labelled boxes, end-to-end with detector, sim-to-real gap), detector
  validation, CRNN training/calibration, augmentation sweep, and synthetic/pseudo-real baselines:
  [Model card](docs/model_card.md).
- Real benchmark provenance, grouped-bootstrap methodology, and synthetic splits:
  [Data card](docs/data_card.md) and [ADR 0013](docs/adr/0013-real-benchmark-grouped-bootstrap.md).
- Probabilistic fusion equations and multi-view calibration tables:
  [Fusion methods](docs/methods/fusion.md).

**Key limitations:** the CRNN is trained and calibrated on synthetic plates only, so calibrated
confidences and conformal sets do not carry over to real street photos until refitted on a separate
real calibration split; the detector's street-photo scores share camera scenes with its training
split; only the six standard Arabic letters (`أ ب د ه و ط`) and temporary `WW` plates are in the
grammar.

**Using your own data:** private photos stay local under `data/` (gitignored and guarded by
pre-commit). See [Insert your own data](docs/insert_your_own_data.md) and validate with
`uv run plate data validate`.

## Repository layout

```
plate_reader/      Core library (grammar, CRNN, fusion, synthetic generator, eval, training, CLI)
services/api/      FastAPI service, Alembic migrations, RQ worker, tracking, review queue
apps/dashboard/    Vue 3 console and in-browser ONNX Runtime Web implementation
models/            Detector and CRNN weights (ONNX + PyTorch) and model registry
results/           Committed evaluation, calibration, sweep, and parity JSONs
data/              Local real-data layout (files stay gitignored)
docs/              Model card, data card, fusion methods, data guide, ADRs, Grafana dashboard
tests/             Pytest + Hypothesis suite and shared Python/browser parity fixtures
docker/            Nginx, OTel collector, Prometheus, Grafana, and Tempo configs
tools/             Repository guards and stack smoke utilities
```

## Development

```bash
just check            # ruff, mypy --strict, repo guards, dashboard checks, pytest, docs & data checks
just dashboard-e2e    # Playwright smoke, accessibility, and parity checks against Compose
just demo-synthetic   # synthetic crops, small eval, Compose stack, and synthetic smoke read
```

Configuration uses `PLATE_*` environment variables ([`plate_reader/settings.py`](plate_reader/settings.py),
[`services/api/config.py`](services/api/config.py)). Architecture decisions live in
[`docs/adr/`](docs/adr/).

## Licence

Licensed under **AGPL-3.0** ([LICENSE](LICENSE)), inherited from
[YOLOv10](https://github.com/THU-MIG/yolov10) / Ultralytics. Baseline OCR uses
[EasyOCR](https://github.com/JaidedAI/EasyOCR) (Apache-2.0); bundled plate fonts under
`plate_reader/synthetic/fonts/` are SIL OFL 1.1.
