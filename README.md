# Smart Material Segregation using Vision-Language Classification and Robotic Guidance

Industry-style prototype for T.Y. B.Sc. Artificial Intelligence – Semester V.

## Architecture
Camera/upload → validation → CLIP vision-language classification → confidence gate → target bin → software actuator simulation → SQLite event log → operational dashboard → evaluation.

## Current environment note
The development environment used to scaffold this repository has Python 3.13.5, CPU PyTorch 2.10.0, torchvision 0.25.0, OpenCV 4.13.0 and FastAPI 0.128.2. Transformers, MLflow and Gymnasium were not preinstalled and could not be downloaded because the package index was unreachable. The code therefore does not pretend that CLIP inference has been executed here.

## Run
1. Create venv: `python -m venv .venv`
2. Activate it.
3. `pip install -r requirements.txt`
4. Ensure Hugging Face model access/cache for `openai/clip-vit-base-patch32`.
5. Copy `.env.example` to `.env`.
6. `uvicorn app.main:app --reload`
7. Open `http://127.0.0.1:8000` and `/docs`.

## Simulation without model
`python scripts/system_check.py` and API `POST /simulate/sort` work without CLIP weights.

## Dataset
Place licensed images under `data/raw/{plastic,paper,cardboard,metal,glass}/`. Run `python scripts/prepare_dataset.py`. The script validates images, removes exact duplicates by SHA-256, and creates deterministic 70/15/15 manifests with seed 42.

## Evaluation
- `python scripts/check_leakage.py`
- `python scripts/train_baseline.py`
- `python scripts/run_evaluation.py`
- `python scripts/run_ablation.py`
- `python scripts/run_simulation_experiment.py`

Numerical results must only be reported from actual runs.

## MLOps and CI
Use `python scripts/log_results_mlflow.py --run-name <name> --metric macro_f1=... --metric accuracy=...` only with measured values. GitHub Actions runs the test suite. The simulation uses a custom state-machine implementation; Gymnasium is optional because the project requirement permits a custom simulation environment.
