# RetinaGrade research workspace

A local web interface for the supplied diabetic-retinopathy grading study, with its PyTorch research pipeline preserved in `src/`.

## What is included

- A responsive dashboard describing the five project grades, the EfficientNet-B3 baseline, and the Parallel CBAM variant.
- A responsive PNG/JPEG upload interface that posts to the included local API and renders the predicted grade, confidence, class probabilities, original image, and Grad-CAM overlay.
- `api.py`: a FastAPI service that loads your trained CBAM checkpoint and applies the project's preprocessing and Grad-CAM implementation.
- The study's preprocessing, dataset, model, training, evaluation, loss, and Grad-CAM modules in `src/`.
- The original training notebook in `notebooks/` and detailed research notes in `PROJECT_README.md`.

## Run the dashboard and API

Serve the project folder over HTTP so the browser sends a predictable CORS origin:

```powershell
python -m http.server 5500
```

Open `http://127.0.0.1:5500`. The frontend expects your model API at `http://127.0.0.1:8000/api/predict`. See [INTEGRATION.md](INTEGRATION.md) for the request/response contract, checkpoint loading notes, preprocessing, Grad-CAM output, and CORS setup. Change `API_BASE_URL` in `app.js` if your backend uses a different address.

## Train the research model

Use Python 3.10+ and install the project requirements in a virtual environment:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Place a dataset under `data/raw/` following `PROJECT_README.md`. For APTOS, for example:

```powershell
python -m src.train --dataset-name aptos --images-dir data/raw/aptos/train_images --labels-csv data/raw/aptos/train.csv --image-id-column id_code --label-column diagnosis --model baseline
```

The trained checkpoint is saved under `outputs/aptos/baseline/best_model.pt`. A second run with `--model cbam` trains the attention variant. Training uses a GPU when PyTorch can access one; EfficientNet-B3 training on CPU may be very slow.

Set `DR_CHECKPOINT` to your trained `.pt` file and start `uvicorn api:app` as described in `INTEGRATION.md`. The dashboard does not simulate predictions. This project is a research prototype and is not for clinical use.
