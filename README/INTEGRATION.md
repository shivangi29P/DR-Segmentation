# Connect your trained model

This repository now includes `api.py`, a local FastAPI service that loads the project's CBAM checkpoint, applies the matching preprocessing, predicts a grade, and generates the Grad-CAM overlay. It expects the checkpoint format written by `src.train` (`model_state`, `model_variant`, and `config`).

The dashboard sends a selected image to `POST http://127.0.0.1:8000/api/predict`. Change `API_BASE_URL` near the top of `app.js` if your service listens elsewhere. The request is `multipart/form-data` with one field named `image`; accepted frontend file types are PNG and JPEG. Do not set the multipart `Content-Type` header in browser code: `fetch` adds the boundary automatically.

## Response contract

Return JSON with these fields:

```json
{
  "grade": 2,
  "class_name": "Moderate",
  "confidence": 0.82,
  "probabilities": [0.03, 0.06, 0.82, 0.07, 0.02],
  "heatmap_data_url": "data:image/png;base64,..."
}
```

`grade` is an integer from 0 to 4. `class_name` is the corresponding project label (`No DR`, `Mild`, `Moderate`, `Severe`, `Proliferative DR`). `confidence` and the five probabilities are numbers from 0 to 1; probabilities are ordered by grade. `heatmap_data_url` is optional and must be a base64 PNG, JPEG, or WebP data URL when provided. Error responses should use a non-2xx HTTP status and may include a JSON `detail` or `error` message.

## Start the included backend

Open two PowerShell windows, and run both from the project folder. In the API window, install the added API packages once and set `DR_CHECKPOINT` to the full path of your trained CBAM checkpoint:

```powershell
python -m pip install fastapi "uvicorn[standard]" python-multipart reportlab
$env:DR_CHECKPOINT = "C:\path\to\your\best_model.pt"
uvicorn api:app --host 127.0.0.1 --port 8000
```

Run these commands in the same Python environment that has the project's PyTorch, torchvision, timm, OpenCV, and NumPy dependencies. Use the actual `.pt` file path on your computer. If your checkpoint is at the default `outputs/aptos/cbam/best_model.pt`, you can omit the environment variable. The API loads the model once at startup; the terminal should show that Uvicorn is listening on port 8000. Check that it is ready at `http://127.0.0.1:8000/api/health`.

In the second window, start the frontend server:

```powershell
python -m http.server 5500
```

Open `http://127.0.0.1:5500` (or the project-folder URL you already use), choose a PNG/JPG image, and click **Analyze image**. The browser sends it to the API, which returns the prediction and heatmap. After a result appears, click **Download PDF report** to save a report containing the predicted grade, class probabilities, and available Grad-CAM and lesion-segmentation visuals. The report is generated from the displayed result and does not run inference again.

The PDF feature uses ReportLab, included in `requirements.txt`. Install the updated requirements in the backend environment before using report downloads:

```powershell
python -m pip install -r requirements.txt
```

## How the backend uses the project code

1. Load the checkpoint once when the service starts, not for each image. Read its `model_variant` and `config`; construct the matching model with `build_model(variant, dropout=config.dropout, pretrained=False)`, load `model_state`, move it to CPU or CUDA, and call `eval()`.
2. Decode the uploaded bytes with OpenCV, convert BGR to RGB, and use `build_transform(config, training=False)` from `src.preprocessing`. This keeps inference consistent with training, including border cropping, CLAHE, resizing, and ImageNet normalization.
3. Run the model in inference mode, apply softmax, and return the highest-probability grade, its class name and confidence, and the full five-element probability array.
4. To include an explanation, generate Grad-CAM with `GradCAM(model, model.backbone.conv_head)` from `src.gradcam`; resize the heatmap, blend it with the preprocessed RGB image, encode the overlay as PNG, and serialize it as `data:image/png;base64,<encoded bytes>`. The frontend shows a clear empty state if the heatmap is omitted.
5. Enable CORS for the origin serving this dashboard. For a quick local setup, serve this folder with `python -m http.server 5500` and allow `http://127.0.0.1:5500` (and `http://localhost:5500` if you use that address). Then start your API on port 8000 and open the dashboard from the HTTP server; opening `index.html` as `file://` can produce a browser `null` origin and complicate CORS.

`api.py` configures CORS for the two local frontend origins above and exposes `/api/health`, `/api/predict`, and `/api/report`. If you implement a different backend, use this minimal route shape:

```python
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:5500", "http://localhost:5500"],
    allow_credentials=False,
    allow_methods=["POST"],
    allow_headers=["*"],
)

@app.post("/api/predict")
async def predict(image: UploadFile = File(...)):
    # Decode image.file, run the loaded model and preprocessing,
    # then return the JSON response described above.
    ...
```

Run the backend from your project environment with `uvicorn server:app --host 127.0.0.1 --port 8000` (replace `server` with your Python module name). Keep the dashboard server running separately on port 5500.

Use the same class ordering as `src/config.py`. Return useful non-2xx errors for unreadable or unsupported images and model failures. Keep the checkpoint path on the backend; never expose it to browser code. This application is for research and education, not clinical diagnosis.
