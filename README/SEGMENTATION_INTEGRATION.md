# Lesion segmentation in the web app

The API now runs the DR grading model and the lesion segmentation model on the
same uploaded image. The grade and Grad-CAM remain unchanged. Segmentation is a
separate experimental output with a color-coded class overlay and a combined
combined Grad-CAM and segmentation heatmap. The combined view blends 40% of
the grading model's normalized class Grad-CAM with 60% of the segmenter's
normalized lesion evidence at each pixel:

- Red: MA (microaneurysms)
- Green: HE (hemorrhages)
- Blue: EX (hard exudates)
- Yellow: SE (soft exudates)

The overlay is a model prediction and can contain missed spots or false
positives. It is for research and education, not clinical diagnosis.

## Add the trained checkpoint

Download the best checkpoint from the Kaggle training output:

```text
outputs/checkpoints/best_model.pth
```

Place it in this app copy as:

```text
model/best_model_segmented.pth
```

Alternatively, set `DR_SEGMENTATION_CHECKPOINT` to the downloaded checkpoint's
full path before starting the API. If the file is not present, the API still
starts for grading and Grad-CAM and reports that segmentation is unavailable.

## Start the app

From the project root, run the backend in one PowerShell window:

```powershell
uvicorn backend.api:app --host 127.0.0.1 --port 8000
```

Serve the frontend in a second PowerShell window:

```powershell
python -m http.server 5500
```

Open `http://127.0.0.1:5500`. Upload one retinal image. The result shows the
grade, Grad-CAM, and a separate lesion-mask overlay. The health endpoint at
`http://127.0.0.1:8000/api/health` reports whether the segmentation checkpoint
loaded.
