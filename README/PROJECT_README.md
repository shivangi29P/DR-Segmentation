# Diabetic Retinopathy Grading Project

This project predicts one of five diabetic retinopathy (DR) grades from retinal fundus images:

| Grade | Meaning |
| --- | --- |
| 0 | No DR |
| 1 | Mild DR |
| 2 | Moderate DR |
| 3 | Severe DR |
| 4 | Proliferative DR |

It implements the workflow from the project presentation:

`fundus image -> preprocessing -> EfficientNet-B3 -> optional parallel CBAM -> grade prediction -> Grad-CAM`

## How the project is organized

- `src/preprocessing.py`: makes the retinal image consistent by cropping dark borders, applying CLAHE contrast enhancement, resizing, augmenting training images, and normalizing tensors.
- `src/dataset.py`: reads a labels CSV, finds each image, validates labels, creates train/validation/test splits, and supplies batches to PyTorch.
- `src/model.py`: contains the baseline EfficientNet-B3 classifier and the EfficientNet-B3 + Parallel CBAM classifier.
- `src/train.py`: trains one model on one dataset and saves the best checkpoint.
- `src/evaluate.py`: calculates accuracy, macro F1, quadratic weighted kappa (QWK), per-class metrics, and a confusion matrix.
- `src/gradcam.py`: creates a heatmap that explains a trained model prediction.
- `notebooks/DR_Grading_Training.ipynb`: a guided Colab walkthrough.

## Dataset layout

Keep original datasets separate. Do not mix the image folders.

```text
data/raw/
├── aptos/
│   ├── train_images/
│   │   ├── 000c1434d8d7.png
│   │   └── ...
│   └── train.csv
└── ddr/
    ├── images/
    └── labels.csv
```

The code expects a CSV with an image ID column and a label column. APTOS normally uses `id_code` and `diagnosis`. DDR label-file formats differ by release, so either rename or specify its actual column names in the commands below. Labels must be mapped to integers 0 through 4 before training.

## Google Colab setup

1. In Colab, select **Runtime > Change runtime type > T4 GPU**.
2. Upload this project to Google Drive, then mount Drive in the notebook.
3. Place APTOS and DDR according to the data layout above.
4. Run the first notebook sections. They verify the data before any training starts.
5. Install dependencies:

```bash
pip install -r requirements.txt
```

## Training order

Always begin with the baseline, then use exactly the same split and settings for CBAM.

```bash
# APTOS baseline
python -m src.train --dataset-name aptos --images-dir data/raw/aptos/train_images --labels-csv data/raw/aptos/train.csv --image-id-column id_code --label-column diagnosis --model baseline

# APTOS with Parallel CBAM
python -m src.train --dataset-name aptos --images-dir data/raw/aptos/train_images --labels-csv data/raw/aptos/train.csv --image-id-column id_code --label-column diagnosis --model cbam
```

Run the same commands for DDR, changing `--dataset-name`, `--images-dir`, `--labels-csv`, `--image-id-column`, and `--label-column` to match the DDR download.

Training creates this output structure:

```text
outputs/<dataset>/<model>/
├── best_model.pt
├── history.csv
├── config.json
└── splits.csv
```

## Evaluation

Evaluate the model on its own test split after training. For cross-dataset evaluation, point the checkpoint at the other dataset's test CSV and image directory. The preprocessing must remain the same and the target data must never be used to fine-tune the source model.

```bash
python -m src.evaluate --checkpoint outputs/aptos/baseline/best_model.pt --images-dir data/raw/aptos/train_images --labels-csv outputs/aptos/baseline/splits.csv --split test --output-dir outputs/aptos/baseline/evaluation
```

## Important research note

Focal loss addresses class imbalance during training. QWK is reported as an evaluation metric because standard QWK is not directly differentiable. Add an ordinal-loss experiment only after the baseline and CBAM pipelines are working.
