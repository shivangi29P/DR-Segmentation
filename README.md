# DR_web

> 📚 **Automatically generated project documentation** powered by static code analysis.

This README provides a structured overview of the codebase, including its file structure, detected classes, functions, methods, documentation, and project-level topics.

[![Generated Documentation](https://img.shields.io/badge/docs-auto--generated-blue)](#)

> **Note:** This documentation is generated statically. The source code is analyzed but never executed.

---

## 🧭 Documentation

| Section | Description |
|---|---|
| 📊 Overview | Project statistics and composition |
| 🏗️ Structure | Complete project file tree |
| 🧠 Insights | Automatically detected topics and categories |
| 📚 Code Reference | Classes, functions and methods |
| 🗂️ Other Files | Files that are inventoried but not deeply parsed |

## 📊 Project Overview

| Metric | Value |
|---|---:|
| 📁 Total files | **39** |
| 📝 Total lines | **6,115** |
| 💾 Total size | **46.3 MB** |
| 🐍 Python files | **8** |
| 🟨 JavaScript files | **1** |
| 🔷 TypeScript files | **0** |
| 🏛️ Classes | **7** |
| ⚙️ Functions | **16** |
| 🔧 Methods | **16** |

### 💻 Language Breakdown

| Language | Files | Share |
|---|---:|---:|
| 🐍 **Python** | 8 | 20.5% |
| 🟨 **JavaScript** | 1 | 2.6% |
| 📄 **Other** | 30 | 76.9% |

## 🏗️ Project Structure

The complete project inventory is shown below. Directories such as virtual environments, caches, build outputs and dependency folders are excluded according to the configured exclusion rules.

<details>
<summary><strong>📂 Expand project tree</strong></summary>

```text
├── README.md
├── requirements.txt
├── schema.json
├── backend
│   ├── api.py
│   └── app.js
├── frontend
│   └── index.html
├── Images
│   ├── 007-0009-000.jpg
│   ├── 007-2376-100.jpg
│   ├── 007-3743-200.jpg
│   ├── 007-5893-300.jpg
│   ├── 007-6303-400.jpg
│   ├── 00cc2b75cddd.png
│   ├── 1d46f1326394.png
│   ├── 20170510151953869.jpg
│   ├── 20170511113811780.jpg
│   ├── 20170619085859679.jpg
│   ├── 20170630161316194.jpg
│   └── 5db2e3a4594a.png
├── model
│   └── best_model.pt
├── outputs
│   ├── gradcam_result.jpg
│   ├── gradcam_result_heatmap.jpg
│   ├── gradcam_result_overlay.jpg
│   └── gradcam_result_preprocessed.jpg
├── README
│   ├── INTEGRATION.md
│   ├── PROJECT_README.md
│   └── README.md
├── src
│   ├── attention.py
│   ├── config.py
│   ├── gradcam.py
│   ├── inference.py
│   ├── model.py
│   ├── preprocessing.py
│   └── xai.py
└── styles
    ├── grid.css
    ├── layout.css
    ├── preview.css
    ├── styles.css
    ├── typography.css
    └── visibility.css
```

</details>

## 🧠 Automated Codebase Insights

The following topics were identified automatically using offline tokenization, TF-IDF keyword extraction, and rule-based classification.

**Detected topics:** `grad` `init` `forward` `model` `image` `generate` `prediction` `a` `heatmap` `attention` `build` `load`

### 🧩 Detected Functional Areas

| Area | Detected Symbols |
|---|---|
| **Configuration** | `ChannelAttention.__init__()`, `SpatialAttention.__init__()`, `ParallelCBAM.__init__()`, `ExperimentConfig`, `GradCAM.__init__()`, `DRClassifier.__init__()`, `XAIExplainer.__init__()` |
| **Database & Storage** | `lifespan()`, `GradCAM`, `load_model()`, `build_model()`, `XAIExplainer`, `XAIExplainer.generate_integrated_gradients()` |
| **Utility / Helper** | `GradCAM.generate()`, `build_transform()` |
| **Validation & Error Handling** | `validatePrediction()` |
| **UI & Rendering** | `renderPrediction()` |

## 📑 Table of Contents

- [`backend/api.py`](#backend-api-py) — 🐍 Python
  - [`lifespan()`](#backend-api-py-lifespan)
  - [`health()`](#backend-api-py-health)
  - [`predict()`](#backend-api-py-predict)
- [`backend/app.js`](#backend-app-js) — 🟨 JavaScript
  - [`showNotice()`](#backend-app-js-shownotice)
  - [`clearResults()`](#backend-app-js-clearresults)
  - [`validatePrediction()`](#backend-app-js-validateprediction)
  - [`renderPrediction()`](#backend-app-js-renderprediction)
  - [`chooseImage()`](#backend-app-js-chooseimage)
- [`src/attention.py`](#src-attention-py) — 🐍 Python
  - [`class ChannelAttention`](#src-attention-py-channelattention)
  - [`class SpatialAttention`](#src-attention-py-spatialattention)
  - [`class ParallelCBAM`](#src-attention-py-parallelcbam)
- [`src/config.py`](#src-config-py) — 🐍 Python
  - [`class ExperimentConfig`](#src-config-py-experimentconfig)
- [`src/gradcam.py`](#src-gradcam-py) — 🐍 Python
  - [`class GradCAM`](#src-gradcam-py-gradcam)
  - [`create_heatmap_overlay()`](#src-gradcam-py-create-heatmap-overlay)
- [`src/inference.py`](#src-inference-py) — 🐍 Python
  - [`load_model()`](#src-inference-py-load-model)
  - [`predict_and_explain()`](#src-inference-py-predict-and-explain)
- [`src/model.py`](#src-model-py) — 🐍 Python
  - [`class DRClassifier`](#src-model-py-drclassifier)
  - [`build_model()`](#src-model-py-build-model)
- [`src/preprocessing.py`](#src-preprocessing-py) — 🐍 Python
  - [`crop_black_borders()`](#src-preprocessing-py-crop-black-borders)
  - [`apply_clahe()`](#src-preprocessing-py-apply-clahe)
  - [`preprocess_fundus()`](#src-preprocessing-py-preprocess-fundus)
  - [`build_transform()`](#src-preprocessing-py-build-transform)
- [`src/xai.py`](#src-xai-py) — 🐍 Python
  - [`class XAIExplainer`](#src-xai-py-xaiexplainer)

## 📚 Code Reference

Detailed structural documentation generated from the source files.

### `backend/api.py`

> 🐍 Python

**Module:** FastAPI wrapper for the RetinaGrade DR inference pipeline.

#### 🔒 Constants

`DEFAULT_CHECKPOINT`

#### ⚙️ `lifespan()`

```python
async def lifespan(app: FastAPI)
```

Load the trained model once when the API starts.

**Category:** `Database & Storage` · **Keywords:** `lifespan`, `once`, `when`, `starts`, `load`

<details>
<summary><strong>▶ Usage example</strong></summary>

```python
from backend.api import lifespan
lifespan(app)
```

</details>

#### ⚙️ `health()`

```python
def health()
```

**Keywords:** `health`

<details>
<summary><strong>▶ Usage example</strong></summary>

```python
from backend.api import health
health()
```

</details>

#### ⚙️ `predict()`

```python
def predict(image: UploadFile = File(...))
```

**Keywords:** `predict`

<details>
<summary><strong>▶ Usage example</strong></summary>

```python
from backend.api import predict
predict()
```

</details>

### `backend/app.js`

> 🟨 JavaScript

#### ⚙️ `showNotice()`

```javascript
function showNotice(message, kind = "error")
```

**Keywords:** `show`, `notice`

<details>
<summary><strong>▶ Usage example</strong></summary>

```javascript
import { showNotice } from './backend/app.js';
showNotice(message, kind)
```

</details>

#### ⚙️ `clearResults()`

```javascript
function clearResults()
```

**Keywords:** `clear`, `results`

<details>
<summary><strong>▶ Usage example</strong></summary>

```javascript
import { clearResults } from './backend/app.js';
clearResults()
```

</details>

#### ⚙️ `validatePrediction()`

```javascript
function validatePrediction(data)
```

**Category:** `Validation & Error Handling` · **Keywords:** `validate`, `prediction`

<details>
<summary><strong>▶ Usage example</strong></summary>

```javascript
import { validatePrediction } from './backend/app.js';
validatePrediction(data)
```

</details>

#### ⚙️ `renderPrediction()`

```javascript
function renderPrediction(data)
```

**Category:** `UI & Rendering` · **Keywords:** `render`, `prediction`

<details>
<summary><strong>▶ Usage example</strong></summary>

```javascript
import { renderPrediction } from './backend/app.js';
renderPrediction(data)
```

</details>

#### ⚙️ `chooseImage()`

```javascript
function chooseImage(file)
```

**Keywords:** `choose`, `image`

<details>
<summary><strong>▶ Usage example</strong></summary>

```javascript
import { chooseImage } from './backend/app.js';
chooseImage(file)
```

</details>

### `src/attention.py`

> 🐍 Python

**Module:** Parallel channel and spatial attention (CBAM) for retinal features.

#### 🏛️ `ChannelAttention(nn.Module)`

Highlights feature channels that carry useful lesion information.

**Keywords:** `channel`, `attention`, `carry`, `useful`, `lesion`

##### 🔧 Methods

| Method | Signature |
|---|---|
| `__init__` | `def __init__(self, channels: int, reduction: int = 16)` |
| `forward` | `def forward(self, features: torch.Tensor) -> torch.Tensor` |

<details>
<summary><strong>▶ Example usage</strong></summary>

```python
from src.attention import ChannelAttention
instance = ChannelAttention(channels)
instance.forward(features)
```

</details>

#### 🏛️ `SpatialAttention(nn.Module)`

Highlights locations in the retinal image that influence the decision.

**Keywords:** `spatial`, `attention`, `locations`, `influence`, `decision`

##### 🔧 Methods

| Method | Signature |
|---|---|
| `__init__` | `def __init__(self, kernel_size: int = 7)` |
| `forward` | `def forward(self, features: torch.Tensor) -> torch.Tensor` |

<details>
<summary><strong>▶ Example usage</strong></summary>

```python
from src.attention import SpatialAttention
instance = SpatialAttention()
instance.forward(features)
```

</details>

#### 🏛️ `ParallelCBAM(nn.Module)`

Run channel and spatial attention in parallel and combine both refinements.

**Keywords:** `parallel`, `b`, `c`, `m`, `a`

##### 🔧 Methods

| Method | Signature |
|---|---|
| `__init__` | `def __init__(self, channels: int, reduction: int = 16)` |
| `forward` | `def forward(self, features: torch.Tensor) -> torch.Tensor` |

<details>
<summary><strong>▶ Example usage</strong></summary>

```python
from src.attention import ParallelCBAM
instance = ParallelCBAM(channels)
instance.forward(features)
```

</details>

### `src/config.py`

> 🐍 Python

**Module:** Shared settings for reproducible DR experiments.

#### 🔒 Constants

`CLASS_NAMES`

#### 🏛️ `ExperimentConfig`

**Category:** `Configuration` · **Keywords:** `experiment`, `config`

##### 🔧 Methods

| Method | Signature |
|---|---|
| `as_dict` | `def as_dict(self) -> dict` |
| `experiment_dir` | `def experiment_dir(self, dataset_name: str, model_name: str) -> Path` |

<details>
<summary><strong>▶ Example usage</strong></summary>

```python
from src.config import ExperimentConfig
instance = ExperimentConfig()
instance.as_dict()
```

</details>

### `src/gradcam.py`

> 🐍 Python

**Module:** Generate Grad-CAM visual explanations for the DR grading model.

#### 🏛️ `GradCAM`

Grad-CAM for the DRClassifier.

**Category:** `Database & Storage` · **Keywords:** `grad`, `c`, `m`, `a`, `model`

##### 🔧 Methods

| Method | Signature |
|---|---|
| `__init__` | `def __init__(self, model)` |
| `generate` | `def generate(self, image_tensor: torch.Tensor, class_index: int \| None = None)` |
| `remove_hooks` | `def remove_hooks(self)` |

<details>
<summary><strong>📖 Method descriptions</strong></summary>

- **`generate`** — Generate a Grad-CAM heatmap.
- **`remove_hooks`** — Remove registered forward and backward hooks.

</details>

<details>
<summary><strong>▶ Example usage</strong></summary>

```python
from src.gradcam import GradCAM
instance = GradCAM(model)
instance.generate(image_tensor)
```

</details>

#### ⚙️ `create_heatmap_overlay()`

```python
def create_heatmap_overlay(image_path, cam, output_path, predicted_class = None, probabilities = None, class_names = None, alpha: float = 0.4)
```

Create one combined Grad-CAM visualization.

**Keywords:** `overlay`, `heatmap`, `grad`, `image`, `create`

<details>
<summary><strong>▶ Usage example</strong></summary>

```python
from src.gradcam import create_heatmap_overlay
create_heatmap_overlay(image_path, cam, output_path)
```

</details>

### `src/inference.py`

> 🐍 Python

**Module:** Inference utilities for the trained CBAM diabetic-retinopathy model.

#### 🔒 Constants

`CHECKPOINT_PATH`

#### ⚙️ `load_model()`

```python
def load_model(checkpoint_path: str | Path | None = None)
```

Load the trained CBAM model and its saved configuration.

**Category:** `Database & Storage` · **Keywords:** `model`, `load`, `configuration`, `device`, `saved`

<details>
<summary><strong>▶ Usage example</strong></summary>

```python
from src.inference import load_model
load_model()
```

</details>

#### ⚙️ `predict_and_explain()`

```python
def predict_and_explain(image_np, model, config, device, gradcam)
```

Run prediction and Grad-CAM for one RGB retinal image.

**Keywords:** `image`, `and`, `base`, `predict`, `explain`

<details>
<summary><strong>▶ Usage example</strong></summary>

```python
from src.inference import predict_and_explain
predict_and_explain(image_np, model, config, device, gradcam)
```

</details>

### `src/model.py`

> 🐍 Python

**Module:** EfficientNet-B3 baseline and EfficientNet-B3 + Parallel CBAM models.

#### 🏛️ `DRClassifier(nn.Module)`

Five-class DR classifier with an optional attention module.

**Keywords:** `classifier`, `d`, `r`, `five`, `attention`

##### 🔧 Methods

| Method | Signature |
|---|---|
| `__init__` | `def __init__(self, model_name: str = 'efficientnet_b3', num_classes: int = 5, dropout: float = 0.3, use_cbam: bool = False, pretrained: bool = True)` |
| `forward_features` | `def forward_features(self, images: torch.Tensor) -> torch.Tensor` |
| `forward` | `def forward(self, images: torch.Tensor) -> torch.Tensor` |

<details>
<summary><strong>▶ Example usage</strong></summary>

```python
from src.model import DRClassifier
instance = DRClassifier()
instance.forward_features(images)
```

</details>

#### ⚙️ `build_model()`

```python
def build_model(model_variant: str, dropout: float = 0.3, pretrained: bool = True) -> DRClassifier
```

Construct the chosen architecture from a stable command-line name.

**Category:** `Database & Storage` · **Keywords:** `build`, `model`, `construct`, `chosen`, `architecture`

<details>
<summary><strong>▶ Usage example</strong></summary>

```python
from src.model import build_model
build_model(model_variant)
```

</details>

### `src/preprocessing.py`

> 🐍 Python

**Module:** Retinal-image preprocessing and train/evaluation transforms.

#### 🔒 Constants

`IMAGENET_MEAN`, `IMAGENET_STD`

#### ⚙️ `crop_black_borders()`

```python
def crop_black_borders(image: np.ndarray, threshold: int = 10) -> np.ndarray
```

Remove empty dark margins without cutting away the retinal image.

**Keywords:** `crop`, `black`, `borders`, `empty`, `dark`

<details>
<summary><strong>▶ Usage example</strong></summary>

```python
from src.preprocessing import crop_black_borders
crop_black_borders(image)
```

</details>

#### ⚙️ `apply_clahe()`

```python
def apply_clahe(image: np.ndarray) -> np.ndarray
```

Improve local contrast while preserving the three RGB colour channels.

**Keywords:** `clahe`, `apply`, `improve`, `local`, `contrast`

<details>
<summary><strong>▶ Usage example</strong></summary>

```python
from src.preprocessing import apply_clahe
apply_clahe(image)
```

</details>

#### ⚙️ `preprocess_fundus()`

```python
def preprocess_fundus(image: np.ndarray) -> np.ndarray
```

Apply deterministic preprocessing used for every split and dataset.

**Keywords:** `preprocess`, `fundus`, `deterministic`, `preprocessing`, `every`

<details>
<summary><strong>▶ Usage example</strong></summary>

```python
from src.preprocessing import preprocess_fundus
preprocess_fundus(image)
```

</details>

#### ⚙️ `build_transform()`

```python
def build_transform(config: ExperimentConfig, training: bool) -> transforms.Compose
```

Build transforms.

**Category:** `Utility / Helper` · **Keywords:** `build`, `transform`, `transforms`, `augmentation`, `deliberately`

<details>
<summary><strong>▶ Usage example</strong></summary>

```python
from src.preprocessing import build_transform
build_transform(config, training)
```

</details>

### `src/xai.py`

> 🐍 Python

**Module:** Explainability utilities for the RetinaGrade model.

#### 🏛️ `XAIExplainer`

Integrated Gradients explainer for the trained model.

**Category:** `Database & Storage` · **Keywords:** `explainer`, `x`, `i`, `a`, `integrated`

##### 🔧 Methods

| Method | Signature |
|---|---|
| `__init__` | `def __init__(self, model)` |
| `generate_integrated_gradients` | `def generate_integrated_gradients(self, image_tensor: torch.Tensor, target_class: int, n_steps: int = 32) -> np.ndarray` |

<details>
<summary><strong>📖 Method descriptions</strong></summary>

- **`generate_integrated_gradients`** — Generate an Integrated Gradients attribution heatmap.

</details>

<details>
<summary><strong>▶ Example usage</strong></summary>

```python
from src.xai import XAIExplainer
instance = XAIExplainer(model)
instance.generate_integrated_gradients(image_tensor, target_class)
```

</details>

## 🗂️ Other Files

Files that are not deeply parsed are still included in the project inventory.

<details>
<summary><strong>📄 30 files</strong></summary>

| File | Size | Lines |
|---|---:|---:|
| `frontend/index.html` | 6.4 KB | 139 |
| `Images/007-0009-000.jpg` | 64.4 KB | — |
| `Images/007-2376-100.jpg` | 64.3 KB | — |
| `Images/007-3743-200.jpg` | 59.4 KB | — |
| `Images/007-5893-300.jpg` | 153.9 KB | — |
| `Images/007-6303-400.jpg` | 63.3 KB | — |
| `Images/00cc2b75cddd.png` | 880.0 KB | — |
| `Images/1d46f1326394.png` | 1.0 MB | — |
| `Images/20170510151953869.jpg` | 50.6 KB | — |
| `Images/20170511113811780.jpg` | 67.8 KB | — |
| `Images/20170619085859679.jpg` | 69.8 KB | — |
| `Images/20170630161316194.jpg` | 59.4 KB | — |
| `Images/5db2e3a4594a.png` | 898.4 KB | — |
| `model/best_model.pt` | 42.5 MB | — |
| `outputs/gradcam_result.jpg` | 234.6 KB | — |
| `outputs/gradcam_result_heatmap.jpg` | 17.0 KB | — |
| `outputs/gradcam_result_overlay.jpg` | 26.1 KB | — |
| `outputs/gradcam_result_preprocessed.jpg` | 32.4 KB | — |
| `README/INTEGRATION.md` | 5.1 KB | 76 |
| `README/PROJECT_README.md` | 3.8 KB | 92 |
| `README/README.md` | 2.2 KB | 42 |
| `README.md` | 19.6 KB | 769 |
| `requirements.txt` | 215 B | 14 |
| `schema.json` | 45.9 KB | 1665 |
| `styles/grid.css` | 2.7 KB | 169 |
| `styles/layout.css` | 5.8 KB | 367 |
| `styles/preview.css` | 1.1 KB | 70 |
| `styles/styles.css` | 13.7 KB | 872 |
| `styles/typography.css` | 2.6 KB | 193 |
| `styles/visibility.css` | 33 B | 2 |

</details>

---

## ℹ️ Documentation Notes

- 🔍 **Analysis:** static source-code analysis
- 🚫 **Execution:** source code is never executed
- 🧠 **NLP:** offline TF-IDF and rule-based classification
- 📁 **Coverage:** all discovered non-excluded files are inventoried
- 🐍 **Python:** parsed using the Python AST
- 🟨 **JavaScript / TypeScript:** structural best-effort parsing

> 🤖 **Generated automatically by `readme_gen.py`**

*Keep this file regenerated from the source code rather than editing generated sections manually.*