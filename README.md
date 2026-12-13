# Living ASCII Portrait V2.0

![Python](https://img.shields.io/badge/Python-3.12-blue) ![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10.21-green) ![OpenCV](https://img.shields.io/badge/OpenCV-4.11-blue) ![JavaScript](https://img.shields.io/badge/JavaScript-ES6-yellow)

Generate interactive ASCII portrait data from a single photograph using Python, MediaPipe, OpenCV, NumPy and Pillow. This is an upgrade for the existing Living ASCII Portrait JavaScript renderer, not a standalone frontend. Retain the original author's attribution and license when redistributing.

## Features

- Automatic single-face landmark detection, eye geometry and tilt estimation.
- Face-aware cropping and aspect-ratio-preserving canvas fitting.
- Hair, face, clothing and foreground segmentation; optional hand landmarks.
- Optional bindi classification using forehead color and contrast, without requiring a mark.
- ASCII cell generation and JavaScript export for the existing browser animation.
- Diagnostic images for troubleshooting. First-run model downloads are cached locally.

## Project structure

```text
Living-ASCII-Portrait/
├── index.html                 # Existing browser renderer
├── tools/
│   └── build_portrait_data.py
├── test_pipeline.py
├── requirements.txt
├── README.md
├── .gitignore
├── portrait.png               # Local input (not committed by default)
├── portrait-data.js           # Generated output (not committed by default)
├── portrait-preview/          # Generated diagnostics
└── .models/                   # Downloaded model cache
```

Retain any additional frontend assets referenced by `index.html` and the original license/attribution files. Use your own or authorized portrait for public demos.

## Quick start (Windows PowerShell)

Install 64-bit Python 3.12 and Git. Clone the repository (copy its HTTPS URL from the GitHub Code menu) and open a terminal in the cloned folder. Use an isolated environment so other projects' TensorFlow/Protobuf packages do not interfere:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -c "import mediapipe as mp; from mediapipe.tasks.python import vision; print(mp.__version__)"
```

Do not install TensorFlow in this environment. In VS Code select `.venv\Scripts\python.exe` via **Python: Select Interpreter**. The commands above and below do not require PowerShell activation.

Place a clear single-person photo in the repository root as `portrait.png`, or edit `IMAGE_PATH` at the top of `tools/build_portrait_data.py` (e.g. `IMAGE_PATH = r"C:\Users\YourName\Pictures\portrait.jpg"`). Run:

```powershell
.\.venv\Scripts\python.exe tools/build_portrait_data.py
.\.venv\Scripts\python.exe -m http.server 8000
```

Open http://localhost:8000 and press Ctrl+Shift+R. If the server is already running, just refresh after regeneration. The first run downloads Google's model weights into `.models/`; subsequent runs reuse the weights. The photograph is processed locally, not sent to a model API.

Alternatively, without editing the code:

```powershell
.\.venv\Scripts\python.exe tools/build_portrait_data.py --img "C:\Users\YourName\Pictures\portrait.jpg"
```

To run the offline tests:

```powershell
.\.venv\Scripts\python.exe test_pipeline.py
```

## Browser demo

The Python pipeline runs locally. A GitHub Pages site can display a pre-generated `portrait-data.js` from an authorized demo portrait, but it does not execute the Python generator or accept arbitrary photo uploads by itself. If the generated data is excluded from the repository, generate it locally before opening the demo. Inspect any additional frontend dependencies first.

## Pipeline

```mermaid
flowchart TD
    A[Input photograph] --> B[EXIF correction and RGB conversion]
    B --> C[MediaPipe Face Landmarker]
    C --> D[Eye geometry and face-centered crop]
    C --> E[Optional bindi color and contrast heuristic]
    D --> F[MediaPipe multiclass selfie segmentation]
    F --> G[Optional hand landmark mapping]
    G --> H[Aspect-ratio-preserving canvas fit]
    E --> H
    H --> I[ASCII intensity and region mapping]
    I --> J[portrait-data.js and diagnostics]
    J --> K[Existing browser renderer]
```

The 1024×576 canvas, 220×92 grid, region IDs 1–7, normalized face/eye geometry, ASCII character ramp, and ten-element cell format are retained. The renderer controls blink timing, movement and colors. The generator provides the new spatial data. MediaPipe mesh indices are standard model indices, not photo-specific pixel coordinates.

## Outputs

- `portrait-data.js`: generated data used by the existing browser.
- `portrait-preview/cropped-portrait.png`: fitted foreground.
- `portrait-preview/landmarks.png`: face outline, rotated eyes and optional bindi.
- `portrait-preview/regions.png`: base segmentation colors before eye/bindi cell overrides.
- `portrait-preview/ascii-preview.png`: static ASCII preview, not the browser animation.

## Options

| Argument | Purpose |
|---|---|
| `--img PATH` | Override the configured image path |
| `--out PATH` | Override the output JS path |
| `--face-x 520` | Desired face center on canvas (clamped to fit) |
| `--keep-background` | Keep background as static cells |
| `--bindi off` | Disable bindi classification if an unrelated mark is detected |
| `--no-hands` | Skip optional hand inference |
| `--model-dir PATH` | Custom model cache directory |
| `--preview-dir PATH` | Custom diagnostics directory |

## Troubleshooting

| Problem | Solution |
|---|---|
| Image not found | Check IMAGE_PATH, file extension and folder; relative paths resolve from project root. |
| No module named mediapipe / no matching distribution | Use 64-bit Python 3.12 and install requirements in that interpreter. |
| Pylance reportMissingImports | Select `.venv/Scripts/python.exe` in VS Code, then reload the window. |
| `cannot import name runtime_version from google.protobuf` | Create a clean `.venv`, use the pinned requirements, and keep TensorFlow out of this project environment. Do not change global Protobuf. |
| Model download fails | Check internet/firewall access. The error prints the model URL and expected cache path; download the file manually if needed. |
| No face / multiple faces | Use one clear, reasonably close portrait with both eyes visible. The script stops instead of guessing eye positions. |
| Old demo still visible | Check generated JS path, verify index.html loads that file and hard refresh. |
| Squeezed image | The generator uses one fit scale plus padding; check the frontend's canvas/CSS aspect ratio if the diagnostic image is correct. |
| Ghost eyes / wrong tilt | Inspect landmarks.png. If aligned there but not in browser, check renderer code for hard-coded demo positions or tilt assumptions. |
| Bindi missing or misclassified | Bindi is heuristic, not a trained detector. Use a clear photo or --bindi off to suppress false classification. The original pixels remain in the face image. |
| Hair/background misclassified | Segmentation is model-based and can fail on clutter, occlusion or unusual lighting. Try a clear portrait. |
| Hand not classified | Hand inference is optional and can miss occluded hands; skin remains static body. |
| Script errors | Previous JS is not replaced until data generation and preview creation succeed. |

## Validation and limitations

The script was syntax-checked and its downstream processing tested with synthetic landmarks and segmentation for images with and without a bindi. The uploaded reference photo was also used to test the bindi heuristic with manually supplied eye/brow anchors. MediaPipe was not available in the build environment, so real end-to-end model inference and browser animation have not yet been validated. Test on Windows and inspect the diagnostics before publishing. This is designed for a single visible face, not arbitrary group pictures, side profiles or obscured faces. No detector guarantees perfect results; bindis, moles, shadows and other forehead marks may be confused. The unchanged frontend has not been inspected for additional hard-coded geometry or a requirement for bindi cells.

Run the included offline tests from project root with `.\.venv\Scripts\python.exe test_pipeline.py` on Windows. These test the downstream math and data contract; they do not test AI inference.

## GitHub

Before publishing, verify the original project's redistribution license and retain required notices. Add the original project URL and author credit here. If redistribution is not authorized, publish only your own separately licensed modifications as permitted, not the original renderer. Use the included .gitignore as a starting point; merge with your existing rules if needed. Do not publish personal photographs, recognizable derived JS/previews or model caches without appropriate permissions. A live public demo needs authorized generated portrait data. Check git status and history before pushing.

## Future improvements

- Improve bindi detection robustness and segmentation on challenging portraits.
- Add a browser upload interface backed by a local or hosted Python service.
- Add mobile-responsive rendering and broader end-to-end regression tests.

## References

- [MediaPipe Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker/python)
- [MediaPipe Image Segmenter](https://ai.google.dev/edge/mediapipe/solutions/vision/image_segmenter/python)
- [MediaPipe Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker/python)
