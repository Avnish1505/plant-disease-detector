# Plant Disease Detector

![screenshot](docs/screenshot.png)

A Streamlit application that takes a photo of a tomato leaf, runs it through a
small custom-trained CNN, and reports which of three trained conditions
(Early Blight, Healthy, or Leaf Mold) the leaf most resembles, along with a
static care suggestion for that condition.

Smallholder farmers frequently cannot get a trained agronomist to look at a
crop quickly, and by the time leaf disease symptoms are obvious to an
untrained eye, some yield loss has often already occurred. A phone- or
laptop-based triage tool that gives a fast, rough read on a leaf photo can
help someone decide whether a problem looks manageable or worth an urgent
call to an expert. This project is an early step toward that kind of tool,
not a finished diagnostic product — see [Known limitations](#known-limitations)
before drawing any conclusions from it.

## Current status

- **Dataset**: `dataset/` (28 images total, split across 3 class folders —
  `Tomato___Early_blight` 8, `Tomato___Healthy` 13, `Tomato___Leaf_Mold` 7)
  is a small smoke-test fixture only, not the training set — see
  **Model architecture** below for what the shipped model was actually
  trained on. `test_image/holdout/` (30 images, 10 per class) is a
  separate held-out evaluation set, also not used in training.
- **Classes**: exactly the 3 above, as recorded in `label_map.json`:
  `{"0": "Tomato___Early_blight", "1": "Tomato___Healthy", "2": "Tomato___Leaf_Mold"}`.
  All images are tomato leaves — there is no potato or pepper data in this
  repository. The app's sidebar now reads this list directly from
  `label_map.json` instead of a hardcoded claim, so it can't drift out of
  sync with the data again.
- **Model architecture**: MobileNetV2 (ImageNet weights, frozen base) with
  a GlobalAveragePooling2D + Dropout + Dense(3, softmax) head, 128x128
  input. Trained on Google Colab on the PlantVillage tomato subset: 3543
  images across the 3 classes, 2835 train / 708 validation (training
  notebook logic mirrored in `scripts/download_data.py`). This replaces an
  earlier from-scratch CNN (still defined in `train_model.py` for local
  retraining, but not what's currently shipped in `models/`).
- **Accuracy**:
  - **0.9364** validation accuracy on 708 held-out PlantVillage images,
    measured during Colab training.
  - **0.867 (26/30)** on a separate 30-image PlantVillage holdout set
    (`test_image/holdout/`), run through the actual local inference path
    rather than the training notebook. This evaluation (`scripts/local_eval.py`,
    reproducible with `venv/bin/python scripts/local_eval.py`) is also what
    caught a real BGR/RGB colour-channel bug in local preprocessing —
    OpenCV loads BGR but the model was trained on RGB — which was fixed
    once found; accuracy on the same 30 images was 0.800 before the fix.
- **Trained model file**: `models/plant_disease_model.h5` (the MobileNetV2
  model described above) is committed to this repository — a deliberate,
  narrow exception to the general `*.h5` gitignore rule — so a fresh clone
  is demoable immediately, without running `train_model.py` first.

## Architecture

Pipeline, in the order the code actually runs it:

1. **Image upload** — `app.py` (Streamlit `file_uploader`) writes the
   uploaded file to `uploads/` (created at runtime; not committed).
2. **Enhancement + preprocessing** — `preprocessing.py`'s
   `preprocess_image()` is the single function used by both training and
   inference, so the model is never evaluated on a different
   transformation than it was trained on. It calls `image_enhancer.py`'s
   `enhance_image()` (resize to 256x256, denoise with
   `cv2.fastNlMeansDenoisingColored`, sharpen with a fixed 3x3 convolution
   kernel, write to a unique temp file via `tempfile.NamedTemporaryFile`),
   then reloads that temp file, resizes it to 128x128, scales pixel values
   to `[0, 1]`, and deletes the temp file.
3. **CNN inference** — `predict_disease.py`'s `load_trained_model()` (called
   lazily, cached per session with `@st.cache_resource`) loads
   `models/plant_disease_model.h5` and the class list from `label_map.json`,
   checks that the two agree on the number of classes, then
   `predict_disease()` calls `model.predict()` on the preprocessed,
   batch-expanded image and picks the highest-probability class.
4. **Suggestion lookup** — `suggestions.py`'s `get_suggestion()` maps the
   predicted class name (matching `label_map.json`'s names exactly) to a
   care-suggestion string, with an explicit "no suggestion for this class"
   fallback message rather than a silent generic one.

`app.py` then displays the predicted class and the suggestion, and
optionally deletes the uploaded file afterward.

`prepare_dataset.py` uses the same `preprocess_image()` function (via
`preprocessing.py`) to build `X_train.npy` / `X_test.npy` from `dataset/`,
with class-index assignment made deterministic by sorting folder names
instead of relying on filesystem order.

## Setup and run

These commands are runnable against this repository as it currently stands.

```bash
git clone <this-repo-url>
cd plant-disease-detector

python3 -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate

pip install -r requirements.txt

python prepare_dataset.py     # reads dataset/, writes label_map.json and
                               # X_train.npy / X_test.npy / y_train.npy / y_test.npy
python train_model.py         # trains the CNN, writes models/plant_disease_model.h5

streamlit run app.py
```

The versions pinned in `requirements.txt`
(`numpy==1.26.4`, `opencv-python==4.11.0.86`, `scikit-learn==1.6.1`,
`streamlit==1.50.0`, `tensorflow==2.16.1`) were installed together into a
clean Python 3.9.6 virtualenv and actually used to run
`prepare_dataset.py`, `train_model.py`, a live prediction, and
`streamlit run app.py` end to end while fixing this repository. They are
not guaranteed to work on every Python version — Python 3.9–3.12 on a
64-bit OS is the safest bet for this TensorFlow release.

**TensorFlow version note:** `tensorflow==2.20.0` (the latest release at
the time of writing) was tried first and reliably crashed on import on the
machine used to verify this repo, with:
`libc++abi: terminating due to uncaught exception of type
std::__1::system_error: mutex lock failed: Invalid argument`. This
reproduced in under 5 seconds on every attempt — it is a native-library
incompatibility between that TensorFlow build and this OS, not a hang and
not related to available memory. Downgrading to `tensorflow==2.16.1`
(paired with `numpy<2`, since 2.16.1 does not support NumPy 2.x) resolved
it. If you hit the same crash on a different machine, try pinning an
older TensorFlow release the same way.

If you run `streamlit run app.py` before `train_model.py` has produced
`models/plant_disease_model.h5`, the app now starts normally and shows a
clear on-screen error ("No trained model found... Run `python
train_model.py` first") instead of crashing — the trained model is
gitignored and is never present in a fresh clone, so you must train it
locally at least once.

## Deployment (Streamlit Community Cloud)

Community Cloud's base image has no `libGL`/GUI libraries and enforces a
build timeout, so its `requirements.txt` swaps two packages that are fine
for local development but fail (or bloat the build) there:

- **`opencv-python` → `opencv-python-headless`.** `opencv-python` links
  against `libGL`, which Cloud's image doesn't have, so `import cv2` fails
  outright before the app can even start. `-headless` drops only the
  GUI/window bindings (`imshow`, `waitKey`, ...), which this app never
  calls — `explain.py`'s Grad-CAM overlay uses `cv2.resize`,
  `cv2.applyColorMap`, `cv2.cvtColor`, and `cv2.addWeighted`, all part of
  the `imgproc` module the headless build still ships. Verified locally:
  `import cv2` succeeds and the full sample → Detect Disease → Grad-CAM
  flow renders correctly with `opencv-python-headless==4.11.0.86`.
- **`tensorflow` → `tensorflow-cpu`.** The full `tensorflow` wheel bundles
  CUDA/cuDNN/NCCL libraries for a GPU Cloud never provides — large enough
  on its own to risk the platform's install timeout. `tensorflow-cpu` is
  the same TensorFlow release without the unused GPU stack (the Linux
  x86_64 wheel Cloud installs is ~214 MB vs. the full package). Note:
  `tensorflow-cpu` publishes Linux and Windows wheels only, no macOS
  build — local verification on a Mac used the regular `tensorflow`
  package at the same version instead (identical API and behavior for
  CPU-only inference).

**Python version:** set the app to **Python 3.11** in Cloud's deploy
settings. `tensorflow==2.16.1` has no wheel for newer Python versions
(3.12+), and 3.11.15 is what this requirements.txt was verified against.

`scikit-learn` stays in `requirements.txt` even though the deployed app
itself never imports it — `prepare_dataset.py` does
(`sklearn.model_selection.train_test_split`), and that script needs to
keep running in the same environment.

**Memory:** TensorFlow plus a Grad-CAM `GradientTape` pass is the
heaviest thing this app does, and the model is loaded once per app
instance via `@st.cache_resource` on `load_trained_model()` (verified: 1
disk load across 7 reruns spanning all 3 sample buttons + Detect
Disease), not reloaded on every rerun. Measured process RSS immediately
after a prediction + Grad-CAM pass: **~632 MB**. Check that figure
against Community Cloud's current per-app memory limit before deploying
if usage looks tight.

## Project structure

```
.
├── app.py                  Streamlit UI: upload, trigger prediction, show result
├── image_enhancer.py       Denoise/sharpen a leaf image, writing the result to a temp file
├── preprocessing.py        Shared enhance -> resize -> scale pipeline used by both training and inference
├── predict_disease.py      Loads the trained model (lazily, cached), infers, looks up a suggestion
├── prepare_dataset.py      Builds label_map.json and train/test .npy arrays from dataset/
├── train_model.py          Defines and trains the CNN, saves models/plant_disease_model.h5
├── suggestions.py          Dict mapping a label_map.json class name to a care-suggestion string
├── label_map.json          Index-to-class-name mapping generated by prepare_dataset.py
├── requirements.txt        Pinned pip dependencies, verified to install together
├── dataset/                28 labeled tomato leaf images in 3 class subfolders
│   ├── Tomato___Early_blight/
│   ├── Tomato___Healthy/
│   └── Tomato___Leaf_Mold/
├── models/                 Not present in a fresh clone; train_model.py creates it (gitignored)
├── uploads/                Not present in a fresh clone; app.py creates it at runtime (gitignored)
├── X_train.npy / X_test.npy / y_train.npy / y_test.npy   Regenerable via prepare_dataset.py (gitignored)
├── .gitignore              Excludes venv/, caches, *.h5/*.keras/*.pkl, *.npy, uploads/, etc.
├── LICENSE                 MIT License
└── docs/screenshot.png     Referenced at the top of this README (add your own screenshot)
```

## Known limitations

This is a small, early-stage prototype. Read this section before trusting
any output from the app.

- **Tiny dataset.** 28 images across 3 classes (as few as 7 for Leaf Mold)
  is far too small for a CNN trained from scratch to learn a generalizable
  notion of "disease" versus "background" or "photo source." With a
  stratified 20% test split, the held-out set for the smallest class is
  only 1–2 images, so any accuracy number this model produces would not be
  statistically meaningful even once measured.
- **No metrics recorded yet.** Nothing in this repo currently reports
  accuracy, precision, recall, or F1 on held-out data. Until an evaluation
  step is added and its output committed, treat this model's real-world
  performance as unknown, not as "presumably fine."
- **Lab-vs-field domain gap.** The dataset images look like curated,
  often cropped or background-removed leaf photos rather than photos taken
  in a real field. This mirrors a well-documented failure mode of models
  trained on curated leaf-disease datasets (e.g. PlantVillage-style data):
  they can reach high accuracy on similar curated images while degrading
  sharply — sometimes to well below chance-adjusted usefulness — on real
  field photos with natural backgrounds, lighting, multiple leaves, dust,
  or partial occlusion, because part of what they learn is background and
  framing artifacts rather than disease features alone. This model has not
  been evaluated on any field photo.
- **No out-of-distribution rejection.** `predict_disease.py` always
  returns one of the three trained classes via `argmax` over a softmax
  output — for a photo of a different crop, a non-plant object, a blank
  image, or pure noise, it will still confidently name one of the three
  classes. There is no confidence threshold and no "unknown" class.
- **No automated tests.** There is no test suite in this repository.
  Verification of the fixes described in this README's history was done
  by actually running `prepare_dataset.py`, `train_model.py`, and a
  prediction smoke test by hand, not by a repeatable test file.
- **Not a substitute for an agronomist.** This is a decision-support
  prototype. It should not be used as the sole basis for destroying
  plants, applying pesticides or fungicides, or any other consequential
  agricultural decision. The suggestions in `suggestions.py` are static,
  generic strings — not tailored to soil, climate, growth stage, or local
  regulations — and have not been reviewed by an agronomist.

## Roadmap

- Add an evaluation script that computes accuracy/precision/recall/F1 on a
  held-out set and writes the results to a file this README can then cite.
- Grow the dataset per class substantially, and add real field-condition
  photos, not only curated ones.
- Add a confidence threshold / out-of-distribution rejection path instead
  of always forcing a prediction into one of the trained classes.
- Add an automated test (e.g. a pytest smoke test that trains on a tiny
  fixture dataset and checks predict_disease end-to-end) so regressions
  like the ones fixed in this repo are caught automatically.
- Have `suggestions.py` content reviewed and expanded by someone with
  agronomy expertise before using it as real advice.

## Tech stack and license

- Python — dependency versions in `requirements.txt` were verified together
  on Python 3.9.6; not tested on other versions.
- [Streamlit](https://streamlit.io/) — web UI
- [TensorFlow / Keras](https://www.tensorflow.org/) — CNN definition, training, inference
- [OpenCV](https://opencv.org/) (`opencv-python`) — image loading, denoising, sharpening, resizing
- [NumPy](https://numpy.org/) — array handling
- [scikit-learn](https://scikit-learn.org/) — stratified train/test split in `prepare_dataset.py`

Licensed under the [MIT License](LICENSE).
