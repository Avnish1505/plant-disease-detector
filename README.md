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

- **Dataset**: 28 images total in `dataset/`, split across 3 class folders:
  - `Tomato___Early_blight` — 8 images
  - `Tomato___Healthy` — 13 images
  - `Tomato___Leaf_Mold` — 7 images
- **Classes**: exactly the 3 above, as recorded in `label_map.json`:
  `{"0": "Tomato___Early_blight", "1": "Tomato___Healthy", "2": "Tomato___Leaf_Mold"}`.
  All images are tomato leaves — there is no potato or pepper data in this
  repository, regardless of what the app's sidebar currently says (see
  [Known limitations](#known-limitations)).
- **Model architecture**: a small CNN defined in `train_model.py` — two
  Conv2D + MaxPooling2D blocks (32 then 64 filters), a Flatten, a 128-unit
  Dense/ReLU layer, 50% Dropout, and a softmax output layer sized to the
  number of classes in `label_map.json`. Trained with the Adam optimizer,
  categorical cross-entropy loss, batch size 32, for 10 epochs.
- **Accuracy / precision / recall / F1**: not yet measured. `train_model.py`
  does not compute or save any evaluation metrics beyond what Keras prints
  to the console during training, and no results file exists in this repo.
  **TODO: add an evaluation step (e.g. a classification report on the held-out
  test set) and record the numbers here.**
- **Trained model file**: not present in this repository. `models/` exists
  but is empty; `*.h5` files are gitignored. You must run `train_model.py`
  yourself before the app can make any predictions — see
  [Setup and run](#setup-and-run).

## Architecture

Pipeline, in the order the code actually runs it:

1. **Image upload** — `app.py` (Streamlit `file_uploader`) writes the
   uploaded file to `uploads/`.
2. **Enhancement** — `image_enhancer.py`'s `enhance_image()` reloads the
   image, resizes it to 256x256, denoises it with
   `cv2.fastNlMeansDenoisingColored`, sharpens it with a fixed 3x3
   convolution kernel, and writes the result to `enhanced_image.jpg`.
3. **Preprocessing** — `predict_disease.py` reloads `enhanced_image.jpg`,
   resizes it to 128x128 (the size the model was trained on), scales pixel
   values to `[0, 1]`, converts it to an array, and adds a batch dimension.
4. **CNN inference** — `predict_disease.py` loads
   `models/plant_disease_model.h5` (produced by `train_model.py`) once at
   import time and calls `model.predict()` on the preprocessed image.
5. **Suggestion lookup** — `suggestions.py`'s `get_suggestion()` maps the
   predicted class name to a hardcoded care-suggestion string.

`app.py` then displays the predicted class and the suggestion, and
optionally deletes the uploaded file and `enhanced_image.jpg` afterward.

Note: step 4's class-name mapping is currently inconsistent with
`label_map.json` — see [Known limitations](#known-limitations). This affects
what label 5 shows the user, not the pipeline shape described above.

## Setup and run

These commands are runnable against this repository as it currently stands,
with the caveats called out inline.

```bash
git clone <this-repo-url>
cd plant-disease-detector

python3 -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate

pip install -r requirements.txt
pip install scikit-learn      # required by prepare_dataset.py but missing
                               # from requirements.txt — see Known limitations

python prepare_dataset.py     # reads dataset/, writes label_map.json and
                               # X_train.npy / X_test.npy / y_train.npy / y_test.npy
python train_model.py         # trains the CNN, writes models/plant_disease_model.h5

streamlit run app.py
```

Explicit failure mode: `app.py` imports `predict_disease.py`, which loads
`models/plant_disease_model.h5` at import time. If you run
`streamlit run app.py` before `train_model.py` has produced that file, the
app will fail immediately on startup with a file-not-found error. The
trained model is gitignored and is never present in a fresh clone — you
must train it locally.

## Project structure

```
.
├── app.py                  Streamlit UI: upload, trigger prediction, show result
├── image_enhancer.py       Denoise/sharpen/resize a leaf image before inference
├── predict_disease.py      Loads the trained model, preprocesses, infers, looks up a suggestion
├── prepare_dataset.py      Builds label_map.json and train/test .npy arrays from dataset/
├── train_model.py          Defines and trains the CNN, saves models/plant_disease_model.h5
├── suggestions.py          Static dict mapping a disease name to a care-suggestion string
├── label_map.json          Index-to-class-name mapping generated by prepare_dataset.py
├── requirements.txt        Pip dependencies (incomplete — see Known limitations)
├── dataset/                28 labeled tomato leaf images in 3 class subfolders
│   ├── Tomato___Early_blight/
│   ├── Tomato___Healthy/
│   └── Tomato___Leaf_Mold/
├── models/                 Empty; train_model.py writes plant_disease_model.h5 here (gitignored)
├── uploads/                Runtime storage for images uploaded via the Streamlit UI
├── templates/index.html    Empty, unused — leftover from an earlier, non-Streamlit version
├── tempCodeRunnerFile.py   Empty leftover file from a VS Code extension; not part of the pipeline
├── enhanced_image.jpg      Leftover output artifact from a previous manual run
├── img1.jpg                Leftover sample image, not referenced by any code
├── X_train.npy / X_test.npy / y_train.npy / y_test.npy   Prepared arrays from prepare_dataset.py
├── .gitignore              Excludes venv/, caches, *.h5/*.keras/*.pkl, logs, etc.
└── docs/screenshot.png     Referenced at the top of this README (add your own screenshot)
```

## Known limitations

This is a small, early-stage prototype. Read this section before trusting
any output from the app.

- **Tiny dataset.** 28 images across 3 classes (as few as 7 for Leaf Mold)
  is far too small for a CNN trained from scratch to learn a generalizable
  notion of "disease" versus "background" or "photo source." With a
  20% test split, the held-out set for the smallest class is only 1–2
  images, so any accuracy number this model produces would not be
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
- **Class-name mismatch bug.** `predict_disease.py` hardcodes
  `class_names = ["Bacterial Spot", "Early Blight", "Healthy", "Late Blight"]`
  — four names, in an order and vocabulary that do not match the three
  classes the model is actually trained on, as recorded in
  `label_map.json` (`Tomato___Early_blight`, `Tomato___Healthy`,
  `Tomato___Leaf_Mold`). `suggestions.py` keys off the same wrong list.
  Concretely: model output index 0 is `Tomato___Early_blight` per
  `label_map.json`, but `predict_disease.py` will report it to the user as
  "Bacterial Spot" — a class that does not exist in this dataset at all.
  Until this mapping is fixed to read from `label_map.json`, predictions
  shown to the user will very likely carry the wrong label. See the
  discrepancy list reported alongside this README for the full detail.
- **Not a substitute for an agronomist.** This is a decision-support
  prototype. It should not be used as the sole basis for destroying
  plants, applying pesticides or fungicides, or any other consequential
  agricultural decision. The suggestions in `suggestions.py` are static,
  generic strings — not tailored to soil, climate, growth stage, or local
  regulations — and have not been reviewed by an agronomist.
- **Assorted repo cruft.** `templates/index.html` is empty and unused
  (leftover from what looks like an earlier Flask-based version),
  `tempCodeRunnerFile.py` is empty editor leftover, and `enhanced_image.jpg`
  / `uploads/*` are runtime artifacts from previous manual test runs rather
  than intentional fixtures. None of this affects the pipeline described
  above, but it should be cleaned up.

## Roadmap

- Fix `predict_disease.py` to derive its class list from `label_map.json`
  instead of a separate, currently-wrong hardcoded list.
- Add `scikit-learn` to `requirements.txt`.
- Grow the dataset per class substantially, and add real field-condition
  photos, not only curated ones.
- Add an evaluation script that computes accuracy/precision/recall/F1 on a
  held-out set and writes the results to a file this README can then cite.
- Add a confidence threshold / out-of-distribution rejection path instead
  of always forcing a prediction into one of the trained classes.
- Remove or properly gitignore runtime/test artifacts (`uploads/`,
  `enhanced_image.jpg`, `tempCodeRunnerFile.py`, `templates/index.html`).
- Have `suggestions.py` content reviewed and expanded by someone with
  agronomy expertise before using it as real advice.

## Tech stack and license

- Python (the committed dependency set targets Python 3.9)
- [Streamlit](https://streamlit.io/) — web UI
- [TensorFlow / Keras](https://www.tensorflow.org/) — CNN definition, training, inference
- [OpenCV](https://opencv.org/) (`opencv-python`) — image loading, denoising, sharpening, resizing
- [NumPy](https://numpy.org/) — array handling
- [scikit-learn](https://scikit-learn.org/) — train/test split in `prepare_dataset.py`
  (currently missing from `requirements.txt`; see Known limitations)

No `LICENSE` file is present in this repository. Until one is added, the
code defaults to standard copyright with all rights reserved.
**TODO: choose and add a license.**
