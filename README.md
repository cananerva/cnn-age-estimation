# Age Estimation from Face Images with a CNN – Live Demo

Team project for the Artificial Neural Networks (Yapay Sinir Ağları) course by Canan Erva Aydın, Zeinour Tsitak and Samira Ece Küçükberber. A MobileNetV2 model, trained with transfer learning on the UTKFace dataset, estimates the age of faces in a live camera feed. Model training and analysis are in the team's main Kaggle notebook; this repository contains two versions of the live demo: a desktop app that runs on a laptop and a phone version that can be added to an iPhone as an app.

**Phone version (live):** https://cananerva.github.io/cnn-age-estimation/

> **Note on language:** This README is in English, but the code comments, variable names, file names and the user interface are in Turkish.

## Files

| File | Description |
|---|---|
| `Yaş Tahmini.app.zip` | Mac app that opens the desktop demo with a double click (unzip it into the project folder first) |
| `app.py` | Desktop demo with a user interface: live demo, model results and project information pages |
| `web/index.html` | The desktop interface page |
| `demo.py` | Fallback demo: camera feed and predictions in a single window (if the interface does not work) |
| `MobileNetV2.keras` | Model trained in the Kaggle notebook (test MAE: 6.36 years) |
| `docs/` | Phone version (GitHub Pages is served from this folder) |
| `mobil_donustur.py` | Converts the model to TensorFlow.js format for the phone version |
| `model_olcum.py` | Measures model size and inference speed on the laptop CPU |
| `requirements.txt` | Required libraries |

## Installation

The model was saved with Keras 3.13.2, so the same Keras version is needed to load it. TensorFlow 2.16.2 supports Python 3.9–3.12, so a separate environment is the easiest option:

```
conda create -n yas python=3.11 -y
conda activate yas
pip install -r requirements.txt
```

On the first run, macOS asks for camera permission for Terminal.

## Running

For the desktop demo, unzip `Yaş Tahmini.app.zip` in the project folder and double-click `Yaş Tahmini`, or run from a terminal:

```
python app.py
```

If Chrome is installed, the demo opens in a separate app window without an address bar; otherwise the default browser is used (`http://127.0.0.1:5050`). Closing the window also stops the program. The space bar starts and stops the camera, and the `f` key toggles full screen.

`Yaş Tahmini.app` uses the `yas` conda environment and must stay inside the project folder; a shortcut can be dragged to the Dock. If something goes wrong, details are written to `yas_tahmini.log`.

Fallback demo (single window):

```
python demo.py
```

Press `q` to quit and `f` to toggle full screen.

## Phone version

In the phone version, the model runs entirely on the phone, inside the browser; no image is sent to any server. Faces are detected with MediaPipe.

1. To convert the model (only needed if the model changes): `python mobil_donustur.py`. The output is written to `docs/model/`.
2. In the repository, go to Settings > Pages and select the `main` branch and the `/docs` folder.
3. Open the published address in Safari on the iPhone and add it as an app with Share > Add to Home Screen.

The conversion can be verified by adding `?test` to the end of the address: the page shows whether the model in the browser gives the same result as the original Keras model in Python.

## Usage notes

- Predictions are shown only when the detected face is 190–220 pixels wide. Outside this range, the screen shows "Biraz yaklaşın" (move closer) or "Biraz uzaklaşın" (move back). The limits are set for a 640×480 camera resolution; the program prints the resolution on start-up.
- Faces are detected with a Haar cascade. Detection is reliable for frontal faces and may be lost as the head turns further to the side.
- Up to two faces are tracked at the same time. A face that is not seen for more than 10 frames is forgotten.
- No images are saved; only live predictions are made.

## Limitations

The model's mean absolute error on the test set is 6.36 years. The error is lowest in the 0–12 and 20–35 age groups and highest above 51, and the model tends to underestimate the age of older faces. In the live demo, distance, lighting and glasses noticeably affect predictions. Details are in the "Demo ve sınırlılıklar" (demo and limitations) and "Bias analizi" (bias analysis) sections of the Kaggle notebook.
