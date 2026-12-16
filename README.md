# Face Detection and Recognition System

A computer-vision project that detects faces with an OpenCV Haar Cascade, collects and prepares face images, trains a CNN (LeNet-style) model with Keras/TensorFlow, and recognises a person from a camera feed.

## Project files

| File | Purpose |
|---|---|
| `COLLECT_DATA.ipynb` | Capture face images from a camera/IP-camera feed |
| `CONSOLIDATED_DATA.ipynb` | Resize, convert to grayscale, and save images + labels |
| `Face_Detection.ipynb` | Preprocess data and train the CNN model |
| `RECOGNISE.ipynb` | Load the trained model and recognise faces live |
| `haarcascade_frontalface_default.xml` | OpenCV Haar Cascade face detector |

## How it works

1. Haar Cascade detects the face region in each frame.
2. Face images are cropped, resized to 100x100, converted to grayscale, and histogram-equalised.
3. A LeNet-style CNN (Conv2D + MaxPooling + Dense, softmax output) is trained on the labelled faces.
4. During recognition, the detected face is preprocessed the same way and the model predicts the person.

## Setup

```bash
pip install -r requirements.txt
jupyter notebook
```

Run the notebooks in order: `COLLECT_DATA` -> `CONSOLIDATED_DATA` -> `Face_Detection` -> `RECOGNISE`.

Before running, set your camera URL (`YOUR_CAMERA_IP`) in `COLLECT_DATA.ipynb` and `RECOGNISE.ipynb`, and update the label names in `RECOGNISE.ipynb` to match your dataset.

## Note

Face image data (`data/images.p`, `data/labels.p`) and the trained model (`final_model.h5`) are not included in this repository for privacy and size reasons. Generate them by running the notebooks with your own dataset.

## Tech stack

Python, OpenCV, NumPy, Matplotlib, scikit-learn, Keras/TensorFlow, Jupyter Notebook
