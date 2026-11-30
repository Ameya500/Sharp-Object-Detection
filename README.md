# Sharp Object Detection

An AI-powered computer vision project for detecting potentially
dangerous objects---**knives** and **guns**---in images and video
streams. The project is designed around an object-detection workflow
that can process prerecorded videos, webcam feeds, and RTSP camera
streams, with optional alerting and a FastAPI service.

## Overview

Sharp Object Detection uses a pretrained object-detection model as the
starting point and provides a pipeline for fine-tuning it on a custom
two-class dataset.

The repository includes components for:

-   Dataset preparation and augmentation
-   Model training and evaluation
-   Image/video inference
-   Webcam and RTSP stream processing
-   Detection logging and configurable alerts
-   Model export for optimized inference
-   REST API deployment with FastAPI and Docker

## Detection Classes

  Class ID   Object
  ---------- --------
  0          Knife
  1          Gun

## Model and Training

The training script uses the Ultralytics framework and loads pretrained
weights before training on the project dataset.

The configured training workflow includes:

-   Image size: `1280 × 1280`
-   Epochs: `100`
-   Batch size: `16`
-   Optimizer: `AdamW`
-   Initial learning rate: `0.0001`
-   Early stopping patience: `30`
-   Mixed-precision training: enabled
-   Data augmentation: HSV variation, rotation, scaling, horizontal
    flipping, mosaic and mixup

The training script first looks for `models/pretrained/rtdetr-x.pt`. If
that file is not present, it falls back to `yolov8s.pt`, which
Ultralytics can download.

> **Note:** The selected weights determine the architecture used for a
> particular training run. The repository contains the training pipeline
> and configuration; actual trained weights and measured performance
> depend on running training with the required dataset and environment.

## Project Structure

``` text
Sharp-Object-Detection/
├── alerts/                 # Alert management and notification modules
├── app/                    # Application entry point
├── configs/                # Project, class and inference configuration
├── deployment/
│   ├── api/                # FastAPI application
│   ├── Dockerfile
│   └── docker-compose.yml
├── evaluation/             # Model evaluation and benchmarking
├── inference/              # Video, webcam, RTSP and batch inference
├── models/                 # Model export utilities and model directories
├── training/               # Training script, dataset and hyperparameters
├── utils/                  # Dataset, augmentation, drawing and logging utilities
├── requirements.txt
└── setup.py
```

## Getting Started

### 1. Clone the repository

``` bash
git clone https://github.com/Ameya500/Sharp-Object-Detection.git
cd Sharp-Object-Detection
```

### 2. Create and activate a virtual environment

**Windows**

``` bash
python -m venv venv
venv\Scripts\activate
```

**Linux / macOS**

``` bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

``` bash
pip install --upgrade pip
pip install -r requirements.txt
```

For GPU acceleration, install a PyTorch build compatible with your
installed NVIDIA driver and CUDA environment. Refer to the [official
PyTorch installation
selector](https://pytorch.org/get-started/locally/).

### 4. Prepare the dataset

Arrange the dataset using the directory layout expected by
`training/dataset.yaml`:

``` text
datasets/
└── splits/
    ├── train/
    │   ├── images/
    │   └── labels/
    ├── val/
    │   ├── images/
    │   └── labels/
    └── test/
        ├── images/
        └── labels/
```

The dataset configuration defines two classes:

``` yaml
nc: 2

names:
  0: knife
  1: gun
```

Labels should use the YOLO object-detection annotation format. Update
the dataset paths if your dataset is stored elsewhere.

### 5. Train the model

From the project root, run:

``` bash
python training/train.py
```

The training script saves checkpoints and training outputs under the
`models/trained/` directory. The best checkpoint can then be used for
inference and evaluation.

## Running Detection

### Detect objects in a video

``` bash
python inference/detect_video.py --video path/to/video.mp4 --show
```

Useful options:

``` bash
python inference/detect_video.py --video path/to/video.mp4
python inference/detect_video.py --video path/to/video.mp4 --show
python inference/detect_video.py --video path/to/video.mp4 --no-save
```

The script supports options for selecting model weights, confidence
threshold, display and frame skipping. Run:

``` bash
python inference/detect_video.py --help
```

to view the available command-line arguments.

### Webcam and RTSP inference

The repository also includes dedicated scripts for webcam and RTSP
stream inference:

``` bash
python inference/detect_webcam.py
python inference/detect_rtsp.py --help
```

Configure the camera or RTSP source as required by the script.

## Model Evaluation

Evaluate a trained model on the test split:

``` bash
python evaluation/evaluate.py
```

The evaluation workflow is designed to report:

-   Precision
-   Recall
-   F1 score
-   Mean Average Precision (mAP@50 and mAP@50--95)
-   Confusion matrix
-   Precision-recall and related curves

It also includes an inference benchmark to measure latency and frames
per second (FPS). Actual values are produced when evaluation is run with
a trained checkpoint and the dataset.

## Exporting the Model

The repository provides an export utility for optimized inference
formats.

**Export to ONNX**

``` bash
python models/export_onnx.py --model models/trained/sharp_object_v1/weights/best.pt --format onnx
```

**Export to TensorRT**

``` bash
python models/export_onnx.py --model models/trained/sharp_object_v1/weights/best.pt --format tensorrt
```

TensorRT export requires a compatible NVIDIA GPU and TensorRT
environment.

## REST API

A FastAPI service is included for image and video detection.

Start the API from the project root:

``` bash
uvicorn deployment.api.main:app --host 0.0.0.0 --port 8000
```

Once the service is running, open:

-   API documentation: `http://localhost:8000/docs`
-   Health check: `http://localhost:8000/health`

The API includes endpoints for image detection, video detection, health
status and model information.

## Docker Deployment

Build and start the service using Docker Compose:

``` bash
docker compose -f deployment/docker-compose.yml up --build
```

The API is exposed on port `8000`. The Compose configuration mounts
model, output and configuration directories from the project.

## Alerts and Logging

The project includes an alert-management module with configurable
notification options, including:

-   Email notifications
-   Telegram notifications
-   Sound alerts
-   Detection screenshots
-   Detection logs and cooldown settings

Configure the alert options in `configs/config.yaml` and provide any
required credentials through a secure local configuration or environment
variables. Do not commit API tokens, passwords or other secrets to
GitHub.

## Configuration

The main configuration file is:

``` text
configs/config.yaml
```

It contains settings for:

-   Project paths
-   Model and class information
-   Training parameters
-   Inference confidence and IoU thresholds
-   Frame processing and display settings
-   Alert behavior

The dataset location and class definitions are configured in:

``` text
training/dataset.yaml
configs/classes.yaml
```

## Technologies Used

-   **Python**
-   **PyTorch**
-   **Ultralytics**
-   **YOLO object detection**
-   **OpenCV**
-   **NumPy**
-   **FastAPI**
-   **ONNX Runtime**
-   **TensorRT**
-   **Docker**

## Potential Applications

-   CCTV-based security monitoring
-   Detection of potentially dangerous objects in monitored areas
-   Video surveillance analysis
-   Real-time visual alerting systems

This project is intended as a computer-vision assistance tool. Detection
results should be reviewed by a human and should not be treated as
definitive security decisions.

## Author

**Ameya Achalla**

GitHub: [@Ameya500](https://github.com/Ameya500)

## License

Add a license file to the repository if you intend to distribute or
reuse this project under a specific open-source license.
