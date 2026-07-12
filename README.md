# Real-Time Hand Gesture Recognition System

This project uses OpenCV, MediaPipe, TensorFlow/Keras, NumPy, and PyAutoGUI to recognize hand gestures from a webcam and control laptop actions in real time.

## Gestures and actions

| Gesture | Action |
| --- | --- |
| `thumbs_up` | Increase volume |
| `thumbs_down` | Decrease volume |
| `fist` | Play/pause media |
| `right` | Next track or slide |
| `left` | Previous track or slide |
| `palm` | Lock screen |
| `victory` | Take screenshot |
| `pinkie` | Open default web browser |

## Project files

- `collect_data.py` - Capture labeled gesture images from webcam
- `preprocess.py` - Resize and normalize images for training
- `train_model.py` - Train the CNN classifier and save `gesture_model.h5`
- `evaluate_model.py` - Evaluate the saved model with accuracy, precision, recall, F1, and confusion matrix
- `predict.py` - Load the trained model and predict gestures from frames
- `actions.py` - Trigger laptop/system actions from predictions
- `main.py` - Real-time webcam app for gesture control
- `PROJECT_CODE_EXPLANATION.md` - Detailed explanation of what every important project file does

## Setup

1. Create and activate the virtual environment:

```powershell
python -m venv minor_proj6
.\minor_proj6\Scripts\Activate.ps1
```

2. Install dependencies:

```powershell
pip install -r requirements.txt
```

## Example dataset structure

```text
dataset/
|-- raw/
|   |-- thumbs_up/
|   |-- thumbs_down/
|   |-- fist/
|   |-- right/
|   |-- left/
|   |-- palm/
|   |-- victory/
|   `-- pinkie/
`-- processed/
    |-- thumbs_up/
    |-- thumbs_down/
    |-- fist/
    |-- right/
    |-- left/
    |-- palm/
    |-- victory/
    `-- pinkie/
```

## How to run

1. Collect samples for each gesture:

```powershell
python collect_data.py --gesture thumbs_up --samples 200
python collect_data.py --gesture thumbs_down --samples 200
python collect_data.py --gesture fist --samples 200
python collect_data.py --gesture right --samples 200
python collect_data.py --gesture left --samples 200
python collect_data.py --gesture palm --samples 200
python collect_data.py --gesture victory --samples 200
python collect_data.py --gesture pinkie --samples 200
```

2. Preprocess the dataset:

```powershell
python preprocess.py
```

3. Train the model:

```powershell
python train_model.py --epochs 20
```

4. Evaluate the trained model:

```powershell
python evaluate_model.py
```

5. Start real-time gesture control:

```powershell
python main.py --threshold 0.85 --stable-frames 4
```

## Notes

- Keep the background simple and lighting consistent while collecting data.
- Capture multiple hand angles and distances for better accuracy.
- `palm` locks the screen immediately, so test that gesture carefully.
- `victory` saves screenshots in the `screenshots/` folder.
- On some systems, multimedia keys can behave differently depending on the keyboard driver.
