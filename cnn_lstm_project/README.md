# CNN-LSTM Human Activity Recognition

This folder contains a complete Python project for human activity recognition using a CNN-LSTM model in PyTorch.

## Problem
The model classifies short video sequences into:
- CricketShot
- PlayingGuitar
- Punch

## Project Structure
- `python_pipeline/preprocess_dataset.py`: prepares the frame sequences
- `python_pipeline/train_model.py`: trains and evaluates the model
- `data/python_sequences/`: cached processed sequences for fast training
- `results/python_cnn_lstm/`: saved model and evaluation outputs
- `report.md`: short report

## How To Run
Open PowerShell inside `cnn_lstm_project` and run:

```powershell
python python_pipeline\train_model.py --train-limit-per-class 100 --test-limit-per-class 12 --image-size 64 --sequence-length 16 --epochs 25 --batch-size 8 --validation-size 0.2 --learning-rate 0.001 --weight-decay 0.0001 --hidden-size 128 --feature-dim 128 --encoder simple --use-augmentation
```

If you want to regenerate the cached sequences first:

```powershell
python python_pipeline\preprocess_dataset.py --train-limit-per-class 100 --test-limit-per-class 12 --image-size 64 --sequence-length 16 --force
```

## Main Output Files
- `results/python_cnn_lstm/best_model.pt`
- `results/python_cnn_lstm/metrics.json`
- `results/python_cnn_lstm/training_curves.png`
- `results/python_cnn_lstm/confusion_matrix.png`
- `results/python_cnn_lstm/classification_report.txt`

## Final Result
- Best stable test accuracy: 88.89%
- Test loss: 0.4166
