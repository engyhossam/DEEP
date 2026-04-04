# Human Activity Recognition Project

## Problem Name
Human Activity Recognition from ordered video frame sequences.

## Dataset
- Dataset: UCF101 Top-5 subset already downloaded in the project.
- Selected classes: CricketShot, PlayingGuitar, Punch
- Train videos used before validation split: 300
- Validation split: 20% from the selected training videos
- Test videos used: 36
- Frame size: 64x64
- Frames per video sequence: 16

## Workflow
1. Read the raw train/test CSV files.
2. Select a balanced subset of videos from three activity classes.
3. Extract and resize fixed-length frame sequences in Python using OpenCV.
4. Normalize input frames using mean/std computed from the training set.
5. Train a CNN-LSTM model with a dedicated validation split.
6. Evaluate on the held-out test set and save curves, confusion matrix, and prediction examples.

## Model
- CNN encoder: 3 convolution blocks + adaptive average pooling
- Temporal model: LSTM with hidden size 128
- Classifier: Dropout + fully connected layers

## Split Summary
- Train subset videos: {'CricketShot': 100, 'PlayingGuitar': 100, 'Punch': 100}
- Validation videos: {'CricketShot': 20, 'Punch': 20, 'PlayingGuitar': 20}
- Test videos: {'CricketShot': 12, 'PlayingGuitar': 12, 'Punch': 12}

## Final Results
- Best validation accuracy: 100.00%
- Test accuracy: 88.89%
- Test loss: 0.4166
- Epochs: 25
- Batch size: 8

## Notes
- The model performed best on CricketShot and PlayingGuitar.
- Punch was the hardest class because some clips were visually similar to the other actions.

## Prediction Examples
| # | Video | Actual | Predicted | Confidence | Correct | Preview |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | v_CricketShot_g01_c01.avi | CricketShot | CricketShot | 96.66% | Yes | results/python_cnn_lstm/prediction_examples/01_v_CricketShot_g01_c01_actual_CricketShot_pred_CricketShot.png |
| 2 | v_CricketShot_g01_c02.avi | CricketShot | CricketShot | 95.54% | Yes | results/python_cnn_lstm/prediction_examples/02_v_CricketShot_g01_c02_actual_CricketShot_pred_CricketShot.png |
| 3 | v_CricketShot_g01_c03.avi | CricketShot | CricketShot | 95.52% | Yes | results/python_cnn_lstm/prediction_examples/03_v_CricketShot_g01_c03_actual_CricketShot_pred_CricketShot.png |
| 4 | v_CricketShot_g01_c04.avi | CricketShot | CricketShot | 95.31% | Yes | results/python_cnn_lstm/prediction_examples/04_v_CricketShot_g01_c04_actual_CricketShot_pred_CricketShot.png |
| 5 | v_CricketShot_g01_c05.avi | CricketShot | CricketShot | 95.81% | Yes | results/python_cnn_lstm/prediction_examples/05_v_CricketShot_g01_c05_actual_CricketShot_pred_CricketShot.png |
| 6 | v_CricketShot_g01_c06.avi | CricketShot | CricketShot | 96.17% | Yes | results/python_cnn_lstm/prediction_examples/06_v_CricketShot_g01_c06_actual_CricketShot_pred_CricketShot.png |

## Output Files
- results/python_cnn_lstm/training_curves.png
- results/python_cnn_lstm/confusion_matrix.png
- results/python_cnn_lstm/confusion_matrix.csv
- results/python_cnn_lstm/history.csv
- results/python_cnn_lstm/metrics.json
- results/python_cnn_lstm/predictions.csv
- results/python_cnn_lstm/classification_report.txt
