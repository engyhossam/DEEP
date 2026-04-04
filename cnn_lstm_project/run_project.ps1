$ErrorActionPreference = "Stop"

$Python = ".\.python\python.exe"

& $Python .\python_pipeline\preprocess_dataset.py --train-limit-per-class 100 --test-limit-per-class 12 --image-size 64 --sequence-length 16 --force
& $Python .\python_pipeline\train_model.py --train-limit-per-class 100 --test-limit-per-class 12 --image-size 64 --sequence-length 16 --epochs 25 --batch-size 8 --validation-size 0.2 --learning-rate 0.001 --weight-decay 0.0001 --hidden-size 128 --feature-dim 128 --encoder simple --use-augmentation
