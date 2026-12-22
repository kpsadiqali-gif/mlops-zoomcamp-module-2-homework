# MLOps Zoomcamp - Module 2 Homework

This repository contains the completed Module 2 experiment-tracking homework
and the execution results from the local MLflow server.

## Answers

| Question | Answer |
|---|---:|
| Q1: MLflow version | 2.17.2 |
| Q2: Files saved by preprocessing | 4 |
| Q3: `min_samples_split` | 2 |
| Q4: Additional server option | `--default-artifact-root` |
| Q5: Best validation RMSE | 5.335419588556921 |
| Q6: Best test RMSE | 5.567408012462019 |

## Files

- `homework/preprocess_data.py` - creates training, validation, test, and
  vectorizer pickle files.
- `homework/train.py` - enables MLflow autologging and logs the validation run.
- `homework/hpo.py` - logs hyperparameters and validation RMSE for each trial.
- `homework/register_model.py` - evaluates the top five HPO runs and registers
  the model with the lowest test RMSE.
- `homework.ipynb` - executed notebook with the complete output.
