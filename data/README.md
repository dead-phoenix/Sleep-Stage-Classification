# data/

Not tracked in git (see `.gitignore`) — the dataset was provided as part of a university unit and isn't mine to redistribute.

Expected layout to run the pipeline locally:

```
data/
  train.csv              # Row_ID, Epoch_ID, Subject_ID, Recording_ID, features..., Sleep Stage
  test.csv               # same columns as train except no Sleep Stage
  sample_submission.csv  # Row_ID, Sleep Stage (submission template)
```

`train.csv`: ~126k epochs, 50 subjects, 98 recordings (mostly two nights each), 59 EEG feature columns + identifiers / calibration code; labels are sleep stages `{W, N1, N2, N3, REM}`. `test.csv`: ~69k epochs, 28 subjects, 55 recordings, no labels. Place the CSVs from the unit here before running `FIT5149_Ass2_Notebook.ipynb`.
