# Data audit: example_dirty.csv

477 rows, 32 columns, 6 findings.

## [HIGH] target_leakage

post_outcome_flag alone separates the classes (AUC 0.972)

**Fix:** check when this field is recorded; if after the outcome, remove it

```json
{
 "column": "post_outcome_flag",
 "single_feature_auc": 0.9719
}
```

## [MED] missing_values

compactness_error: 9.9% missing

**Fix:** impute inside the training pipeline (fit on train only) or drop the column

```json
{
 "column": "compactness_error",
 "rate": 0.0985
}
```

## [MED] missing_values

mean_radius: 9.0% missing

**Fix:** impute inside the training pipeline (fit on train only) or drop the column

```json
{
 "column": "mean_radius",
 "rate": 0.0901
}
```

## [MED] missing_values

mean_concavity: 9.0% missing

**Fix:** impute inside the training pipeline (fit on train only) or drop the column

```json
{
 "column": "mean_concavity",
 "rate": 0.0901
}
```

## [MED] duplicates

102 rows share identical features (51 groups, 0 with conflicting labels)

**Fix:** drop exact duplicates before splitting; review conflicting labels

```json
{
 "groups": [
  [
   28,
   302
  ],
  [
   50,
   285
  ],
  [
   147,
   325
  ],
  [
   74,
   369
  ],
  [
   248,
   283
  ],
  [
   6,
   128
  ],
  [
   221,
   444
  ],
  [
   290,
   429
  ],
  [
   123,
   273
  ],
  [
   51,
   450
  ]
 ],
 "conflicting_groups": []
}
```

## [MED] label_noise

18 rows (4.2%) have labels the model confidently disagrees with

**Fix:** send these rows for review before training

```json
{
 "rows": [
  23,
  53,
  64,
  78,
  102,
  132,
  147,
  168,
  214,
  252,
  280,
  334,
  401,
  407,
  419,
  433,
  442,
  469
 ]
}
```
