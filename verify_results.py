"""Audit the published CSV files against the actual saved data and predictions."""

from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from experiment import CLASSES, FEATURES, LEVELS, METHODS, reconstruction_metrics


def main(root=None):
    root = Path(root) if root else Path(__file__).resolve().parent
    original = pd.read_csv(root / "students.csv")
    results = pd.read_csv(root / "results.csv")
    split = pd.read_csv(root / "split.csv")
    predictions = pd.read_csv(root / "predictions.csv")
    metadata = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    assert 500 <= len(original) <= 1000
    assert list(original.columns) == FEATURES + ["target_class"]
    assert not original.isna().any().any()
    assert set(original.target_class) == set(CLASSES)
    assert original.difficulty.isin([1, 2, 3]).all()
    assert original.time_sec.between(20, 1800).all()
    assert original.attempts.between(1, 10).all()
    assert (original.errors >= 0).all() and (original.errors <= original.attempts).all()
    assert original.hints_used.between(0, 6).all()
    assert set(split.row_id) == set(range(len(original)))
    assert split.row_id.is_unique
    train_idx = split.loc[split.split == "train", "row_id"].to_numpy()
    test_idx = split.loc[split.split == "test", "row_id"].to_numpy()
    assert not set(train_idx) & set(test_idx)
    assert len(results) == 3 * 3 * metadata["repeats"]
    assert set(results.method) == set(METHODS)
    assert set(results.missing_rate) == set(LEVELS)
    assert (results[["mae", "rmse", "runtime_sec"]] >= 0).all().all()
    assert results.accuracy.between(0, 1).all() and results.f1_macro.between(0, 1).all()
    x = original[FEATURES].to_numpy(dtype=float)
    for repeat in range(1, metadata["repeats"] + 1):
        previous = np.zeros_like(x, dtype=bool)
        for level in LEVELS:
            percent = round(level * 100)
            masked = pd.read_csv(root / "missing_data" / f"students_mcar_{percent}_r{repeat}.csv")
            mask = pd.read_csv(root / "missing_data" / f"mask_{percent}_r{repeat}.csv").to_numpy(dtype=bool)
            assert mask.sum() == round(x.size * level)
            assert np.array_equal(mask, masked[FEATURES].isna().to_numpy())
            assert np.all(mask[previous])
            previous = mask
            assert masked.target_class.equals(original.target_class)
            np.testing.assert_array_equal(masked[FEATURES].to_numpy()[~mask], x[~mask])
            block = results[(results.missing_rate == level) & (results["repeat"] == repeat)]
            assert len(block) == 3 and block.mask_sha256.nunique() == 1
            assert (block.n_hidden_test == mask[test_idx].sum()).all()
            if repeat == 1:
                # Direct recomputation using CSV reconstructions, not regenerated fits.
                for method in METHODS:
                    filled = pd.read_csv(root / "imputed_data" / f"students_{method.lower()}_{percent}.csv")
                    assert not filled.isna().any().any()
                    assert filled.target_class.equals(original.target_class)
                    reconstructed = filled[FEATURES].to_numpy(dtype=float)
                    np.testing.assert_array_equal(reconstructed[~mask], x[~mask])
                    measured = reconstruction_metrics(x[test_idx], reconstructed[test_idx], mask[test_idx], np.ones(5))
                    saved = block[block.method == method].iloc[0]
                    np.testing.assert_allclose([measured["mae"], measured["rmse"]],
                                               [saved.mae, saved.rmse], atol=1e-6)
    for _, row in results.iterrows():
        pred = predictions[(predictions.method == row.method) &
                           (predictions.missing_rate == row.missing_rate) &
                           (predictions["repeat"] == row["repeat"])]
        assert len(pred) == len(test_idx) and set(pred.row_id) == set(test_idx)
        np.testing.assert_array_equal(pred.actual.to_numpy(), original.loc[pred.row_id, "target_class"].to_numpy())
        np.testing.assert_allclose(accuracy_score(pred.actual, pred.predicted), row.accuracy, atol=1e-9)
        np.testing.assert_allclose(f1_score(pred.actual, pred.predicted, average="macro", zero_division=0), row.f1_macro, atol=1e-9)
    for image in ["01_imputation_errors", "02_normalized_errors", "03_runtime", "04_classification", "05_errors_by_feature", "06_confusion_matrices"]:
        assert (root / "figures" / f"{image}.png").stat().st_size > 1000
        assert (root / "figures" / f"{image}.svg").stat().st_size > 1000
    print(f"PASS: {len(original)} rows; {len(results)} experiment runs; exact MCAR masks; "
          "unchanged observed cells and targets; recalculated hidden-cell errors and test Accuracy/F1; six figures.")


if __name__ == "__main__":
    main()
