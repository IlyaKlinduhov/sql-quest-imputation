"""Reproducible MCAR imputation experiment for adaptive SQL-quest telemetry.

Run: python experiment.py
The target is never supplied to a scaler or an imputer.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path
from time import perf_counter
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits


FEATURES = ["difficulty", "time_sec", "attempts", "errors", "hints_used"]
CLASSES = ["освоено", "нужна практика", "повторить тему"]
METHODS = ["Median", "KNN", "IterativeRF"]
METHOD_LABELS = {"Median": "Медиана", "KNN": "KNN", "IterativeRF": "Iterative + RF"}
COLORS = {"Median": "#52738c", "KNN": "#148779", "IterativeRF": "#d37b2c"}
LEVELS = [0.10, 0.20, 0.30]
SEED = 42


def generate_students(n_rows: int = 900, seed: int = SEED) -> pd.DataFrame:
    """One independent synthetic student-task session per row, no real people.

    Difficulty is ordinal (1..3). A latent skill and task difficulty jointly
    generate correlated telemetry. Labels imitate a noisy expert rubric.
    """
    if not 500 <= n_rows <= 1000:
        raise ValueError("The specification requires 500..1000 rows.")
    rng = np.random.default_rng(seed)
    difficulty = rng.choice([1, 2, 3], n_rows, p=[0.35, 0.40, 0.25])
    skill = rng.beta(2.2, 2.2, n_rows)
    struggle = np.clip(0.65 - skill + 0.20 * (difficulty - 1), 0.02, 0.95)
    attempts = np.clip(1 + rng.poisson(0.25 + 2.8 * struggle), 1, 10)
    errors = rng.binomial(attempts, np.clip(0.12 + 0.70 * struggle, 0, 0.95))
    hints = np.clip(rng.poisson(0.10 + 2.2 * struggle), 0, 6)
    time_sec = np.round(np.clip(
        35 + 42 * difficulty + 28 * attempts + 16 * errors + 22 * hints
        - 35 * skill + rng.normal(0, 20, n_rows), 20, 1800), 2)

    # Synthetic expert score: more effort/errors/hints imply more practice.
    # Time is adjusted for task difficulty. Noise imitates imperfect annotation.
    score = (0.65 * (attempts - 1) + 0.75 * errors + 0.50 * hints
             + 0.45 * np.maximum(time_sec / (60 + 60 * difficulty) - 1, 0)
             + rng.normal(0, 0.25, n_rows))
    labels = np.select([score <= 1.5, score <= 3.5], CLASSES[:2], default=CLASSES[2])
    return pd.DataFrame({
        "difficulty": difficulty, "time_sec": time_sec, "attempts": attempts,
        "errors": errors, "hints_used": hints, "target_class": labels,
    })


def make_mcar_masks(shape: tuple[int, int], seed: int) -> dict[float, np.ndarray]:
    """Uniform cell sampling independent of values/labels (fixed-size MCAR).

    One random permutation per repeat gives nested 10/20/30% masks. Every
    method sees exactly the same mask. Percentages apply to five X columns.
    """
    rng = np.random.default_rng(seed)
    order = rng.permutation(np.prod(shape))
    masks = {}
    for level in LEVELS:
        mask = np.zeros(np.prod(shape), dtype=bool)
        mask[order[:round(level * mask.size)]] = True
        masks[level] = mask.reshape(shape)
    return masks


def build_imputer(method: str, seed: int):
    if method == "Median":
        return SimpleImputer(strategy="median")
    if method == "KNN":
        return KNNImputer(n_neighbors=5, weights="distance", metric="nan_euclidean")
    if method == "IterativeRF":
        return IterativeImputer(
            estimator=RandomForestRegressor(
                n_estimators=60, max_depth=10, min_samples_leaf=3,
                random_state=seed, n_jobs=1,
            ),
            initial_strategy="median", max_iter=10, tol=1e-3,
            random_state=seed, sample_posterior=False,
        )
    raise ValueError(f"Unknown method: {method}")


def reconstruction_metrics(truth, reconstructed, mask, scale):
    """Score ONLY the hidden cells, never unchanged observed cells."""
    if not mask.any():
        raise ValueError("Cannot evaluate a mask without hidden cells.")
    residuals = reconstructed - truth
    hidden = residuals[mask]
    normalized = (residuals / scale)[mask]
    return {
        "mae": float(np.mean(np.abs(hidden))),
        "rmse": float(np.sqrt(np.mean(hidden ** 2))),
        "nmae": float(np.mean(np.abs(normalized))),
        "nrmse": float(np.sqrt(np.mean(normalized ** 2))),
    }


def classifier():
    return DecisionTreeClassifier(
        max_depth=5, min_samples_leaf=8, criterion="gini", random_state=SEED,
    )


def csv_write(frame, path):
    # BOM lets Excel on Windows recognize Russian class names correctly.
    frame.to_csv(path, index=False, encoding="utf-8-sig", float_format="%.10g")


def run_experiment(output_dir: Path, n_rows: int = 900, repeats: int = 5):
    if repeats < 2:
        raise ValueError("Use at least two repeats to estimate mask variability.")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for name in ["missing_data", "imputed_data", "figures"]:
        (output_dir / name).mkdir(exist_ok=True)

    data = generate_students(n_rows)
    csv_write(data, output_dir / "students.csv")
    x = data[FEATURES].to_numpy(dtype=float)
    y = data.target_class.to_numpy()
    train_idx, test_idx = train_test_split(
        np.arange(n_rows), test_size=0.20, stratify=y, random_state=SEED,
    )
    split = np.full(n_rows, "train", dtype=object)
    split[test_idx] = "test"
    csv_write(pd.DataFrame({"row_id": np.arange(n_rows), "split": split}), output_dir / "split.csv")
    clean_model = classifier().fit(x[train_idx], y[train_idx])
    clean_pred = clean_model.predict(x[test_idx])
    baseline = {
        "method": "CompleteData", "accuracy": accuracy_score(y[test_idx], clean_pred),
        "f1_macro": f1_score(y[test_idx], clean_pred, average="macro", zero_division=0),
        "f1_weighted": f1_score(y[test_idx], clean_pred, average="weighted", zero_division=0),
        "n_train": len(train_idx), "n_test": len(test_idx),
    }
    csv_write(pd.DataFrame([baseline]), output_dir / "baseline.csv")

    records, per_feature, predictions, masks_info = [], [], [], []
    for repeat in range(repeats):
        mask_seed = 1000 + repeat
        masks = make_mcar_masks(x.shape, mask_seed)
        for level, mask in masks.items():
            percent = round(100 * level)
            incomplete = x.copy()
            incomplete[mask] = np.nan
            damaged = data.copy()
            damaged[FEATURES] = incomplete
            csv_write(damaged, output_dir / "missing_data" / f"students_mcar_{percent}_r{repeat+1}.csv")
            csv_write(pd.DataFrame(mask.astype(int), columns=FEATURES),
                      output_dir / "missing_data" / f"mask_{percent}_r{repeat+1}.csv")
            mask_digest = hashlib.sha256(mask.tobytes()).hexdigest()
            masks_info.append({
                "repeat": repeat + 1, "mask_seed": mask_seed, "missing_rate": level,
                "n_hidden_all": int(mask.sum()), "n_hidden_train": int(mask[train_idx].sum()),
                "n_hidden_test": int(mask[test_idx].sum()), "mask_sha256": mask_digest,
            })
            # Scaling is fitted on OBSERVED TRAINING entries only. NaNs stay NaNs.
            scaler = StandardScaler()
            z_train = scaler.fit_transform(incomplete[train_idx])
            z_test = scaler.transform(incomplete[test_idx])
            assert np.isfinite(scaler.scale_).all() and (scaler.scale_ > 0).all()
            for method in METHODS:
                imputer = build_imputer(method, SEED + repeat)
                started = perf_counter()
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always", ConvergenceWarning)
                    train_filled = imputer.fit_transform(z_train)
                    fit_seconds = perf_counter() - started
                    transform_started = perf_counter()
                    test_filled = imputer.transform(z_test)
                    transform_seconds = perf_counter() - transform_started
                reconstruction_train = scaler.inverse_transform(train_filled)
                reconstruction_test = scaler.inverse_transform(test_filled)
                # Restore observed cells exactly (avoid floating point round trips).
                reconstruction_train[~mask[train_idx]] = x[train_idx][~mask[train_idx]]
                reconstruction_test[~mask[test_idx]] = x[test_idx][~mask[test_idx]]
                metrics = reconstruction_metrics(x[test_idx], reconstruction_test, mask[test_idx], scaler.scale_)
                # Supplement: all artificially hidden cells, including training cells.
                all_filled = x.copy()
                all_filled[train_idx] = reconstruction_train
                all_filled[test_idx] = reconstruction_test
                all_metrics = reconstruction_metrics(x, all_filled, mask, scaler.scale_)
                model_started = perf_counter()
                tree = classifier().fit(reconstruction_train, y[train_idx])
                pred = tree.predict(reconstruction_test)
                classifier_seconds = perf_counter() - model_started
                row = {
                    "method": method, "missing_rate": level, "repeat": repeat + 1,
                    "mask_seed": mask_seed, "model_seed": SEED + repeat,
                    **metrics, "mae_all_hidden": all_metrics["mae"],
                    "rmse_all_hidden": all_metrics["rmse"],
                    "fit_time_sec": fit_seconds, "transform_time_sec": transform_seconds,
                    "runtime_sec": fit_seconds + transform_seconds,
                    "classifier_time_sec": classifier_seconds,
                    "accuracy": accuracy_score(y[test_idx], pred),
                    "f1_macro": f1_score(y[test_idx], pred, average="macro", zero_division=0),
                    "f1_weighted": f1_score(y[test_idx], pred, average="weighted", zero_division=0),
                    "n_hidden_test": int(mask[test_idx].sum()), "n_hidden_all": int(mask.sum()),
                    "n_train": len(train_idx), "n_test": len(test_idx),
                    "n_iter": getattr(imputer, "n_iter_", 0),
                    "convergence_warning": any(isinstance(w.message, ConvergenceWarning) for w in caught),
                    "mask_sha256": mask_digest,
                }
                records.append(row)
                for j, feature in enumerate(FEATURES):
                    selected = mask[test_idx, j]
                    if not selected.any():
                        continue
                    residual = reconstruction_test[selected, j] - x[test_idx][selected, j]
                    per_feature.append({
                        "method": method, "missing_rate": level, "repeat": repeat + 1,
                        "feature": feature, "n_hidden_test": int(selected.sum()),
                        "mae": np.abs(residual).mean(), "rmse": np.sqrt(np.mean(residual ** 2)),
                        "nmae": np.abs(residual).mean() / scaler.scale_[j],
                        "nrmse": np.sqrt(np.mean(residual ** 2)) / scaler.scale_[j],
                    })
                for row_id, actual, predicted in zip(test_idx, y[test_idx], pred):
                    predictions.append({"row_id": int(row_id), "method": method,
                                        "missing_rate": level, "repeat": repeat + 1,
                                        "actual": actual, "predicted": predicted})
                # One complete example per method/level; all masks are saved above.
                if repeat == 0:
                    restored = data.copy()
                    restored[FEATURES] = all_filled
                    csv_write(restored, output_dir / "imputed_data" / f"students_{method.lower()}_{percent}.csv")
                print(f"repeat={repeat+1} MCAR={percent}% {method:11} "
                      f"MAE={metrics['mae']:.3f} RMSE={metrics['rmse']:.3f} "
                      f"F1={row['f1_macro']:.3f} time={row['runtime_sec']:.3f}s", flush=True)

    results = pd.DataFrame(records)
    csv_write(results, output_dir / "results.csv")
    features_frame = pd.DataFrame(per_feature)
    predictions_frame = pd.DataFrame(predictions)
    csv_write(features_frame, output_dir / "results_per_feature.csv")
    csv_write(predictions_frame, output_dir / "predictions.csv")
    csv_write(pd.DataFrame(masks_info), output_dir / "masks_summary.csv")
    aggregate_columns = ["mae", "rmse", "nmae", "nrmse", "runtime_sec", "accuracy", "f1_macro", "f1_weighted"]
    summary = results.groupby(["missing_rate", "method"], sort=False)[aggregate_columns].agg(["mean", "std"])
    summary.columns = [f"{metric}_{statistic}" for metric, statistic in summary.columns]
    summary = summary.reset_index()
    csv_write(summary, output_dir / "results_summary.csv")
    metadata = {
        "n_rows": n_rows, "n_features": 5, "n_train": len(train_idx), "n_test": len(test_idx),
        "repeats": repeats, "levels": LEVELS, "data_seed": SEED, "split_seed": SEED,
        "mask_seeds": list(range(1000, 1000 + repeats)),
        "classes": data.target_class.value_counts().to_dict(), "python": platform.python_version(),
        "packages": {p: importlib.metadata.version(p) for p in ["numpy", "pandas", "scikit-learn", "matplotlib", "scipy", "threadpoolctl"]},
        "timing": "perf_counter; imputer fit_transform(train) + transform(test); excludes scaler/classifier; single-thread CPU",
        "metric_scope": "Primary: artificially hidden TEST cells only. *_all_hidden: hidden train+test cells.",
        "normalization": "Observed training standard deviation from StandardScaler for each feature.",
        "data_sha256": hashlib.sha256((output_dir / "students.csv").read_bytes()).hexdigest(),
        "n_convergence_warnings": int(results.convergence_warning.sum()),
    }
    (output_dir / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    make_plots(data, results, summary, features_frame, predictions_frame, baseline, output_dir)
    write_summary(summary, baseline, metadata, output_dir)
    return results


def make_plots(data, results, summary, feature_results, predictions, baseline, out):
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 11,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": 0.18, "figure.facecolor": "white",
        "savefig.facecolor": "white", "axes.axisbelow": True,
    })

    def save(fig, name):
        fig.savefig(out / "figures" / f"{name}.png", dpi=150, bbox_inches="tight")
        fig.savefig(out / "figures" / f"{name}.svg", bbox_inches="tight")
        plt.close(fig)

    def metric_panel(ax, metric, ylabel, title):
        for method in METHODS:
            s = summary[summary.method == method].sort_values("missing_rate")
            ax.errorbar(s.missing_rate * 100, s[f"{metric}_mean"], yerr=s[f"{metric}_std"],
                        marker="o", markersize=4, capsize=3, linewidth=1.6,
                        color=COLORS[method], label=METHOD_LABELS[method])
        ax.set(xticks=[10, 20, 30], xlabel="Доля пропусков MCAR, %", ylabel=ylabel, title=title)

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.2), layout="constrained")
    metric_panel(axes[0], "mae", "MAE", "Ошибка восстановления: MAE")
    metric_panel(axes[1], "rmse", "RMSE", "Ошибка восстановления: RMSE")
    axes[0].legend(fontsize=8)
    fig.suptitle(f"Скрытые ячейки теста; среднее ± SD по {results['repeat'].nunique()} маскам", fontsize=10)
    save(fig, "01_imputation_errors")

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.2), layout="constrained")
    metric_panel(axes[0], "nmae", "NMAE, доли σ train", "Нормированная MAE")
    metric_panel(axes[1], "nrmse", "NRMSE, доли σ train", "Нормированная RMSE")
    axes[0].legend(fontsize=8)
    fig.suptitle("Нормирование учитывает разный масштаб признаков", fontsize=10)
    save(fig, "02_normalized_errors")

    fig, ax = plt.subplots(figsize=(6.1, 3.2), layout="constrained")
    metric_panel(ax, "runtime_sec", "Время, с (логарифмическая шкала)", "Время импутации: обучение + тест")
    ax.set_yscale("log")
    ax.legend(fontsize=8)
    save(fig, "03_runtime")

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.2), layout="constrained")
    for ax, metric, title in zip(axes, ["accuracy", "f1_macro"], ["Accuracy", "F1 macro"]):
        metric_panel(ax, metric, title, title)
        ax.axhline(baseline[metric], color="#484848", ls="--", linewidth=1.2, label="Без пропусков")
        ax.set_ylim(0, 1.02)
    axes[0].legend(fontsize=7)
    fig.suptitle(f"DecisionTreeClassifier: одни и те же {baseline['n_test']} тестовых строк", fontsize=10)
    save(fig, "04_classification")

    fig, axes = plt.subplots(1, 3, figsize=(8.0, 3.3), layout="constrained")
    for ax, level in zip(axes, LEVELS):
        table = feature_results[feature_results.missing_rate == level].pivot_table(
            index="method", columns="feature", values="nrmse", aggfunc="mean").reindex(index=METHODS, columns=FEATURES)
        ax.grid(False)
        ax.imshow(table.to_numpy(), cmap="YlGnBu", vmin=0, vmax=1.6, aspect="auto")
        ax.set(xticks=range(5), xticklabels=FEATURES, yticks=range(3),
               yticklabels=[METHOD_LABELS[m] for m in METHODS], title=f"MCAR {round(level*100)}%")
        ax.tick_params(axis="x", labelrotation=60, labelsize=7)
        ax.tick_params(axis="y", labelsize=7)
        for i in range(3):
            for j in range(5):
                value = table.iloc[i, j]
                ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=8,
                        color="white" if value > 0.9 else "#172b39")
    fig.suptitle("NRMSE по признакам: меньше - лучше", fontsize=10)
    save(fig, "05_errors_by_feature")

    fig, axes = plt.subplots(1, 3, figsize=(8.2, 3.4), layout="constrained")
    short_labels = ["Освоено", "Практика", "Повторить"]
    for ax, method in zip(axes, METHODS):
        selected = predictions[(predictions.method == method) & (predictions.missing_rate == 0.30) & (predictions["repeat"] == 1)]
        cm = confusion_matrix(selected.actual, selected.predicted, labels=CLASSES)
        ax.grid(False)
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=100)
        ax.set(xticks=range(3), xticklabels=short_labels, yticks=range(3), yticklabels=short_labels,
               title=METHOD_LABELS[method], xlabel="Прогноз")
        ax.tick_params(axis="x", labelrotation=35, labelsize=7)
        ax.tick_params(axis="y", labelsize=7)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=9,
                        color="white" if cm[i, j] > 55 else "#172b39")
    axes[0].set_ylabel("Истинный класс")
    fig.suptitle(f"Матрицы ошибок: MCAR 30%, первая маска, {baseline['n_test']} строк", fontsize=10)
    save(fig, "06_confusion_matrices")


def write_summary(summary, baseline, metadata, out):
    lines = ["# Результаты эксперимента", "",
             "Синтетическая телеметрия адаптивного SQL-квеста. "
             f"{metadata['n_rows']} строк, {metadata['n_train']}/{metadata['n_test']} train/test, "
             f"{metadata['repeats']} повторов масок MCAR.", "",
             f"Без пропусков: Accuracy = {baseline['accuracy']:.3f}, F1 macro = {baseline['f1_macro']:.3f}.", "",
             "Основные MAE/RMSE рассчитаны исключительно по искусственно скрытым ячейкам теста. "
             "Общие MAE/RMSE объединяют разные единицы измерения, поэтому для сравнения признаков "
             "приведены NMAE/NRMSE и отдельная таблица ошибок по признакам.", "",
             "| MCAR | Метод | MAE | RMSE | NRMSE | Время, с | Accuracy | F1 macro |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for _, r in summary.sort_values(["missing_rate", "method"]).iterrows():
        lines.append(f"| {r.missing_rate:.0%} | {METHOD_LABELS[r.method]} | {r.mae_mean:.3f} | "
                     f"{r.rmse_mean:.3f} | {r.nrmse_mean:.3f} | {r.runtime_sec_mean:.4f} | "
                     f"{r.accuracy_mean:.3f} | {r.f1_macro_mean:.3f} |")
    lines += ["", "В таблице приведены средние по маскам. Стандартные отклонения сохранены в results_summary.csv. "
              "SD описывает изменчивость масок и seed леса при фиксированных данных и тесте; это не доверительный интервал.", ""]
    for level in LEVELS:
        s = summary[summary.missing_rate == level]
        recovery = s.loc[s.nrmse_mean.idxmin()]
        downstream = s.loc[s.f1_macro_mean.idxmax()]
        lines.append(f"При MCAR {level:.0%} минимальная средняя NRMSE у {METHOD_LABELS[recovery.method]} "
                     f"({recovery.nrmse_mean:.3f}), максимальная средняя F1 macro у "
                     f"{METHOD_LABELS[downstream.method]} ({downstream.f1_macro_mean:.3f}).")
    lines += ["", f"IterativeImputer выдал предупреждение о недостижении критерия ранней остановки "
              f"в {metadata['n_convergence_warnings']} запусках. Использован результат после max_iter=10; "
              "это ограничение вычислительного бюджета, а не утверждение о сходимости.", "",
              "Данные и разметка синтетические. Метки созданы условной экспертной формулой; "
              "результаты подтверждают работу методики и не доказывают качество на реальных студентах. "
              "Гиперпараметры фиксированы заранее, по тесту не подбирались. "
              "Время зависит от компьютера и фоновой нагрузки.", ""]
    (out / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--rows", type=int, default=900)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run_experiment(args.output_dir, args.rows, args.repeats)


if __name__ == "__main__":
    main()
