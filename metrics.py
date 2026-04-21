import csv
from math import ceil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

EXPERIMENTS = {
    "DeblurDiff": {
        "PSNR": 23.7256,
        "SSIM": 0.7141,
        "LPIPS": 0.2276,
        "NIQE": 3.2040,
        "MUSIQ": 62.3355,
        "MANIQA": 0.3642,
        "CLIP-IQA": 0.4727,
    },
    "FP16": {
        "PSNR": 23.7248,
        "SSIM": 0.7142,
        "LPIPS": 0.2278,
        "NIQE": 3.2082,
        "MUSIQ": 62.3321,
        "MANIQA": 0.3647,
        "CLIP-IQA": 0.4733,
    },
    "DeepCache": {
        "PSNR": 23.7338,
        "SSIM": 0.7148,
        "LPIPS": 0.2259,
        "NIQE": 3.1800,
        "MUSIQ": 62.5827,
        "MANIQA": 0.3666,
        "CLIP-IQA": 0.4749,
    },
    "StepLoss": {
        "PSNR": 24.0683,
        "SSIM": 0.7288,
        "LPIPS": 0.2240,
        "NIQE": 3.6734,
        "MUSIQ": 60.9275,
        "MANIQA": 0.3783,
        "CLIP-IQA": 0.4784,
    },
    "A-FloPS": {
        "PSNR": 24.3816,
        "SSIM": 0.7392,
        "LPIPS": 0.2220,
        "NIQE": 3.9817,
        "MUSIQ": 52.5123,
        "MANIQA": 0.3064,
        "CLIP-IQA": 0.3760
    }
}


# Used only to decide which direction is better in the subplot titles.
METRIC_PREFERENCE = {
    "PSNR": "higher",
    "SSIM": "higher",
    "LPIPS": "lower",
    "NIQE": "lower",
    "MUSIQ": "higher",
    "MANIQA": "higher",
    "CLIP-IQA": "higher",
}


def collect_metric_names(experiments):
    metric_names = []
    for metrics in experiments.values():
        for metric_name in metrics:
            if metric_name not in metric_names:
                metric_names.append(metric_name)
    return metric_names


def values_for_metric(experiments, metric_name):
    model_names = list(experiments.keys())
    values = []
    for model_name in model_names:
        metric_value = experiments[model_name].get(metric_name, np.nan)
        values.append(metric_value)
    return model_names, np.array(values, dtype=float)


def best_label(metric_name, values):
    valid_mask = ~np.isnan(values)
    if not np.any(valid_mask):
        return "no data"

    valid_values = values[valid_mask]
    preference = METRIC_PREFERENCE.get(metric_name, "higher")
    best_value = np.nanmax(valid_values) if preference == "higher" else np.nanmin(valid_values)
    return f"best: {best_value:.4f} ({preference} is better)"


def normalize_metric_values(metric_name, values):
    normalized = np.full_like(values, np.nan, dtype=float)
    valid_mask = ~np.isnan(values)
    if not np.any(valid_mask):
        return normalized

    valid_values = values[valid_mask]
    min_value = valid_values.min()
    max_value = valid_values.max()

    if np.isclose(max_value, min_value):
        normalized[valid_mask] = 1.0
        return normalized

    if METRIC_PREFERENCE.get(metric_name, "higher") == "higher":
        normalized[valid_mask] = (valid_values - min_value) / (max_value - min_value)
    else:
        normalized[valid_mask] = (max_value - valid_values) / (max_value - min_value)
    return normalized


def best_mask_for_metric(metric_name, values):
    mask = np.zeros(len(values), dtype=bool)
    valid_mask = ~np.isnan(values)
    if not np.any(valid_mask):
        return mask

    valid_values = values[valid_mask]
    preference = METRIC_PREFERENCE.get(metric_name, "higher")
    best_value = np.nanmax(valid_values) if preference == "higher" else np.nanmin(valid_values)
    mask = valid_mask & np.isclose(values, best_value)
    return mask


def build_table_data(experiments):
    model_names = list(experiments.keys())
    metric_names = collect_metric_names(experiments)

    table_rows = []
    best_masks = {}
    for metric_name in metric_names:
        _, values = values_for_metric(experiments, metric_name)
        best_masks[metric_name] = best_mask_for_metric(metric_name, values)

    for row_idx, model_name in enumerate(model_names):
        row = [model_name]
        for metric_name in metric_names:
            value = experiments[model_name].get(metric_name, np.nan)
            row.append("-" if np.isnan(value) else f"{value:.4f}")
        table_rows.append(row)

    return model_names, metric_names, table_rows, best_masks


def save_metrics_csv(experiments, save_path):
    _, metric_names, table_rows, _ = build_table_data(experiments)
    save_path = Path(save_path)
    with save_path.open("w", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["Experiment", *metric_names])
        writer.writerows(table_rows)
    print(f"Saved CSV table to: {save_path.resolve()}")


def plot_metric_comparison(experiments, save_path="metric_comparison.png"):
    if not experiments:
        raise ValueError("No experiments found. Add at least one experiment to the EXPERIMENTS dictionary.")

    metric_names = collect_metric_names(experiments)
    if not metric_names:
        raise ValueError("No metrics found. Each experiment must contain at least one metric.")

    n_metrics = len(metric_names)
    n_cols = 2 if n_metrics > 1 else 1
    n_rows = ceil(n_metrics / n_cols)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(7 * n_cols, 4.8 * n_rows))
    axes = np.atleast_1d(axes).flatten()

    colors = plt.cm.Set2(np.linspace(0, 1, len(experiments)))

    for axis, metric_name in zip(axes, metric_names):
        model_names, values = values_for_metric(experiments, metric_name)
        x_positions = np.arange(len(model_names))

        bars = axis.bar(x_positions, values, color=colors, edgecolor="black", linewidth=0.8)
        axis.set_xticks(x_positions)
        axis.set_xticklabels(model_names, rotation=20, ha="right")
        axis.set_ylabel(metric_name)
        axis.set_title(f"{metric_name} Comparison\n{best_label(metric_name, values)}")
        axis.grid(axis="y", linestyle="--", alpha=0.35)

        valid_values = values[~np.isnan(values)]
        if valid_values.size:
            min_value = valid_values.min()
            max_value = valid_values.max()
            margin = max((max_value - min_value) * 0.15, abs(max_value) * 0.05, 0.02)
            axis.set_ylim(min_value - margin, max_value + margin)

        for bar, value in zip(bars, values):
            if np.isnan(value):
                continue
            axis.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                f"{value:.4f}",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    for axis in axes[n_metrics:]:
        axis.axis("off")

    fig.suptitle("DeblurDiff Experiment Metric Comparison", fontsize=16, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.97])

    save_path = Path(save_path)
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    print(f"Saved plot to: {save_path.resolve()}")
    plt.show()


def plot_metric_comparison_2(experiments, save_path="metric_comparison_paper_style.png"):
    if not experiments:
        raise ValueError("No experiments found. Add at least one experiment to the EXPERIMENTS dictionary.")

    metric_names = collect_metric_names(experiments)
    if not metric_names:
        raise ValueError("No metrics found. Each experiment must contain at least one metric.")

    model_names = list(experiments.keys())
    n_models = len(model_names)
    n_metrics = len(metric_names)
    colors = plt.cm.tab10(np.linspace(0, 1, n_models))

    normalized_matrix = []
    for metric_name in metric_names:
        _, values = values_for_metric(experiments, metric_name)
        normalized_matrix.append(normalize_metric_values(metric_name, values))
    normalized_matrix = np.array(normalized_matrix, dtype=float)

    fig = plt.figure(figsize=(16, 7))
    grid = fig.add_gridspec(1, 2, width_ratios=[1.6, 1.0])

    ax_bar = fig.add_subplot(grid[0, 0])
    x = np.arange(n_metrics)
    bar_width = 0.8 / max(n_models, 1)

    for idx, model_name in enumerate(model_names):
        offsets = x + (idx - (n_models - 1) / 2) * bar_width
        model_values = normalized_matrix[:, idx]
        bars = ax_bar.bar(
            offsets,
            model_values,
            width=bar_width,
            label=model_name,
            color=colors[idx],
            edgecolor="black",
            linewidth=0.7,
        )
        for bar, value in zip(bars, model_values):
            if np.isnan(value):
                continue
            ax_bar.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.02,
                f"{value:.2f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(metric_names, rotation=20, ha="right")
    ax_bar.set_ylim(0, 1.12)
    ax_bar.set_ylabel("Normalized Score")
    ax_bar.set_title("Normalized Metric Comparison")
    ax_bar.grid(axis="y", linestyle="--", alpha=0.35)
    ax_bar.legend(frameon=False, ncol=2 if n_models > 3 else 1)

    radar_metrics = metric_names + [metric_names[0]]
    angles = np.linspace(0, 2 * np.pi, len(radar_metrics), endpoint=True)
    ax_radar = fig.add_subplot(grid[0, 1], polar=True)

    for idx, model_name in enumerate(model_names):
        values = normalized_matrix[:, idx]
        values = np.append(values, values[0])
        ax_radar.plot(angles, values, color=colors[idx], linewidth=2, label=model_name)
        ax_radar.fill(angles, values, color=colors[idx], alpha=0.12)

    ax_radar.set_xticks(angles[:-1])
    ax_radar.set_xticklabels(metric_names)
    ax_radar.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax_radar.set_yticklabels(["0.25", "0.50", "0.75", "1.00"])
    ax_radar.set_ylim(0, 1.0)
    ax_radar.set_title("Radar View", pad=20)
    ax_radar.grid(alpha=0.35)

    fig.suptitle("DeblurDiff Experiment Comparison", fontsize=17, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])

    save_path = Path(save_path)
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    print(f"Saved paper-style plot to: {save_path.resolve()}")
    plt.show()


def plot_metric_comparison_3(
    experiments,
    image_save_path="metric_comparison_table.png",
    csv_save_path="metric_comparison_table.csv",
):
    if not experiments:
        raise ValueError("No experiments found. Add at least one experiment to the EXPERIMENTS dictionary.")

    model_names, metric_names, table_rows, best_masks = build_table_data(experiments)
    if not metric_names:
        raise ValueError("No metrics found. Each experiment must contain at least one metric.")

    save_metrics_csv(experiments, csv_save_path)

    n_rows = len(model_names)
    n_cols = len(metric_names) + 1
    fig_width = max(10, 1.6 * n_cols)
    fig_height = max(3.2, 0.75 * (n_rows + 2))
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    ax.axis("off")

    column_labels = ["Experiment", *metric_names]
    col_widths = [0.22] + [0.11] * len(metric_names)
    table = ax.table(
        cellText=table_rows,
        colLabels=column_labels,
        cellLoc="center",
        colLoc="center",
        loc="center",
        colWidths=col_widths,
    )

    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 1.8)

    header_color = "#D9EAF7"
    first_col_color = "#F5F5F5"
    best_cell_color = "#FFF2CC"

    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("black")
        cell.set_linewidth(0.8)

        if row == 0:
            cell.set_facecolor(header_color)
            cell.get_text().set_weight("bold")
            continue

        if col == 0:
            cell.set_facecolor(first_col_color)
            continue

        metric_name = metric_names[col - 1]
        if best_masks[metric_name][row - 1]:
            cell.get_text().set_weight("bold")
            cell.set_facecolor(best_cell_color)

    title_lines = [
        "DeblurDiff Experiment Comparison Table",
        "Best values are highlighted and bolded based on metric preference.",
    ]
    ax.set_title("\n".join(title_lines), fontsize=15, fontweight="bold", pad=18)

    image_save_path = Path(image_save_path)
    fig.tight_layout()
    fig.savefig(image_save_path, dpi=300, bbox_inches="tight")
    print(f"Saved table image to: {image_save_path.resolve()}")
    plt.show()


if __name__ == "__main__":
    plot_metric_comparison(EXPERIMENTS)
    plot_metric_comparison_2(EXPERIMENTS)
    plot_metric_comparison_3(EXPERIMENTS)
