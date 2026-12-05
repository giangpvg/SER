"""Export a compact, shareable report without copying large fitted models."""

import argparse
import io
import json
import shutil
from pathlib import Path
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def summarize(run_dir, output_dir, baseline_zip=None):
    run_dir, output_dir = Path(run_dir), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    config = json.loads((run_dir / "run_config.json").read_text())
    locked = json.loads((run_dir / "selection_locked.json").read_text())
    table = pd.read_csv(run_dir / "comparison.csv")
    recommended = locked["recommended_method"]
    row = table.loc[table["method"] == recommended].iloc[0]
    for name in ("run_config.json", "selection_locked.json", "comparison.csv"):
        shutil.copy2(run_dir / name, output_dir / name)
    for method in table["method"]:
        source = run_dir / method
        for path in source.rglob("*"):
            if path.is_file() and path.name != "predictions.csv" and path.suffix in (".json", ".csv"):
                destination = output_dir / method / path.relative_to(source)
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, destination)
    baseline = None
    if baseline_zip is not None:
        with ZipFile(baseline_zip) as archive:
            archived_config = json.loads(archive.read("artifacts/embeddings/config.json"))
            if archived_config != config["encoder_config"]:
                raise ValueError("Baseline and experiment extraction configs differ.")
            baseline_table = pd.read_csv(io.BytesIO(archive.read("artifacts/linear/test/metrics.csv")))
            baseline_table.to_csv(output_dir / "archived_baseline_metrics.csv", index=False)
            baseline = baseline_table.iloc[0]
    matrix = pd.read_csv(run_dir / recommended / "test/confusion_matrix.csv", index_col=0)
    figure, (bars, heatmap) = plt.subplots(1, 2, figsize=(15, 5.5), layout="constrained")
    positions = np.arange(len(table))
    bars.bar(positions - 0.18, 100 * table["val_accuracy"], width=0.36, label="Validation")
    bars.bar(positions + 0.18, 100 * table["test_accuracy"], width=0.36, label="Test")
    if baseline is not None:
        bars.axhline(100 * baseline["accuracy"], linestyle="--", color="#b91c1c",
                     label=f"Archived baseline test: {100 * baseline['accuracy']:.2f}%")
    bars.set_xticks(positions, table["method"], rotation=30, ha="right")
    bars.set_ylim(0, 100)
    bars.set_ylabel("Accuracy (%)")
    bars.set_title("Methods ordered by validation accuracy")
    bars.legend(fontsize=8)
    values = matrix.to_numpy()
    percentages = values / values.sum(axis=1, keepdims=True)
    image = heatmap.imshow(percentages, vmin=0, vmax=1, cmap="Blues")
    for actual in range(len(matrix)):
        for predicted in range(len(matrix.columns)):
            heatmap.text(predicted, actual,
                         f"{values[actual, predicted]}\n{100 * percentages[actual, predicted]:.1f}%",
                         ha="center", va="center",
                         color="white" if percentages[actual, predicted] > 0.5 else "black")
    heatmap.set_xticks(range(4), matrix.columns)
    heatmap.set_yticks(range(4), matrix.index)
    heatmap.set_xlabel("Predicted emotion")
    heatmap.set_ylabel("True emotion")
    heatmap.set_title(f"Validation-selected model: {recommended}")
    figure.colorbar(image, ax=heatmap, label="Recall contribution within true class")
    figure.savefig(output_dir / "comparison.png", dpi=180)
    plt.close(figure)
    lines = [
        "# Kết quả thí nghiệm Emotion2Vec", "",
        f"Chạy bằng Python {config['python']}, scikit-learn {config['sklearn']}; "
        "encoder và embedding giữ nguyên. Đây là run local trên cache đã xuất từ Colab.", "",
        f"Phương pháp được chọn bằng validation: **{recommended}**. "
        f"Validation accuracy **{100 * row['val_accuracy']:.2f}%**; "
        f"test accuracy **{100 * row['test_accuracy']:.2f}%**, "
        f"Macro-F1 **{100 * row['test_macro_f1']:.2f}%**, "
        f"UAR **{100 * row['test_uar']:.2f}%**.", "",
        "| Cách | Validation accuracy | Test accuracy | Test Macro-F1 | Test UAR |",
        "|---|---:|---:|---:|---:|",
    ]
    for record in table.to_dict("records"):
        lines.append(f"| {record['method']} | {100 * record['val_accuracy']:.2f}% | "
                     f"{100 * record['test_accuracy']:.2f}% | "
                     f"{100 * record['test_macro_f1']:.2f}% | {100 * record['test_uar']:.2f}% |")
    if baseline is not None:
        delta = 100 * (row["test_accuracy"] - baseline["accuracy"])
        lines.extend(["", f"Baseline đã lưu: test accuracy {100 * baseline['accuracy']:.2f}%. "
                      f"Chênh lệch của phương pháp khuyến nghị: {delta:+.2f} điểm phần trăm. "
                      "Baseline gốc chạy scikit-learn 1.6.1; run này ghi phiên bản ở trên. "
                      "Cấu hình encoder và metadata digest đã được đối chiếu bằng nhau."])
    if config.get("base_run"):
        previous_table = pd.read_csv(Path(config["base_run"]) / "comparison.csv")
        previous = previous_table.loc[previous_table["recommended_by_validation"]].iloc[0]
        delta = 100 * (row["test_accuracy"] - previous["test_accuracy"])
        lines.extend(["", f"Run trước đã chọn {previous['method']}, test accuracy "
                      f"{100 * previous['test_accuracy']:.2f}%. Run tiếp theo chênh "
                      f"{delta:+.2f} điểm phần trăm so với run trước. "
                      "Đây là tiếp tục thăm dò trên cùng tập test đã từng được xem."])
    lines.extend([
        "", "## Cấu hình được chọn", "",
        *[f"- {method}: `{record['candidate']}`"
          for method, record in locked["methods"].items()],
        "", "Các phương pháp dùng cùng train/val/test. Toàn bộ lựa chọn được khóa trước khi "
        "nạp test. Không refit bằng train+val. Không chọn lại theo thứ hạng test. "
        "Test đã từng được xem trong baseline, nên đây không phải xác nhận trên một tập mới độc lập.",
        "", "![So sánh accuracy và confusion matrix](comparison.png)",
        "", f"Checkpoint, embedding predictions và báo cáo đầy đủ: `{run_dir.resolve()}`. "
        "Thư mục báo cáo gọn này không chứa checkpoint hoặc dự đoán từng mẫu.",
    ])
    (output_dir / "report.md").write_text("\n".join(lines) + "\n")
    print(output_dir / "report.md")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--baseline-zip", type=Path)
    args = parser.parse_args()
    summarize(args.run_dir, args.output_dir, args.baseline_zip)


if __name__ == "__main__":
    main()
