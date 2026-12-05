"""Copy compact training histories and evaluation reports, excluding model/vector files."""

import argparse
import shutil
from pathlib import Path

import pandas as pd


def summarize(run_dir, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    for pattern in ("run_config.json", "selection_locked.json", "validation_search.csv", "metrics.csv",
                    "comparison.csv", "paired_counts.json", "feature_provenance.json", "verification.json",
                    "single_file_check.json", "candidate_*_history.csv"):
        for source in run_dir.glob(pattern):
            shutil.copy2(source, output_dir / source.name)
    for split in ("val", "test"):
        target = output_dir / split
        target.mkdir(exist_ok=True)
        for name in ("metrics.csv", "classification_report.json", "confusion_matrix.csv", "subgroup_metrics.csv"):
            shutil.copy2(run_dir / split / name, target / name)
    table = pd.read_csv(run_dir / "comparison.csv")
    lines = ["# Transformer ghép hai nhánh", "", "Train thật trên vector cố định; hai backbone đóng băng.",
             "", "| Split | Model | Accuracy | Macro-F1 | UAR |", "|---|---|---:|---:|---:|"]
    for row in table.itertuples():
        lines.append(f"| {row.split} | {row.model} | {row.accuracy:.2%} | {row.macro_f1:.2%} | {row.uar:.2%} |")
    lines += ["", "Chọn cấu hình và epoch bằng validation; khóa checkpoint trước khi đọc test.",
              "Test đã được xem ở các thử nghiệm trước; một seed 42, chưa kiểm tra độ ổn định nhiều seed.",
              "Lượt này thay cả kiến trúc head và lịch learning rate so với concat MLP cũ.",
              "Emotion2Vec sử dụng cache xuất từ Colab; không chạy lại backbone cục bộ.", "",
              "Output model cục bộ: `" + str(run_dir / "model") + "`.", ""]
    (output_dir / "summary.md").write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    summarize(args.run_dir, args.output_dir)


if __name__ == "__main__":
    main()
