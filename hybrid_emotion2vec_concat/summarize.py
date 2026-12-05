"""Export small reports to Git, leaving feature arrays and checkpoints ignored."""

import argparse
import shutil
from pathlib import Path

import pandas as pd


def summarize(run_dir, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    for name in ("run_config.json", "selection_locked.json", "validation_search.csv", "metrics.csv",
                 "comparison.csv", "paired_counts.json", "single_file_check.json"):
        source = run_dir / name
        if source.is_file():
            shutil.copy2(source, output_dir / name)
    for split in ("val", "test"):
        for name in ("metrics.csv", "classification_report.json", "confusion_matrix.csv", "subgroup_metrics.csv"):
            target = output_dir / split / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(run_dir / split / name, target)
    table = pd.read_csv(run_dir / "metrics.csv")
    lines = ["# Kết quả concat Hybrid + Emotion2Vec", "",
             "Hai backbone được đóng băng; chỉ train hai projection và một MLP chung.", "",
             "| Split | Accuracy | Macro-F1 | UAR |", "|---|---:|---:|---:|"]
    for row in table.itertuples():
        lines.append(f"| {row.split} | {row.accuracy:.2%} | {row.macro_f1:.2%} | {row.uar:.2%} |")
    comparison = run_dir / "comparison.csv"
    if comparison.is_file():
        results = pd.read_csv(comparison)
        selected = results.loc[results["split"] == "test"].set_index("model")
        concat, fusion = selected.loc["concat_mlp"], selected.loc["soft_fusion"]
        lines += ["", "So với fusion xác suất 50/50, cùng Hybrid batch=1:", "",
                  "| Cách | Test accuracy | Macro-F1 | UAR |", "|---|---:|---:|---:|"]
        for name, row in (("Fusion xác suất", fusion), ("Concat + MLP", concat)):
            lines.append(f"| {name} | {row.accuracy:.2%} | {row.macro_f1:.2%} | {row.uar:.2%} |")
        delta = (concat.accuracy - fusion.accuracy) * 100
        lines += ["", f"Chênh lệch concat so với fusion: {delta:+.2f} điểm phần trăm.",
                  "Nên giữ fusion xác suất nếu ưu tiên kết quả test của lượt thử này."]
    lines += ["", "Chọn cấu hình/epoch bằng validation, khóa model trước khi đọc vector test.",
              "Test đã được xem trong các thử nghiệm trước; đây là kết quả thử nghiệm thực dụng.", "",
              "Lượt này dùng seed 42, chưa kiểm tra nhiều seed. Không thay cấu hình sau khi xem test.",
              "WAV wrapper được kiểm tra bằng Hybrid thật và vector Emotion2Vec thật từ cache; "
              "encoder Emotion2Vec không chạy lại cục bộ.", "",
              f"Model và cache cục bộ: `{run_dir / 'model'}`.",
              "Không lưu checkpoint/vector/WAV vào Git.", ""]
    (output_dir / "summary.md").write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    summarize(args.run_dir, args.output_dir)


if __name__ == "__main__":
    main()
