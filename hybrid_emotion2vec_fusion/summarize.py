"""Copy small score files and write practical usage notes for a completed run."""

import argparse
import json
import shutil
from pathlib import Path

import pandas as pd


def summarize(run_dir, output_dir):
    run_dir, output_dir = Path(run_dir), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    table = pd.read_csv(run_dir / "comparison.csv")
    selection = json.loads((run_dir / "selection_locked.json").read_text())
    for name in ("run_config.json", "selection_locked.json", "alpha_search.csv", "comparison.csv"):
        shutil.copy2(run_dir / name, output_dir / name)
    for model in table["model"]:
        for source in (run_dir / model).rglob("*"):
            if source.is_file() and source.name != "predictions.csv":
                target = output_dir / model / source.relative_to(run_dir / model)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)
    hybrid = table.loc[table["model"] == "hybrid"].iloc[0]
    fusion = table.loc[table["model"] == "fusion"].iloc[0]
    delta = 100 * (fusion["accuracy"] - hybrid["accuracy"])
    alpha = selection["alpha_hybrid"]
    rows = [
        "# Kết quả kết hợp Hybrid và Emotion2Vec", "",
        f"Tỷ trọng được chọn bằng validation: **{alpha:.0%} Hybrid + {1-alpha:.0%} Emotion2Vec**.", "",
        "| Mô hình | Validation accuracy | Test accuracy | Test Macro-F1 | Test UAR |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in table.to_dict("records"):
        rows.append(f"| {row['model']} | {100*row['val_accuracy']:.2f}% | "
                    f"{100*row['accuracy']:.2f}% | {100*row['macro_f1']:.2f}% | {100*row['uar']:.2f}% |")
    rows.extend([
        "", f"Chênh lệch accuracy test so với Hybrid chạy trong cùng lượt: **{delta:+.2f} điểm phần trăm**.",
        "", "Không train lại hai mô hình hoặc fit lại scaler. Grid tỷ trọng gồm 11 giá trị "
        "0, 0.1, ..., 1; chọn bằng accuracy validation, hòa thì Macro-F1 rồi ưu tiên Hybrid. "
        "Các mẫu của hai mô hình dùng cùng thứ tự từ snapshot metadata. Tỷ trọng được khóa trước khi chạy test. "
        "Test đã được xem trước đó nên đây là kết quả thăm dò trên dữ liệu hiện có.",
        "", "## Dùng mô hình đã kết hợp", "", "```bash",
        "python -m hybrid_emotion2vec_fusion.predict sample.wav \\",
        f"  --model-dir {run_dir.as_posix()}/model --device cpu", "```", "",
        "Lần dự đoán WAV mới cần FunASR và weights Emotion2Vec; có thể dùng cache Hugging Face đã tải trước. "
        "Giữ nguyên thứ tự bốn nhãn Angry, Happy, Sad, Neutral. Nếu dùng GPU, thay cpu bằng cuda:0.",
        "", "Code và kết quả thử nghiệm nằm riêng trong `hybrid_emotion2vec_fusion/`. "
        "Xóa thư mục hoặc revert commit của thử nghiệm để gỡ; các checkpoint/scaler gốc không bị ghi đè.",
    ])
    (output_dir / "summary.md").write_text("\n".join(rows) + "\n")
    print(output_dir / "summary.md")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    summarize(args.run_dir, args.output_dir)


if __name__ == "__main__":
    main()
