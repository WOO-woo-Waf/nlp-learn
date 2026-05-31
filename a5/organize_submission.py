from pathlib import Path
import shutil
import zipfile


ROOT = Path(__file__).resolve().parent
DST = ROOT / "A5_submission"
ZIP_PATH = ROOT / "A5_submission.zip"

FILES = [
    "run_dpo.py",
    "model_outputs.json",
    "A5_DPO_Report.pdf",
    "A5_DPO_Report.md",
    "generate_dpo_responses.py",
    "utils.py",
    "SUBMISSION_README.md",
    "dpo_loss_curve_instruction_mask1.pdf",
    "dpo_reward_margin_curve_instruction_mask1.pdf",
    "dpo_training_metrics_instruction_mask1.json",
    "train_instruction_mask1.log",
]


def main():
    if DST.exists():
        shutil.rmtree(DST)
    DST.mkdir()

    for name in FILES:
        shutil.copy2(ROOT / name, DST / name)

    shutil.copy2(
        ROOT / "eval_instruction_mask1_dpo_vs_old_reference" / "leaderboard.csv",
        DST / "leaderboard.csv",
    )

    if ZIP_PATH.exists():
        ZIP_PATH.unlink()
    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(DST.rglob("*")):
            zf.write(path, path.relative_to(ROOT))

    print(f"Created {DST}")
    print(f"Created {ZIP_PATH}")


if __name__ == "__main__":
    main()
