"""
train.py — Main Entry Point
Train SimpleCNN and ResNet18 on Satellite Land Classification
(Agriculture • Urban • Other)
"""

import sys
import json
import torch
from pathlib import Path

# ──────────────────────────────────────────────
# Add project root to Python path
# ──────────────────────────────────────────────
ROOT = Path(__file__).parent.resolve()
sys.path.insert(0, str(ROOT))

from utils.dataset import build_dataloaders
from models.models import SimpleCNN, ResNet18Transfer, count_params
from utils.trainer import train_model, evaluate_final
from utils.visualize import (
    plot_training_curves,
    plot_confusion_matrix,
    plot_comparison,
    plot_dataset_distribution,
)

# ──────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────
CFG = {
    "data_dir": str(ROOT / "data"),      # ✅ fixed (was dataset)
    "results_dir": str(ROOT / "results"),

    "batch_size": 16,
    "epochs": 2,
    "lr": 1e-3,

    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "num_workers": 4,
}


def print_banner():
    print("""
╔══════════════════════════════════════════════════════════════╗
║   🛰 Satellite Land-Use Classification                      ║
║      Agriculture • Urban • Other                            ║
║      SimpleCNN vs ResNet18 Transfer Learning                ║
╚══════════════════════════════════════════════════════════════╝
""")


def main():
    print_banner()

    results_dir = Path(CFG["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)

    # ─────────────────────────────
    # Step 1: Load Dataset
    # ─────────────────────────────
    print("─" * 65)
    print("STEP 1 — Loading Dataset")
    print("─" * 65)

    train_loader, val_loader, test_loader, class_weights = build_dataloaders(
        CFG["data_dir"],
        batch_size=CFG["batch_size"],
        num_workers=CFG["num_workers"],
    )

    # Dataset distribution plot
    plot_dataset_distribution(
        CFG["data_dir"],
        results_dir / "dataset_distribution.png"
    )

    # ─────────────────────────────
    # # Step 2: Train SimpleCNN
    # # ─────────────────────────────
    # print("\n" + "─" * 65)
    # print("STEP 2 — Training SimpleCNN")
    # print("─" * 65)

    # cnn_model = SimpleCNN()
    # params = count_params(cnn_model)

    # print(f"Parameters: {params['total']:,} total | {params['trainable']:,} trainable")

    # cnn_model, history_cnn = train_model(
    #     cnn_model,
    #     train_loader,
    #     val_loader,
    #     class_weights,
    #     epochs=CFG["epochs"],
    #     lr=CFG["lr"],
    #     device=CFG["device"],
    #     save_dir=results_dir,
    # )

    # results_cnn = evaluate_final(cnn_model, test_loader, CFG["device"])

    # ─────────────────────────────
    # Step 3: Train ResNet18
    # ─────────────────────────────
    print("\n" + "─" * 65)
    print("STEP 3 — Training ResNet18")
    print("─" * 65)

    resnet_model = ResNet18Transfer()
    params = count_params(resnet_model)

    print(
        f"Parameters: {params['total']:,} total | "
        f"{params['trainable']:,} trainable | "
        f"{params['frozen']:,} frozen"
    )

    resnet_model, history_resnet = train_model(
        resnet_model,
        train_loader,
        val_loader,
        class_weights,
        epochs=CFG["epochs"],
        lr=CFG["lr"],
        device=CFG["device"],
        save_dir=results_dir,
    )

    results_resnet = evaluate_final(resnet_model, test_loader, CFG["device"])

    # ─────────────────────────────
    # Step 4: Visualizations
    # ─────────────────────────────
    print("\n" + "─" * 65)
    print("STEP 4 — Generating Visualizations")
    print("─" * 65)

    plot_training_curves(
        history_cnn,
        history_resnet,
        results_dir / "training_curves.png",
    )

    plot_confusion_matrix(
        results_cnn["confusion_matrix"],
        "SimpleCNN",
        results_dir / "cm_simplecnn.png",
    )

    plot_confusion_matrix(
        results_resnet["confusion_matrix"],
        "ResNet18",
        results_dir / "cm_resnet18.png",
    )

    plot_comparison(
        results_cnn,
        results_resnet,
        results_dir / "model_comparison.png",
    )

    # ─────────────────────────────
    # Step 5: Save Summary
    # ─────────────────────────────
    winner = "ResNet18" if results_resnet["f1_macro"] >= results_cnn["f1_macro"] else "SimpleCNN"

    summary = {
        "SimpleCNN": {
            "accuracy": round(results_cnn["accuracy"], 4),
            "f1_macro": round(results_cnn["f1_macro"], 4),
        },
        "ResNet18": {
            "accuracy": round(results_resnet["accuracy"], 4),
            "f1_macro": round(results_resnet["f1_macro"], 4),
        },
        "winner": winner,
    }

    with open(results_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4)

    # ─────────────────────────────
    # Final Report
    # ─────────────────────────────
    print("\n" + "═" * 65)
    print("🏁 FINAL COMPARISON SUMMARY")
    print("═" * 65)

    print(f"{'Model':<15}{'Accuracy':>12}{'F1 Macro':>12}")
    print("─" * 39)

    print(f"{'SimpleCNN':<15}{summary['SimpleCNN']['accuracy']:>12.4f}{summary['SimpleCNN']['f1_macro']:>12.4f}")
    print(f"{'ResNet18':<15}{summary['ResNet18']['accuracy']:>12.4f}{summary['ResNet18']['f1_macro']:>12.4f}")

    print("─" * 39)
    print(f"\n🏆 Recommended Model: {winner}")
    print(f"\n📁 Results saved to: {results_dir}")


if __name__ == "__main__":
    main()