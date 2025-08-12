import numpy as np
import matplotlib.pyplot as plt

# ========== USER INPUT ==========
# List of model outputs (.npz files)
if 1:
    FILES_TO_LOAD = [
        ("test_preds/logical-river-570_test.npz", "Data-driven (1%)"),
        ("test_preds/copper-glade-549_test.npz", "PINN (1%)"),
        ("test_preds/zesty-silence-534_test.npz", "Data-driven (10%)"),
        ("test_preds/wandering-galaxy-577_test.npz", "PINN (10%)"),
        ("test_preds/still-sun-571_test.npz", "Data-driven (20%)"),
        ("test_preds/wobbly-hill-575_test.npz", "PINN (20%)"),
        ("test_preds/skilled-galaxy-576_test.npz", "Data-driven (50%)"),
        ("test_preds/driven-cloud-574_test.npz", "PINN (50%)"),
        ("test_preds/fearless-durian-516_test.npz", "Data-driven (100%)"),
        ("test_preds/astral-dust-579_test.npz", "PINN (100%)")

    ]
if 1:
    FILES_TO_LOAD = [
        ("test_preds_ood/logical-river-570_ood.npz", "Data-driven (1%)"),
        ("test_preds_ood/copper-glade-549_ood.npz", "PINN (1%)"),
        ("test_preds_ood/zesty-silence-534_ood.npz", "Data-driven (10%)"),
        ("test_preds_ood/wandering-galaxy-577_ood.npz", "PINN (10%)"),
        ("test_preds_ood/still-sun-571_ood.npz", "Data-driven (20%)"),
        ("test_preds_ood/wobbly-hill-575_ood.npz", "PINN (20%)"),
        ("test_preds_ood/skilled-galaxy-576_ood.npz", "Data-driven (50%)"),
        ("test_preds_ood/driven-cloud-574_ood.npz", "PINN (50%)"),
        ("test_preds_ood/fearless-durian-516_ood.npz", "Data-driven (100%)"),
        ("test_preds_ood/astral-dust-579_ood.npz", "PINN (100%)")

    ]


# Automatically categorize by keywords (for coloring)
PHYSICS_KEYWORDS = ["pinn", "physics", "rl"]  # customize if needed

# ========== METRIC FUNCTIONS ==========

def abs_pos_error(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    return np.linalg.norm(pred - target, axis=1)

# ========== MAIN ==========

if __name__ == "__main__":
    all_errors = []
    all_labels = []
    all_colors = []

    print("Loaded files:")
    for filepath, label in FILES_TO_LOAD:
        print(f" - {label}: {filepath}")
        data = np.load(filepath)

        pred_pos = data["pred_pos"]
        target_pos = data["target_pos"]
        pos_error = abs_pos_error(pred_pos, target_pos).squeeze()

        all_errors.append(pos_error)
        all_labels.append(label)

        # Decide color by keyword
        if any(kw in label.lower() for kw in PHYSICS_KEYWORDS):
            all_colors.append("orange")  # physics-based
        else:
            all_colors.append("skyblue")  # data-driven

    # ========== PLOT ==========
    fig, ax = plt.subplots(figsize=(10, 6))
    bp = ax.boxplot(all_errors,
                    labels=all_labels,
                    showfliers=False,
                    showmeans=True,
                    meanline=True,
                    patch_artist=True,
                    medianprops=dict(color="black"),
                    )

    # Apply colors
    for patch, color in zip(bp["boxes"], all_colors):
        patch.set_facecolor(color)

    ax.set_title("OOD Position Error Comparison Across Models")
    ax.set_ylabel("Position Error (m)")
    ax.set_xlabel("Model")
    ax.set_yscale("log")
    ax.grid(True, linestyle='--', alpha=0.5)
    ax.axhline(y=0.005, color='red', linestyle='--', label='1% length deviation (0.005 m)')
    ax.legend()

    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.show()
