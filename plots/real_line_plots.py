'''
Script to plot the median position error of different models (PINN and Data-driven) across three setups (red, black, yellow).
'''

import numpy as np
import matplotlib.pyplot as plt

# ========== USER INPUT ==========

# Three setups (red, black, yellow), each with two models (PINN, Data-driven) for each percentage
SETUP_1 = [
        ("test_preds_real/logical-river-570_red_all.npz", "Data-driven (1%)", "red"),
        ("test_preds_real/copper-glade-549_red_all.npz", "PINN (1%)", "red"),
        ("test_preds_real/zesty-silence-534_red_all.npz", "Data-driven (10%)", "red"),
        ("test_preds_real/wandering-galaxy-577_red_all.npz", "PINN (10%)", "red"),
        ("test_preds_real/still-sun-571_red_all.npz", "Data-driven (20%)", "red"),
        ("test_preds_real/wobbly-hill-575_red_all.npz", "PINN (20%)", "red"),
        ("test_preds_real/skilled-galaxy-576_red_all.npz", "Data-driven (50%)", "red"),
        ("test_preds_real/driven-cloud-574_red_all.npz", "PINN (50%)", "red"),
        ("test_preds_real/fearless-durian-516_red_all.npz", "Data-driven (100%)", "red"),
        ("test_preds_real/astral-dust-579_red_all.npz", "PINN (100%)", "red")
    ]

SETUP_2 = [
        ("test_preds_real/logical-river-570_black_all.npz", "Data-driven (1%)", "black"),
        ("test_preds_real/copper-glade-549_black_all.npz", "PINN (1%)", "black"),
        ("test_preds_real/zesty-silence-534_black_all.npz", "Data-driven (10%)", "black"),
        ("test_preds_real/wandering-galaxy-577_black_all.npz", "PINN (10%)", "black"),
        ("test_preds_real/still-sun-571_black_all.npz", "Data-driven (20%)", "black"),
        ("test_preds_real/wobbly-hill-575_black_all.npz", "PINN (20%)", "black"),
        ("test_preds_real/skilled-galaxy-576_black_all.npz", "Data-driven (50%)", "black"),
        ("test_preds_real/driven-cloud-574_black_all.npz", "PINN (50%)", "black"),
        ("test_preds_real/fearless-durian-516_black_all.npz", "Data-driven (100%)", "black"),
        ("test_preds_real/astral-dust-579_black_all.npz", "PINN (100%)", "black")
    ]


SETUP_3 = [
        ("test_preds_real/logical-river-570_yellow_all.npz", "Data-driven (1%)", "yellow"),
        ("test_preds_real/copper-glade-549_yellow_all.npz", "PINN (1%)", "yellow"),
        ("test_preds_real/zesty-silence-534_yellow_all.npz", "Data-driven (10%)", "yellow"),
        ("test_preds_real/wandering-galaxy-577_yellow_all.npz", "PINN (10%)", "yellow"),
        ("test_preds_real/still-sun-571_yellow_all.npz", "Data-driven (20%)", "yellow"),
        ("test_preds_real/wobbly-hill-575_yellow_all.npz", "PINN (20%)", "yellow"),
        ("test_preds_real/skilled-galaxy-576_yellow_all.npz", "Data-driven (50%)", "yellow"),
        ("test_preds_real/driven-cloud-574_yellow_all.npz", "PINN (50%)", "yellow"),
        ("test_preds_real/fearless-durian-516_yellow_all.npz", "Data-driven (100%)", "yellow"),
        ("test_preds_real/astral-dust-579_yellow_all.npz", "PINN (100%)", "yellow")
    ]

# Combine all the setups into one list
ALL_SETUPS = [SETUP_1, SETUP_2, SETUP_3]

# ========== METRIC FUNCTIONS ==========

def abs_pos_error(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    return np.linalg.norm(pred - target, axis=1)

# ========== MAIN ==========

if __name__ == "__main__":
    # Prepare to store the medians for each setup and model
    medians_red_setup = []
    medians_black_setup = []
    medians_yellow_setup = []

    # Setup an x-axis for the percentages: 1%, 10%, 20%, 50%, 100%
    percentages = [1, 10, 20, 50, 100]

    # Loop over the setups (red, black, yellow)
    for setup in [SETUP_1, SETUP_2, SETUP_3]:
        setup_medians = []
        print("setup", setup)
        # Loop over the 5 percentage steps
        for i in range(0, len(setup)):  # i starts at 0, and we process two models at once (PINN, Data-driven)
            # Get errors for both models (PINN and Data-driven)
            data = np.load(setup[i][0])
            pred_pos = data["pred_pos"]
            target_pos = data["target_pos"]
            pos_error = abs_pos_error(pred_pos, target_pos).squeeze()

            # Get median for the current model
            median_error = np.median(pos_error)
            setup_medians.append(median_error)
        
        # Store the medians for each setup (red, black, yellow)
        if setup == SETUP_1:
            medians_red_setup = setup_medians
        elif setup == SETUP_2:
            medians_black_setup = setup_medians
        elif setup == SETUP_3:
            medians_yellow_setup = setup_medians

    # ========== PLOT ==========
    print("medians_red_setup", medians_red_setup)
    print("medians_black_setup", medians_black_setup)
    print("medians_yellow_setup", medians_yellow_setup)


    # Plotting the curves for all setups
    fig, ax = plt.subplots(figsize=(10, 6))

    # Plot red
    ax.plot(percentages, medians_red_setup[::2], label='Red - Data-driven', marker='o', linestyle='-', color='red')
    ax.plot(percentages, medians_red_setup[1::2], label='Red - PINN', marker='s', linestyle='--', color='red') # darkred

    # Plot black
    ax.plot(percentages, medians_black_setup[::2], label='Black - Data-driven', marker='o', linestyle='-', color='black')
    ax.plot(percentages, medians_black_setup[1::2], label='Black - PINN', marker='s', linestyle='--', color='black') # grey

    # Plot yellow
    ax.plot(percentages, medians_yellow_setup[::2], label='Yellow - Data-driven', marker='o', linestyle='-', color='gold')
    ax.plot(percentages, medians_yellow_setup[1::2], label='Yellow - PINN', marker='s', linestyle='--', color='gold') # gold

    ax.set_title("Median Position Error Comparison Across Wires and Models")
    ax.set_xlabel("Percentage of Data (%)")
    ax.set_ylabel("Median Position Error (m)")
    ax.set_xscale("linear")
    ax.set_yscale("log")
    ax.grid(True, linestyle='--', alpha=0.5)

    # Set custom x-ticks and labels
    ax.set_xticks(percentages) # Set the tick locations to your percentage values
    ax.set_xticklabels([f"{p}%" for p in percentages]) # Set the tick labels with '%'


    #ax.axhline(y=0.01, color='blue', label='2% length deviation (0.005 m)') # linestyle='--',

    ax.legend()

    plt.tight_layout()
    plt.show()
