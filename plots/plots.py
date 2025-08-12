import numpy as np
import os
import matplotlib.pyplot as plt

###################################################################
# real
#FILE_TO_LOAD_0 = "test_preds/sage-water-532_test.npz"
#FILE_TO_LOAD_1 = "test_preds/None_test_bwr.npz"
#FILE_TO_LOAD_0 = "test_preds/deft-frost-492_test.npz"
#FILE_TO_LOAD_1 = "test_preds/confused-armadillo-535_test.npz"
#FILE_TO_LOAD_1 = "test_preds/desert-dew-533_test.npz"
#FILE_TO_LOAD_1 = "test_preds/sage-water-532_test_bwr10.npz"
#FILE_TO_LOAD_1 = "test_preds/genial-aardvark-433_test.npz"
#FILE_TO_LOAD_0 = "test_preds/None_test_bwr_2.npz"
#FILE_TO_LOAD_1 = "test_preds/rose-universe-526_test.npz"
#FILE_TO_LOAD_0 = "test_preds/rose-breeze-567_test_rl11c_all_smooth.npz"
#FILE_TO_LOAD_1 = "test_preds/deft-frost-492_test_rl11c_all.npz"
#FILE_TO_LOAD_1 = "test_preds/fanciful-resonance-550_test_rl11.npz"
############################################################
# simulation
#FILE_TO_LOAD_0 = "test_preds/zesty-silence-534_test.npz"
#FILE_TO_LOAD_1 = "test_preds/wandering-galaxy-577_test.npz"

###############################################################
# ood
#FILE_TO_LOAD_0 = "test_preds_ood/fearless-durian-516_ood.npz"
#FILE_TO_LOAD_1 = "test_preds_ood/astral-dust-579_ood.npz"
###############################################################
# real
#FILE_TO_LOAD_0 = "test_preds_real/skilled-galaxy-576_red_all.npz"
#FILE_TO_LOAD_1 = "test_preds_real/driven-cloud-574_red_all.npz"
FILE_TO_LOAD_0 = "test_preds_real/wandering-galaxy-577_yellow_all.npz"
FILE_TO_LOAD_1 = "test_preds_real/wandering-galaxy-577_yellow_all_tcp.npz"


N_POINTS = None
ANGLE_SIZE = 4
N_ELEM = 50


PLOT_NAME_0 = "Data driven (100%) YELLOW"
PLOT_NAME_1 = "PINN (100%) YELLOW"

def angle_error(pred: np.ndarray, 
                target: np.ndarray
                ) -> np.ndarray:
    """
    Args:
        pred: (batch, 4)
        target: (batch, 4)
    """
    # Compute dot product
    batch = pred.shape[0]
    angles = np.empty((batch, 1))
    for bb in range(batch):
        dot_product = np.dot(pred[bb,:], target[bb,:])
        dot_product = np.abs(dot_product)
        dot_product = np.clip(dot_product, a_min = 0.0, a_max= 1.0)
        # Compute angle
        angle = 2 * np.arccos(dot_product) * 180 / np.pi
        angles[bb] = angle
    return angles


def abs_pos_error(pred: np.ndarray, 
                        target: np.ndarray
                        ) -> np.ndarray:
    """
    Args:
        pred: (batch, 3)
        target: (batch, 3)
    Returns:
        loss: (batch,)
    """

    return np.linalg.norm(pred - target, axis=1)


if __name__ == "__main__":

    print("file 0", FILE_TO_LOAD_0)
    print("file 1", FILE_TO_LOAD_1)

    # Load data
    data0 = np.load(FILE_TO_LOAD_0)
    data1 = np.load(FILE_TO_LOAD_1)

    #n_points = N_POINTS if N_POINTS is not None else data0["pred_pos"].shape[0]
    print("n points file 0", data0["pred_pos"].shape[0])
    print("n points file 1", data1["pred_pos"].shape[0])

    pred_pos0 = data0["pred_pos"]#[:n_points]
    pred_dir0 = data0["pred_dir"]#[:n_points]
    target_pos0 = data0["target_pos"]#[:n_points]
    target_dir0 = data0["target_dir"]#[:n_points]

    pred_pos1 = data1["pred_pos"]#[:n_points]
    pred_dir1 = data1["pred_dir"]#[:n_points]
    target_pos1 = data1["target_pos"]#[:n_points]
    target_dir1 = data1["target_dir"]#[:n_points]

    pos_error0 = abs_pos_error(pred_pos0, target_pos0).squeeze()
    pos_error1 = abs_pos_error(pred_pos1, target_pos1).squeeze()
    dir_error0 = angle_error(pred_dir0, target_dir0).squeeze()
    dir_error1 = angle_error(pred_dir1, target_dir1).squeeze()

    mean_abs_pos_error0 = np.mean(pos_error0)
    mean_abs_pos_error1 = np.mean(pos_error1)
    median_abs_pos_error0 = np.median(pos_error0)
    median_abs_pos_error1 = np.median(pos_error1)
    mean_angle_error0 = np.mean(dir_error0)
    mean_angle_error1 = np.mean(dir_error1)
    median_angle_error0 = np.median(dir_error0)
    median_angle_error1 = np.median(dir_error1)
    print("mean_abs_pos_error0", mean_abs_pos_error0)
    print("mean_abs_pos_error1", mean_abs_pos_error1)
    print("mean_angle_error0", mean_angle_error0)
    print("mean_angle_error1", mean_angle_error1)
    print("median_abs_pos_error0", median_abs_pos_error0)
    print("median_abs_pos_error1", median_abs_pos_error1)
    print("median_angle_error0", median_angle_error0)
    print("median_angle_error1", median_angle_error1)

    max_pos_error0 = np.max(pos_error0)
    max_pos_error1 = np.max(pos_error1)
    print("max pos error0", max_pos_error0)
    print("max pos error1", max_pos_error1)

    max_angle_error0 = np.max(dir_error0)
    max_angle_error1 = np.max(dir_error1)
    print("max angle error0", max_angle_error0)
    print("max angle error1", max_angle_error1)


    # Create a figure with 2 subplots
    fig, ax = plt.subplots(1, 2, figsize=(12, 6))
    name0 = os.path.basename(FILE_TO_LOAD_0).split(".")[0] if PLOT_NAME_0 is None else PLOT_NAME_0
    name1 = os.path.basename(FILE_TO_LOAD_1).split(".")[0] if PLOT_NAME_1 is None else PLOT_NAME_1
    print(name0)
    print(name1)

    ax[0].set_title("Position Error")
    ax[0].boxplot([pos_error0, pos_error1],
                    labels=[name0, name1],
                    showfliers=False,
                    showmeans=True,
                    meanline=True,
                    boxprops=dict(color="blue"),
                    medianprops=dict(color="red"),
                    #meanprops=dict(marker="o", markerfacecolor="green", markersize=10),
                    )
    ax[0].set_ylabel("Position Error (m)")
    ax[0].set_xlabel("Model")
    # log scale
    ax[0].set_yscale("log")
    ax[0].grid(True)
    # 1% deviation from L=0.5 -> 0.005 - draw line
    ax[0].axhline(y=0.005, color='r', linestyle='--', label='1% length deviation')
    ax[0].legend()

    ax[1].set_title("Angle Error")
    ax[1].boxplot([dir_error0, dir_error1],
                    labels=[name0, name1],
                    showfliers=False,
                    showmeans=True,
                    meanline=True,
                    boxprops=dict(color="blue"),
                    medianprops=dict(color="red"),
                    #meanprops=dict(marker="o", markerfacecolor="green", markersize=10),
                    )
    ax[1].set_ylabel("Angle Error (°)")
    ax[1].set_xlabel("Model")
    # log scale
    ax[1].set_yscale("log")
    ax[1].grid(True)

    plt.suptitle("Position and Angle Error Boxplot", fontsize=16)
    plt.subplots_adjust(wspace=0.4)
    plt.show()




    