import numpy as np
import os
import matplotlib.pyplot as plt
from pipy.utils import rot_to_rotvec, quat_to_rot

import sys
import os
sys.path.insert(1, os.path.join(sys.path[0], '..')) 
from geo2ang import geo2ang

FILE_TO_LOAD_0 = "test_preds/stellar-rain-434_test.npz"
FILE_TO_LOAD_1 = "test_preds/skilled-dragon-435_test.npz"

N_POINTS = 10000
ANGLE_SIZE = 4
N_ELEM = 50
N_SECTOR = 100

def get_sector_id(angle: float) -> int:
    """
    Get sector id based on angle.

    Args:
        angle: angle in radians
    Returns:
        sector_id: int
    """
    if angle < 0:
        angle += 2 * np.pi
    if angle > 2 * np.pi:
        angle -= 2 * np.pi

    sector_id = int(angle / (np.pi / N_SECTOR))
    return sector_id

def quat_to_rotvec(quat: np.ndarray) -> np.ndarray:
    """
    Convert quaternion to rotation vector.

    Args:
        quat: (batch, 4)
    Returns:
        rotvec: (batch, 3)
    """
    rot = quat_to_rot(quat)
    axis,angle = rot_to_rotvec(rot)
    return axis,angle

def batch_vectorized_geodesic_error(pred: np.ndarray, 
                                    target: np.ndarray
                                    ) -> np.ndarray:
    """
    Loss metric for quaternions. Provides smooth transition from q to -q.

    Args:
        pred: (batch, 4)
        target: (batch, 4)
    """

    # Compute dot product
    dot_product = np.sum(pred * target, axis=1, keepdims=True)
    #dot_product = np.clip(dot_product, a_min = -1.0, a_max= 1.0)

    # Compute geodesic loss
    loss = 1.0 - dot_product.squeeze(1) ** 2
    loss = geo2ang(loss)
    #loss = 2*np.arccos(dot_product)* 180 / np.pi
    return loss

def batch_mean_squared_error(pred: np.ndarray, 
                             target: np.ndarray
                             ) -> np.ndarray:
    """
    Mean squared error loss function.

    Args:
        pred: (batch, 3)
        target: (batch, 3)
    Returns:
        loss: (batch,)
    """
    return np.mean((pred - target) ** 2, dim=1)


if __name__ == "__main__":

    # Load data
    data0 = np.load(FILE_TO_LOAD_0)
    data1 = np.load(FILE_TO_LOAD_1)

    n_points = N_POINTS if N_POINTS is not None else data0["pred_pos"].shape[0]

    pred_dir0 = data0["pred_dir"][:n_points]
    target_dir0 = data0["target_dir"][:n_points]

    pred_dir1 = data1["pred_dir"][:n_points]
    target_dir1 = data1["target_dir"][:n_points]
    target_dir1 = target_dir0

    error0 = batch_vectorized_geodesic_error(pred_dir0, target_dir0)
    error1 = batch_vectorized_geodesic_error(pred_dir1, target_dir1)
    print("mean error0", np.mean(error0))
    print("mean error1", np.mean(error1))

    container = []
    sector_cnt = np.zeros((N_SECTOR))
    # Initialize lists for each sector
    for _ in range(N_SECTOR):
        container.append([])

    
    for ii in range(n_points):
        target = target_dir0[ii]
        #test = target_dir1[ii]
        
        _,angle = quat_to_rotvec(target)
        #_,angle_test = quat_to_rotvec(test)
        #print(angle-angle_test)
        sector_id = get_sector_id(angle)
        sector_cnt[sector_id] += 1

        errors = np.array([error0[ii], error1[ii]])
        if sector_id < N_SECTOR:
            container[sector_id].append(errors)
        else:
            print(f"Sector ID {sector_id} out of range. Skipping.")

    # compute sctor frequency
    sector_cnt /= n_points
    sector_freq = sector_cnt * 100

    # Convert lists to numpy arrays
    sector_data = [np.array(sector) for sector in container]
    print("sector_data[6] shape", sector_data[6].shape)

    # box plot
    h = int(np.sqrt(N_SECTOR))
    w = N_SECTOR // h
    fig, ax = plt.subplots(h, w, figsize=(15, 10))

    label1 = os.path.basename(FILE_TO_LOAD_0).split(".")[0]
    label2 = os.path.basename(FILE_TO_LOAD_1).split(".")[0]

    fig.suptitle("Angle Error Boxplot", fontsize=16)
    fig.subplots_adjust(hspace=0.4, wspace=0.4)
    for i in range(h):
        for j in range(w):
            if i * w + j < N_SECTOR:
                sector_lim1 = 180 / N_SECTOR * (i * w + j)
                sector_lim2 = 180 / N_SECTOR * (i * w + j + 1)
                sector_name = f"{sector_lim1:.0f}° to {sector_lim2:.0f}° - {sector_freq[i * w + j]:.2f}"
                ax[i, j].boxplot(sector_data[i * w + j], showfliers=False)
                ax[i, j].set_title(sector_name)
                ax[i, j].grid()
            else:
                ax[i, j].axis('off')  # Hide unused subplots

    plt.show()