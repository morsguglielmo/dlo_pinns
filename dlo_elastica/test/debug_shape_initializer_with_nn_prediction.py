import numpy as np
import os
import cv2
import matplotlib.pyplot as plt

from cosserat_model.shape_initializer import DloInitShapeFromModel
from dlo_model_nn.predictor import DloNN
from pipy.tf import Vector, Rotation, Frame


def project_points(points, pose, camera_k, camera_d):
    rvec = cv2.Rodrigues(pose[:3, :3])[0]
    tvec = pose[:3, 3]
    points = np.array(points).reshape(-1, 3)
    points2d = cv2.projectPoints(points, rvec, tvec, camera_k, camera_d)[0].squeeze()
    return points2d.astype(int)


U_SHAPE_INIT = "/home/alessio/dev24/DLO_FUSION/DATA/INIT_SHAPES/U_50cm.pkl"
FOLDER_REC = "/home/alessio/dev24/DLO_FUSION/DATA/RECORDINGS/rec1"
ID = 0

T_frame_last = np.eye(4)
T_frame_last[:3, :3] = np.array([[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]])

SIDE_K = np.array([[1559.09057, 0.0, 957.92285], [0.0, 1559.09057, 543.37060], [0.0, 0.0, 1.0]])
SIDE_D = np.array([-1.7657, -50.0611, -0.00101, 0.0006259, 381.5686, -1.94277, -48.0184, 372.468])

CAM_ROT = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])
CAM_T = np.eye(4)
CAM_T[:3, :3] = CAM_ROT


TOP_K = np.array([[1559.26904, 0.0, 962.244201], [0.0, 1559.2690, 552.91748], [0.0, 0.0, 1.0]])
TOP_D = np.array([-1.7657, -50.0611, -0.00101, 0.0006259, 381.5686, -1.9427, -48.0184, 372.4689])

SIDE2TOP_T = np.array(
    [
        [-0.99928123, 0.01087759, 0.03631408, -0.03609693],
        [-0.03718098, -0.46797945, -0.88295687, 0.90117097],
        [0.0073898, -0.88367241, 0.46804752, 0.50152803],
        [0.0, 0.0, 0.0, 1.0],
    ]
)
SIDE2TOP_T = np.linalg.inv(SIDE2TOP_T)


DLO_CKPT_PATH = "/home/lar/dev24/DLO_FUSION/dlo_cosserat_nn_fusion/checkpoints/copper-wind-65_model_best.pth"

if __name__ == "__main__":

    ########################################################
    # ID
    pose_left = np.loadtxt(os.path.join(FOLDER_REC, str(ID), "pose_left.txt"))
    pose_left = pose_left @ T_frame_last
    pose_right = np.loadtxt(os.path.join(FOLDER_REC, str(ID), "pose_right.txt"))

    mask_side = cv2.imread(os.path.join(FOLDER_REC, str(ID), "mask_side.png"), cv2.IMREAD_GRAYSCALE)
    mask_top = cv2.imread(os.path.join(FOLDER_REC, str(ID), "mask_top.png"), cv2.IMREAD_GRAYSCALE)

    ########################################################
    # ID + 1
    pose_left_next = np.loadtxt(os.path.join(FOLDER_REC, str(ID + 1), "pose_left.txt"))
    pose_left_next = pose_left_next @ T_frame_last
    pose_right_next = np.loadtxt(os.path.join(FOLDER_REC, str(ID + 1), "pose_right.txt"))

    mask_side_next = cv2.imread(os.path.join(FOLDER_REC, str(ID + 1), "mask_side.png"), cv2.IMREAD_GRAYSCALE)
    mask_top_next = cv2.imread(os.path.join(FOLDER_REC, str(ID + 1), "mask_top.png"), cv2.IMREAD_GRAYSCALE)

    ########################################################
    # initialize shape from cossarat analytical model
    dlo_init = DloInitShapeFromModel(init_shape_path=U_SHAPE_INIT)
    result_shape = dlo_init.run(target_1=pose_right, target_2=pose_left, debug=False)

    # project initialized points
    points_side = project_points(result_shape, np.linalg.inv(CAM_T), SIDE_K, SIDE_D)
    points3d_top = result_shape @ SIDE2TOP_T[:3, :3].T + SIDE2TOP_T[:3, 3]
    points_top = project_points(points3d_top, np.linalg.inv(CAM_T), TOP_K, TOP_D)

    ########################################################
    # compute curr and target Frames (1 = right, 2 = left)

    curr_frame_1 = Frame()
    curr_frame_1.p = Vector(pose_right[:3, 3])
    curr_frame_1.M = Rotation(pose_right[:3, :3])

    curr_frame_2 = Frame()
    curr_frame_2.p = Vector(pose_left[:3, 3])
    curr_frame_2.M = Rotation(pose_left[:3, :3])

    target_frame_1 = Frame()
    target_frame_1.p = Vector(pose_right_next[:3, 3])
    target_frame_1.M = Rotation(pose_right_next[:3, :3])

    target_frame_2 = Frame()
    target_frame_2.p = Vector(pose_left_next[:3, 3])
    target_frame_2.M = Rotation(pose_left_next[:3, :3])

    ########################################################
    # DLO NN
    dlo_nn = DloNN(DLO_CKPT_PATH)

    final_shape = dlo_nn.run(
        result_shape, curr_1=curr_frame_1, curr_2=curr_frame_2, target_1=target_frame_1, target_2=target_frame_2
    )

    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")
    ax.scatter(result_shape[:, 0], result_shape[:, 1], result_shape[:, 2], s=10, label="Initial shape")
    ax.scatter(final_shape[:, 0], final_shape[:, 1], final_shape[:, 2], s=20, label="Final shape")
    plt.legend()
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.axis("equal")
    plt.tight_layout()
    plt.show()

    if False:

        ########################################################
        # draw points
        fig, ax = plt.subplots(1, 2)
        ax[0].imshow(mask_side)
        ax[1].imshow(mask_top)
        ax[0].scatter(points_side[:, 0], points_side[:, 1], c="r", s=1)
        ax[1].scatter(points_top[:, 0], points_top[:, 1], c="r", s=1)
        ax[0].axis("off")
        ax[1].axis("off")
        plt.tight_layout()
        plt.show()
