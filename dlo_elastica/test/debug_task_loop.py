import numpy as np
import os
import cv2
import matplotlib.pyplot as plt
from tqdm import tqdm

from cosserat_model.shape_initializer import DloInitShapeFromModel
from dlo_model_nn.predictor import DloNN
from pipy.tf import Vector, Rotation, Frame


U_SHAPE_INIT = "/home/alessio/dev24/DLO_FUSION/DATA/INIT_SHAPES/U_50cm.pkl"
FOLDER_REC = "/home/alessio/dev24/DLO_FUSION/DATA_EXP/rec1"
ID = 100


DLO_CKPT_PATH = (
    "/home/alessio/dev24/DLO_FUSION/dlo_cosserat_nn_fusion/dlo_model_nn/checkpoints/dummy-gu8e2zeg_best.pth"
)


class TaskLoop:

    def __init__(self, offset_z):

        ########################################################
        # initialize shape from cossarat analytical model
        self.dlo_init = DloInitShapeFromModel(init_shape_path=U_SHAPE_INIT)

        ########################################################
        # dlo nn
        self.dlo_nn = DloNN(DLO_CKPT_PATH)

        ########################################################
        folders = os.listdir(FOLDER_REC)
        folders = [int(f) for f in folders]
        folders.sort()
        print("found {} folders".format(len(folders)))

        self.folders = folders
        self.offset_z = offset_z

        self.T_frame_last = np.eye(4)
        self.T_frame_last[:3, :3] = np.array([[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]])

        self.SIDE_K = np.array([[1559.09057, 0.0, 957.92285], [0.0, 1559.09057, 543.37060], [0.0, 0.0, 1.0]])
        self.SIDE_D = np.array([-1.7657, -50.0611, -0.00101, 0.0006259, 381.5686, -1.94277, -48.0184, 372.468])

        self.CAM_T = np.eye(4)
        self.CAM_T[:3, :3] = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])

        self.TOP_K = np.array([[1559.26904, 0.0, 962.244201], [0.0, 1559.2690, 552.91748], [0.0, 0.0, 1.0]])
        self.TOP_D = np.array([-1.7657, -50.0611, -0.00101, 0.0006259, 381.5686, -1.9427, -48.0184, 372.4689])

        self.SIDE2TOP_T = np.array(
            [
                [-0.99928123, 0.01087759, 0.03631408, -0.03609693],
                [-0.03718098, -0.46797945, -0.88295687, 0.90117097],
                [0.0073898, -0.88367241, 0.46804752, 0.50152803],
                [0.0, 0.0, 0.0, 1.0],
            ]
        )
        self.SIDE2TOP_T = np.linalg.inv(self.SIDE2TOP_T)

    def project_points(self, points, pose, camera_k, camera_d):
        rvec = cv2.Rodrigues(pose[:3, :3])[0]
        tvec = pose[:3, 3]
        points = np.array(points).reshape(-1, 3)
        points2d = cv2.projectPoints(points, rvec, tvec, camera_k, camera_d)[0].squeeze()
        return points2d.astype(int)

    def load_data(self, folder_id):
        ########################################################
        # ID
        pose_left = np.loadtxt(os.path.join(FOLDER_REC, str(folder_id), "pose_left.txt"))
        pose_left = pose_left @ self.T_frame_last
        pose_right = np.loadtxt(os.path.join(FOLDER_REC, str(folder_id), "pose_right.txt"))

        mask_side = cv2.imread(os.path.join(FOLDER_REC, str(folder_id), "mask_side.png"), cv2.IMREAD_GRAYSCALE)
        mask_top = cv2.imread(os.path.join(FOLDER_REC, str(folder_id), "mask_top.png"), cv2.IMREAD_GRAYSCALE)

        pose_left[:3, 3] += np.array([0.0, 0.0, self.offset_z])
        pose_right[:3, 3] += np.array([0.0, 0.0, self.offset_z])

        return pose_left, pose_right, mask_side, mask_top

    def compute_frames(self, pose_left, pose_right, pose_left_next, pose_right_next):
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

        return curr_frame_1, curr_frame_2, target_frame_1, target_frame_2

    def loop(self):

        init_cosserat = True
        self.preds = []
        for folder_id in tqdm(self.folders):

            if folder_id == self.folders[-1]:
                break

            # load data
            pose_left, pose_right, mask_side, mask_top = self.load_data(folder_id)
            pose_left_next, pose_right_next, mask_side_next, mask_top_next = self.load_data(folder_id + 1)

            ########################################################
            if init_cosserat:
                prev_shape = self.dlo_init.run(target_1=pose_right, target_2=pose_left, debug=False)
                init_cosserat = False
            else:
                prev_shape = self.preds[-1]

            # dlo NN
            curr_frame_1, curr_frame_2, target_frame_1, target_frame_2 = self.compute_frames(
                pose_left, pose_right, pose_left_next, pose_right_next
            )

            nn_shape = self.dlo_nn.run(
                prev_shape, curr_1=curr_frame_1, curr_2=curr_frame_2, target_1=target_frame_1, target_2=target_frame_2
            )

            self.preds.append(nn_shape)

            if True:
                fig = plt.figure()
                ax = fig.add_subplot(111, projection="3d")
                ax.scatter(prev_shape[:, 0], prev_shape[:, 1], prev_shape[:, 2], s=10, label="prev shape")
                ax.scatter(nn_shape[:, 0], nn_shape[:, 1], nn_shape[:, 2], s=20, label="nn shape")
                plt.legend()
                plt.xlabel("X")
                plt.ylabel("Y")
                plt.axis("equal")
                plt.tight_layout()
                plt.show()


if __name__ == "__main__":

    OFFSET_Z = 0.25

    t = TaskLoop(offset_z=OFFSET_Z)

    t.loop()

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
