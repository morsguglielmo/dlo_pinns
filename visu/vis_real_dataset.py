'''
Script to visualize real dataset shapes and directors.
Iterate over sequences, plot real shapes and directors, and save selected sequences.
'''

import torch
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from pipy.utils import rot_to_rotvec, quat_to_rot, rpy_to_rot

import sys
import os
sys.path.insert(1, os.path.join(sys.path[0], '..')) 
from dataset import CosseratDataset_real


SET_AXES_EQUAL = 0
PLOT_AXES_ANGLES = 1
PLOT_CURVATURE = 0

FILE_PATH = 'saved_files_red_laptop_train.txt'

SEQUENCE = "data_black_20250701_1_split_manually/test"

N_ITERATIONS = 1000

saved_files = []

def on_key(event):
    global last_key
    if event.key in ['m', 'c']:
        last_key = event.key
        plt.close()  # Close the plot window

def rpy_to_rotvec(rpy: np.ndarray, mat=None) -> np.ndarray:
    rot = rpy_to_rot(rpy)
    axis, angle = rot_to_rotvec(rot)
    axis = np.array((axis[0], axis[1], axis[2]))
    if mat is not None:
        # Convert to local frame
        axis = np.dot(mat, axis)
    return axis * angle


def set_axes_equal(ax: plt.Axes):
    """Set 3D plot axes to equal scale.
    
    Args:
        ax: Matplotlib 3D axes object.
    """
    limits = np.array([
        ax.get_xlim3d(),
        ax.get_ylim3d(),
        ax.get_zlim3d()
    ])
    origin = np.mean(limits, axis=1)
    radius = 0.5 * np.max(np.abs(limits[:, 1] - limits[:, 0]))
    ax.set_xlim3d([origin[0] - radius, origin[0] + radius])
    ax.set_ylim3d([origin[1] - radius, origin[1] + radius])
    ax.set_zlim3d([origin[2] - radius, origin[2] + radius])

if __name__ == "__main__":

    print("Visualizing real dataset shapes and directors...")
    print("press 'm' to save the sequence, 'c' to continue without saving.")

    N_ELEM = 50
    ANGLE_SIZE = 4
    LENGTH = 0.5

    data = CosseratDataset_real(SEQUENCE)
    dataloader = DataLoader(data, batch_size=1, shuffle=False)

    shape_len = 3*(N_ELEM)
    dir_len = N_ELEM * ANGLE_SIZE
    
    for seq_id in range(len(dataloader)//51):
        real_shape_list = []
        pred_shape_list = []
        real_dir_list = []
        pred_dir_list = []
        real_curv_list = []
        pred_curv_list = []

        max_curv = 0.0
        print("Sequence ID: ", seq_id)
        with torch.no_grad():
            for jj, batch in enumerate(dataloader):
                if jj>=(N_ELEM+1)*seq_id and jj<(N_ELEM+1)*(seq_id+1):
                    init_shape = batch["init_shape"]
                    init_directors = batch["init_directors"]
                    action1 = batch["action1"]
                    action2 = batch["action2"]
                    arc = batch["arc"]
                    target_pos = batch["final_pos"]
                    target_dir = batch["final_dir"]
                    curv = batch["curvature"]
                    file = batch["file"]

                    
                    real_shape_list.append(target_pos.squeeze().detach().numpy())
                    real_dir_list.append(target_dir.squeeze().detach().numpy())

        
        _real_shape = np.array(real_shape_list)
        _real_dir = np.array(real_dir_list)
        _real_curv = np.array(real_curv_list)
        print("Real shape shape: ", _real_shape.shape)
        print("Real dir shape: ", _real_dir.shape)
        print("Real curv shape: ", _real_curv.shape)

        # compute real length
        diff = _real_shape[1:,:] - _real_shape[:-1,:]
        diff = np.linalg.norm(diff, axis=1)
        real_length = np.sum(diff)
        print("Real length: ", real_length)

        
        # convert directors to rotation vectors, then get d3, i.e. last column
        steps = len(real_dir_list)
        print("Steps: ", steps)
        SCALE = 0.005
        _real_mat = np.empty((steps, 3, 3))
        _real_d3 = np.empty((steps, 3))
        _real_d1 = np.empty((steps, 3))
        _real_d2 = np.empty((steps, 3))
        for t in range(steps):
            _real_mat[t,:,:] = quat_to_rot(_real_dir[t,:])#.transpose(1,0)
            #print(_real_mat[t,:,:])
            _real_d3[t,:] = _real_mat[t,:,2] * SCALE
            _real_d1[t,:] = _real_mat[t,:,0] * SCALE
            _real_d2[t,:] = _real_mat[t,:,1] * SCALE


        global last_key
        last_key = None
        fig = plt.figure()
        fig.canvas.mpl_connect('key_press_event', on_key)
        ax = fig.add_subplot(111, projection='3d')
        ax.set_title("Real vs Predicted Shape")

        # Plot real shape
        ax.plot(_real_shape[:,0], _real_shape[:,1], _real_shape[:,2], color='c', marker='o', label='Real Shape')
        ax.plot(_real_shape[-1,0], _real_shape[-1,1], _real_shape[-1,2], color='k', marker='o', label='Real Shape')
        if PLOT_AXES_ANGLES:
            for i in [0, -1]:
                ax.quiver(_real_shape[i, 0], _real_shape[i, 1], _real_shape[i, 2],
                        _real_d3[i, 0], _real_d3[i, 1], _real_d3[i, 2],
                        color='r', length=0.20, normalize=True, label='d3')
                ax.quiver(_real_shape[i, 0], _real_shape[i, 1], _real_shape[i, 2],
                        _real_d1[i, 0], _real_d1[i, 1], _real_d1[i, 2],
                        color='g', length=0.01, normalize=True)
                ax.quiver(_real_shape[i, 0], _real_shape[i, 1], _real_shape[i, 2],
                        _real_d2[i, 0], _real_d2[i, 1], _real_d2[i, 2],
                        color='b', length=0.01, normalize=True)
    
        ax.legend()



        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        if SET_AXES_EQUAL:
            ax.axis('equal')
        plt.show()
        if last_key == 'm':
            saved_files.append(file[0])
        elif last_key == 'c':
            print("Continued without saving.")

    # Save the list of saved files to a text file
    with open(FILE_PATH, 'w') as f:
        for file in saved_files: # file is a string
            f.write(file + '\n')
    print(f"Saved files list written to {FILE_PATH}")