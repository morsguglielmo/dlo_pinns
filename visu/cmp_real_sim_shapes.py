'''
script to show and compare data from real and simulated shapes.
Plot whole shapes and rotations.
'''

import torch
import numpy as np
import matplotlib.pyplot as plt

import sys
import os
sys.path.insert(1, os.path.join(sys.path[0], '..')) 
from dataset import CosseratDataset_real, CosseratDataset_static
from gen_collocation_dataset import batch_quat_to_rot


REAL_FOLDER = "data_black_20250701_1"
SIM_FOLDER = "transfer/transfer_E_1.00E+08_R_6.0"

def plot_pos_rot_multi(ax, positions: np.ndarray, rotations: np.ndarray, rots_to_plot = [0], tcp_pos=None, label = None):
    """
    Plot the positions and rotations of a shape.

    Args:
        ax (matplotlib.axes._subplots.Axes3DSubplot): The axes to plot on.
        positions (np.ndarray): The positions of the shape. (N, 3) shape where N is the number of points.
        rotations (np.ndarray): The rotations of the shape.  (N, 3, 3) shape where N is the number of points.
        rots_to_plot (list): List of indices to plot the rotations for.
        tcp_pos (tuple): Tuple of two positions for the TCP (left and right).
    """
    label = label if label is not None else 'Shape'
    ax.plot(positions[:, 0], positions[:, 1], positions[:, 2], label= label)
    ax.plot(positions[0, 0], positions[0, 1], positions[0, 2], marker='x', color='k', label='Start Point')
    ax.plot(positions[-1, 0], positions[-1, 1], positions[-1, 2], marker='x', color='r', label='End Point')
    
    for ii in rots_to_plot:
        pos = positions[ii]
        rot = rotations[ii]
        e1, e2, e3 = rot[:, 0], rot[:, 1], rot[:, 2]
        ax.quiver(pos[0], pos[1], pos[2],
                e1[0], e1[1], e1[2],
                length=0.1, color='b', label='Rotation E1' if ii == 0 else "")
        ax.quiver(pos[0], pos[1], pos[2],
                e2[0], e2[1], e2[2],
                length=0.1, color='c', label='Rotation E2' if ii == 0 else "")
        ax.quiver(pos[0], pos[1], pos[2],
                e3[0], e3[1], e3[2],
                length=0.1, color='m', label='Rotation E3' if ii == 0 else "")
    if tcp_pos is not None:
        ax.scatter(tcp_pos[0][0], tcp_pos[0][1], tcp_pos[0][2], color='r', label='TCP Left')
        ax.scatter(tcp_pos[1][0], tcp_pos[1][1], tcp_pos[1][2], color='g', label='TCP Right')
    
    ax.set_title('Shape and Rotations')
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.legend()
    #ax.axis('equal')

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    N_POINTS = 51 * 4
    # load real data
    real_dataset = CosseratDataset_real(REAL_FOLDER, n_data=N_POINTS)
    real_loader = torch.utils.data.DataLoader(real_dataset, batch_size=51)
    # load simulated data
    sim_dataset = CosseratDataset_static(SIM_FOLDER, n_data=N_POINTS)
    sim_loader = torch.utils.data.DataLoader(sim_dataset, batch_size=51)

    for real_data, sim_data in zip(real_loader, sim_loader):
        
        if 1:
            real_positions = real_data["final_pos"]
            real_directors = real_data["final_dir"]
            sim_positions = sim_data["final_pos"]
            sim_directors = sim_data["final_dir"]
        else:
            real_positions = real_data["init_shape"][0,:,:].transpose(1,0)
            real_directors = real_data["init_directors"][0,:,:].transpose(1,0)
            sim_positions = sim_data["init_shape"][0,:,:].transpose(1,0)
            sim_directors = sim_data["init_directors"][0,:,:].transpose(1,0)
        print("real positions:", real_positions.shape)
        print("sim positions:", sim_positions.shape)
        print("real directors:", real_directors.shape)
        print("sim directors:", sim_directors.shape)

        # to numpy
        real_positions_np = real_positions.cpu().numpy()
        real_directors_np = real_directors.cpu().numpy()
        sim_positions_np = sim_positions.cpu().numpy()
        sim_directors_np = sim_directors.cpu().numpy()
        
        # quat to rotation
        real_rots_np = batch_quat_to_rot(real_directors_np)
        sim_rots_np = batch_quat_to_rot(sim_directors_np)

        # plot
        rots_to_plot = [0, 20, 50]
        fig = plt.figure()
        ax0 = fig.add_subplot(111, projection='3d')
        #ax1 = fig.add_subplot(111, projection='3d')
        plot_pos_rot_multi(ax0, real_positions_np, real_rots_np, rots_to_plot, tcp_pos=None, label='Real Shape')
        plot_pos_rot_multi(ax0, sim_positions_np, sim_rots_np, rots_to_plot, tcp_pos=None, label='Simulated Shape')
        plt.show()


