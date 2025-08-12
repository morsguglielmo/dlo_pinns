'''
Script to compare the generated rotation wrt pyelastica rotations.
'''

import numpy as np
from torch.utils.data import DataLoader
from pipy.utils import quat_to_rot
import matplotlib.pyplot as plt

import sys
import os
sys.path.insert(1, os.path.join(sys.path[0], '..')) 
from gen_rotations import get_rotations_slerp
from dataset import CosseratDataset_static


PYELASTICA_DATA_PATH = "data50_split/train"

def plot_comp_pos_rot(positions: np.ndarray, rotations_a: np.ndarray, rotations_b: np.ndarray):
    """
    Plot the positions and rotations of a shape.

    Args:
        positions (np.ndarray): The positions of the shape.
        rotations (np.ndarray): The rotations of the shape.
    """
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    ax.plot(positions[:, 0], positions[:, 1], positions[:, 2], label='Shape')
    
    for ii in range(positions.shape[0]):
        if ii%3 == 0:
            pos = positions[ii]
            rot = rotations_a[ii]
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
            
            rot = rotations_b[ii]
            e1, e2, e3 = rot[:, 0], rot[:, 1], rot[:, 2]
            ax.quiver(pos[0], pos[1], pos[2],
                    e1[0], e1[1], e1[2],
                    length=0.1, color='r', label='Rotation E1' if ii == 0 else "")
            ax.quiver(pos[0], pos[1], pos[2],
                    e2[0], e2[1], e2[2],
                    length=0.1, color='y', label='Rotation E2' if ii == 0 else "")
            ax.quiver(pos[0], pos[1], pos[2],
                    e3[0], e3[1], e3[2],
                    length=0.1, color='k', label='Rotation E3' if ii == 0 else "")
            
    
    ax.set_title('Shape and Rotations')
    ax.legend()
    ax.axis('equal')
    plt.show()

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

def get_pyelastica_dataloader(n_data: int = 500):

    dataset = CosseratDataset_static(PYELASTICA_DATA_PATH, n_data=n_data)
    loader = DataLoader(dataset, batch_size=1, shuffle=True, drop_last=True)
    return loader

def compare_rotations(loader,
                      test_plot: bool = False):
    print("len loader:", len(loader))
    angle_errors = []
    for ii, batch in enumerate(loader):
        if ii % 51 == 0:
        
            init_shape = batch["init_shape"].squeeze(0)
            batch_len = init_shape.shape[-1]
            init_directors = batch["init_directors"].squeeze(0)
            #print("init_shape shape:", init_shape.shape)
            #print("init_directors shape:", init_directors.shape)

            q0 = init_directors[:,0].numpy().squeeze()
            q1 = init_directors[:,-1].numpy().squeeze()
            #print("q0 shape:", q0.shape)
            #print("q1 shape:", q1.shape)

            positions = np.moveaxis(init_shape.numpy(), 0, 1)
            elastica_rotations = np.moveaxis(init_directors.numpy(), 0, 1)
            #print("positions shape:", positions.shape)
            #print("elastica rotations shape:", elastica_rotations.shape)

            rot0 = quat_to_rot(q0)
            rot1 = quat_to_rot(q1)
            ends_rots = np.array([rot0, rot1])
            #print("Ends rotations shape:", ends_rots.shape)
            gen_rotations = get_rotations_slerp(positions, ends_rots=ends_rots)
            #print("Generated rotations shape:", gen_rotations.shape)
            if 0:
                print("elastica frame0:", elastica_rotations[0])
                print("gen frame0:", gen_rotations[0])
                print("elastica frame1:", elastica_rotations[-1])
                print("gen frame1:", gen_rotations[-1])


            angle_errors.append(angle_error(elastica_rotations, gen_rotations))

            if test_plot:
                # converting quats to rots
                elastica_rots = []
                for jj in range(batch_len):
                    elastica_rots.append(quat_to_rot(elastica_rotations[jj]))
                elastica_rots = np.array(elastica_rots)
                #print("Elastica rotations shape:", elastica_rots.shape)

                gen_rots = []
                for jj in range(batch_len):
                    gen_rots.append(quat_to_rot(gen_rotations[jj]))
                gen_rots = np.array(gen_rots)
                #print("Generated rotations shape:", gen_rots.shape)

                #plot_pos_rot(positions, elastica_rots)
                #plot_pos_rot(positions, gen_rots)
                plot_comp_pos_rot(positions, elastica_rots, gen_rots)

    angle_errors = np.concatenate(angle_errors, axis=0)
    print("Angle errors shape:", angle_errors.shape)
    print("Angle errors mean:", np.mean(angle_errors))
    print("Angle errors std:", np.std(angle_errors))
    #print("Angle errors:", angle_errors)


    



if __name__ == "__main__":
    n_data = 10000  # Number of data samples to load
    loader = get_pyelastica_dataloader(n_data)
    compare_rotations(loader, test_plot=1) # 23° mean error, 24° std