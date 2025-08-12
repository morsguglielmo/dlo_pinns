'''
Read from positions and rotations files, transform the data to a format suitable for training a PINN model.
Add other needed inputs such as actions, youngs modulus and poisson ratio.
'''

import numpy as np
from pipy.utils import rot_to_rotvec, rot_to_quat, rpy_to_rot, quat_to_rot
from pipy.tf import Frame, Rotation, Vector
import tqdm
import matplotlib.pyplot as plt



TEST_PRINT = 0  # Set to True to print debug information and plots
SAVE = 1  # Set to True to save the processed data

SHAPES_PATH = "gen_shapes/dlo_shapes_20_1579.npy"
ROTATIONS_PATH = SHAPES_PATH.replace(".npy", "_rotations.npy")

CUSTOM_NAME = None # If you want to save with a custom name, set it here, otherwise it will be saved with the default name

E_RANGE = [1e5, 1e8]  # Young's modulus range
R_RANGE = [0.004, 0.008]  # Poisson's ratio range

def plot_pos_rot(positions: np.ndarray, rotations: np.ndarray):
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
    
    ax.set_title('Shape and Rotations')
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.legend()
    ax.axis('equal')
    plt.show()


def batch_rot_to_quat(full_rots: np.ndarray) -> np.ndarray:
    """
    Converts a batch of rotation matrices to quaternions.

    Args:
        full_rots (np.ndarray): An array of shape (N, 3, 3) containing the rotation matrices.

    Returns:
        full_quats (np.ndarray): An array of shape (N, 4) containing the quaternions.
    """
    full_quats = []
    for ii in range(full_rots.shape[0]):
        quat = rot_to_quat(full_rots[ii])
        quat = np.array([quat[0], quat[1], quat[2], quat[3]])
        full_quats.append(quat)
    full_quats = np.array(full_quats)

    return full_quats

def batch_quat_to_rot(full_quats: np.ndarray) -> np.ndarray:
    """
    Converts a batch of quaternions to rotation matrices.

    Args:
        full_quats (np.ndarray): An array of shape (N, 4) containing the quaternions.

    Returns:
        full_rots (np.ndarray): An array of shape (N, 3, 3) containing the rotation matrices.
    """
    full_rots = []
    for ii in range(full_quats.shape[0]):
        rot = quat_to_rot(full_quats[ii])
        full_rots.append(rot)
    full_rots = np.array(full_rots)

    return full_rots

def np_align_to_x_axis(init_shape: np.ndarray, 
                       init_directors: np.ndarray):
    """
    Find a rot matrix that aligns init shape to x axis
    Apply the same rot matrix to final shape and directors
    Args:
        init_shape: (n_elem+1, 3) array representing the initial shape of the DLO
        init_directors: (n_elem, 3, 3) array representing the initial directors of the DLO
    """
    first_elem = init_shape[0,:]
    last_elem = init_shape[-1,:]
    direction = last_elem - first_elem
    angle = -np.arctan2(direction[1], direction[0])
    # get the rotation matrix
    rot = np.array([[np.cos(angle), -np.sin(angle), 0],
                    [np.sin(angle), np.cos(angle), 0],
                    [0, 0, 1]])
    
    # apply rotation
    temp = np.reshape(init_shape, (init_shape.shape[0], init_shape.shape[1], 1))
    init_shape = np.matmul(rot, temp)

    init_directors = np.matmul(rot, init_directors)

    return init_shape.squeeze(), init_directors.squeeze()

def apply_transforms(positions: np.ndarray, 
                     rotations: np.ndarray):
    """
    Apply transformations to the positions and rotations to align the DLO to the x-axis.
    Args:
        positions: (n_elem+1, 3) array representing the positions of the DLO
        rotations: (n_elem, 3, 3) array representing the rotations of the DLO
    Returns:
        tuple: transformed positions and rotations
    """
    # transform
    centroid = np.mean(positions, axis=0)
    positions = positions - centroid
    positions, rotations = np_align_to_x_axis(positions, rotations)
    
    return positions, rotations

def sample_params():
    """
    Sample Young's modulus and Poisson's ratio from the defined ranges.
    Returns:
        tuple: (Young's modulus, Poisson's ratio)
    """
    youngs_modulus = np.random.uniform(E_RANGE[0], E_RANGE[1])
    youngs_modulus = youngs_modulus / 1e8  # normalize to [0, 1]
    poisson_ratio = np.random.uniform(R_RANGE[0], R_RANGE[1])
    poisson_ratio = (poisson_ratio - R_RANGE[0]) / (R_RANGE[1] - R_RANGE[0])  # normalize to [0, 1]
    
    return youngs_modulus, poisson_ratio

def sample_actions(positions: np.ndarray,
                   length = 0.5
                   ):
    """
    Sample actions for the DLO.
    Returns:
        tuple: (disp_1, disp_2, quat_1, quat_2)
    """
    lin_disp = 0.05  # linear displacement range
    ang_disp = np.pi / 4  # angular displacement range
    pos_end1 = positions[0, :]
    pos_end2 = positions[-1, :]

    feasible_action = False
    cnt = 0
    red_cnt = 0
    while not feasible_action:
        # Sample random displacements
        disp_1 = np.array([np.random.uniform(-lin_disp, lin_disp),
                           np.random.uniform(-lin_disp, lin_disp),
                           np.random.uniform(-lin_disp, lin_disp)])
        disp_2 = np.array([np.random.uniform(-lin_disp, lin_disp),
                           np.random.uniform(-lin_disp, lin_disp),
                           np.random.uniform(-lin_disp, lin_disp)])
        candidate_length = np.linalg.norm((pos_end1 + disp_1) - (pos_end2 + disp_2))
        if candidate_length < length:
            feasible_action = True
        else:
            # every 5 iterations, reduce the linear displacement
            cnt += 1
            if cnt > 5:
                lin_disp *= 0.5
                red_cnt += 1
                cnt = 0
    # Sample random rotations
    roll_1 = np.random.uniform(-ang_disp, ang_disp)
    roll_2 = np.random.uniform(-ang_disp, ang_disp)
    pitch_1 = np.random.uniform(-ang_disp, ang_disp)
    pitch_2 = np.random.uniform(-ang_disp, ang_disp)

    rot_1 = Rotation()
    rot_2 = Rotation()
    rot_1.do_rotX(roll_1)
    rot_1.do_rotY(pitch_1)
    rot_2.do_rotX(roll_2)
    rot_2.do_rotY(pitch_2)

    quat1 = rot_to_quat(rot_1.to_numpy())
    quat1 = np.array([quat1[0], quat1[1], quat1[2], quat1[3]])
    quat2 = rot_to_quat(rot_2.to_numpy())
    quat2 = np.array([quat2[0], quat2[1], quat2[2], quat2[3]])

    return disp_1, disp_2, quat1, quat2, red_cnt




if __name__ == "__main__":

    # load
    shapes = np.load(SHAPES_PATH, allow_pickle=True)
    rotations = np.load(ROTATIONS_PATH, allow_pickle=True)
    print("rotations shape:", rotations.shape)

    print("shapes shape:", shapes.shape)

    assert shapes.shape[0] == rotations.shape[0], "Shapes and rotations batches must be the same size"
    assert shapes.shape[1] == rotations.shape[1], "Shapes and rotations must have the same number of elements"
    n_shapes = shapes.shape[0]

    red_cnt_list = []
    youngs_modulus = np.empty(n_shapes)
    action1 = np.empty((n_shapes, 7))
    action2 = np.empty((n_shapes, 7))
    radius = np.empty(n_shapes)
    for ii in tqdm.tqdm(range(n_shapes)):
        # transform
        rots = batch_quat_to_rot(rotations[ii])
        old_rots = batch_quat_to_rot(rotations[ii])
        shape, rots = apply_transforms(shapes[ii], rots)
        shapes[ii] = shape
        rotations[ii] = batch_rot_to_quat(rots)

        # params
        youngs, rad = sample_params()

        # actions
        disp_1, disp_2, quat1, quat2, red_cnt = sample_actions(shapes[ii])
        red_cnt_list.append(red_cnt)
        act1 = np.array([disp_1[0], disp_1[1], disp_1[2], quat1[0], quat1[1], quat1[2], quat1[3]])
        act2 = np.array([disp_2[0], disp_2[1], disp_2[2], quat2[0], quat2[1], quat2[2], quat2[3]])

        action1[ii] = act1
        action2[ii] = act2
        youngs_modulus[ii] = youngs
        radius[ii] = rad

        if TEST_PRINT:
            print(f"Shape {ii}:")
            print(f"  Young's modulus: {youngs}")
            print(f"  Poisson's ratio: {rad}")
            print(f"  Action 1: {act1}")
            print(f"  Action 2: {act2}")

            # plot the shape and rotations
            plot_pos_rot(shapes[ii], rots)

    if SAVE:
        # bring to pyelastica format
        print("shape", shapes.shape)
        print("rotations", rotations.shape)
        shapes = np.moveaxis(shapes, 1, 2)
        rotations = np.moveaxis(rotations, 1, 2)
        print("shape", shapes.shape)
        print("rotations", rotations.shape)
        # save
        name = SHAPES_PATH.replace(".npy", "_full_data.npz") if CUSTOM_NAME is None else CUSTOM_NAME
        np.savez(name, 
                init_shape=shapes, 
                init_directors=rotations, 
                youngs_modulus=youngs_modulus, 
                radius = radius,
                    action1=action1,
                    action2=action2)
        print(f"Saved data to {name}")

    print("Reductions count:", np.sum(red_cnt_list))
    
    