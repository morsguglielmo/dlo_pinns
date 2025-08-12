'''
Reads DLO shapes from a file and generates rotations for each shape.
'''

import numpy as np
import matplotlib.pyplot as plt
from pipy.utils import rot_to_quat, rpy_to_rot, quat_to_rot
from operators import np_quat_slerp
import time
import tqdm


SHAPES_PATH = "gen_shapes/dlo_shapes_20_1579.npy"

SAVE_TO_FILE = 1
TEST_PLOT = 0
        

def get_rotations(positions: np.ndarray,
                  test_plot: bool = False
                  ) -> np.ndarray:
    
    zz = np.array([0, 0, 1])
    # get all tangent unitary vectors
    rots = []
    vectors = positions[1:] - positions[:-1]
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    for ii in range(vectors.shape[0]):
        vector = vectors[ii]
        cross = np.cross(zz, vector)
        sine = np.linalg.norm(cross)
        cosine = np.dot(zz, vector)
        skew_symmetric = np.array([[0, -cross[2], cross[1]],
                                [cross[2], 0, -cross[0]],
                                [-cross[1], cross[0], 0]])
        rotation_matrix = np.eye(3) + skew_symmetric + np.dot(skew_symmetric, skew_symmetric) * (1 - cosine) / (sine ** 2)
        rots.append(rotation_matrix)
    rots = np.array(rots)
    full_rots = np.empty((positions.shape[0], 3, 3))
    full_rots[0] = rotations[0]
    full_rots[-1] = rotations[1]
    for ii in range(1, positions.shape[0] - 1):
        q0 = rot_to_quat(rots[ii-1])
        q1 = rot_to_quat(rots[ii])
        q0 = np.array([q0[0], q0[1], q0[2], q0[3]])
        q1 = np.array([q1[0], q1[1], q1[2], q1[3]])
        q = np_quat_slerp(q0, q1, 0.5)
        full_rots[ii] = quat_to_rot(q)

    full_rots = np.array(full_rots)
    if test_plot:
        plot_pos_rot(positions, full_rots)

    return full_rots

def get_tangent_vectors(positions: np.ndarray) -> np.ndarray:
    '''
    Get tangent unitary vectors
    Args:
        positions (np.ndarray): An array of shape (N, 3) representing the positions in 3D space.
    Returns:
        full_z (np.ndarray): An array of shape (N, 3) containing the tangent unitary vectors.
    '''

    full_z = np.empty((positions.shape[0], 3))
    vectors = positions[1:] - positions[:-1]
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    for ii in range(1, positions.shape[0]-1):
        # slerp interpolation on vectors, to map from N vectors to N+1 vectors
        vec = np_quat_slerp(vectors[ii-1], vectors[ii], 0.5)
        full_z[ii] = vec
    full_z[0] = vectors[0]
    full_z[-1] = vectors[-1]
    full_z /= np.linalg.norm(full_z, axis=1, keepdims=True)

    return full_z

def sample_ends_rots(full_z: np.ndarray,
                     random_z_rotation = True
                     ) -> np.ndarray:
    """
    Samples the rotation matrices for the two ends of the shape.

    Args:
        full_z (np.ndarray): An array of shape (N, 3) representing the tangent vectors.
        random_z_rotation (bool): If True, applies a random rotation around the z-axis to the ends' rotations.

    Returns:
        ends_rots (np.ndarray): An array of shape (2, 3, 3) containing the rotation matrices for the two ends.
    """
    zz = np.array([0, 0, 1])
    ends_rots = []
    if random_z_rotation:
        # rotate of a random amount around z
        angle = np.random.uniform(-np.pi/4, np.pi/4)
        rpy = np.array([0, 0, angle])  # roll, pitch, yaw
        rotation_z = rpy_to_rot(rpy)
    for ii in [0, full_z.shape[0]-1]:
        vector = full_z[ii]
        cross = np.cross(zz, vector)
        sine = np.linalg.norm(cross)
        cosine = np.dot(zz, vector)
        skew_symmetric = np.array([[0, -cross[2], cross[1]],
                                [cross[2], 0, -cross[0]],
                                [-cross[1], cross[0], 0]])
        rotation_matrix = np.eye(3) + skew_symmetric + np.dot(skew_symmetric, skew_symmetric) * (1 - cosine) / (sine ** 2)
        '''
        if random_z_rotation:
            # rotate of a random amount around z
            angle = np.random.uniform(-np.pi/4, np.pi/4)
            rpy = np.array([0, 0, angle])  # roll, pitch, yaw
            rotation_z = rpy_to_rot(rpy)
        '''
        if random_z_rotation:
            rotation_matrix = np.dot(rotation_matrix, rotation_z) # same rotation to both ends
        ends_rots.append(rotation_matrix)
    ends_rots = np.array(ends_rots)

    return ends_rots

def interpolate_ends_frames_og(ends_rots: np.ndarray, full_z: np.ndarray) -> np.ndarray:
    """
    Interpolates the rotation matrices for the two ends of the shape using spherical linear interpolation (SLERP).
    Args:
        ends_rots (np.ndarray): An array of shape (2, 3, 3) containing the rotation matrices for the two ends.
        full_z (np.ndarray): An array of shape (N, 3) representing the tangent vectors.
    Returns:
        full_rots (np.ndarray): An array of shape (N, 3, 3) containing the interpolated rotation matrices.
    """
    x0 = ends_rots[0][:, 0]
    x1 = ends_rots[1][:, 0]
    full_x = np.empty((full_z.shape[0], 3))
    full_x[0] = x0
    full_x[-1] = x1

    t = np.linspace(0, 1, full_z.shape[0])
    # slerp interpolation on x
    for ii in range(1, full_z.shape[0]-1):
        _x = np_quat_slerp(x0, x1, t[ii])
        full_x[ii] = _x
    full_x /= np.linalg.norm(full_x, axis=1, keepdims=True)

    full_y = np.empty((full_z.shape[0], 3))
    for ii in range(full_z.shape[0]):
        y = np.cross(full_z[ii], full_x[ii])
        full_y[ii] = y
    full_y /= np.linalg.norm(full_y, axis=1, keepdims=True)
    full_rots = np.empty((full_z.shape[0], 3, 3))
    for ii in range(full_z.shape[0]):
        full_rots[ii] = np.array([full_x[ii], full_y[ii], full_z[ii]]).T
    
    return full_rots

def interpolate_ends_frames_same_z_ends(ends_rots: np.ndarray, full_z: np.ndarray) -> np.ndarray:
    """
    Interpolates the rotation matrices for the two ends of the shape using spherical linear interpolation (SLERP).
    Args:
        ends_rots (np.ndarray): An array of shape (2, 3, 3) containing the rotation matrices for the two ends.
        full_z (np.ndarray): An array of shape (N, 3) representing the tangent vectors.
    Returns:
        full_rots (np.ndarray): An array of shape (N, 3, 3) containing the interpolated rotation matrices.
    """
    x0 = ends_rots[0][:, 0]
    x1 = ends_rots[1][:, 0]
    full_x = np.empty((full_z.shape[0], 3))
    full_x[0] = x0
    full_x[-1] = x1
    full_z[0] = ends_rots[0][:, 2]  # z-axis of the first end
    full_z[-1] = ends_rots[1][:, 2]  #

    t = np.linspace(0, 1, full_z.shape[0])
    # slerp interpolation on x
    for ii in range(1, full_z.shape[0]-1):
        _x = np_quat_slerp(x0, x1, t[ii])
        full_x[ii] = _x
    full_x /= np.linalg.norm(full_x, axis=1, keepdims=True)

    full_y = np.empty((full_z.shape[0], 3))
    for ii in range(full_z.shape[0]):
        y = np.cross(full_z[ii], full_x[ii])
        full_y[ii] = y
    full_y /= np.linalg.norm(full_y, axis=1, keepdims=True)

    # ensure the rotation matrices are orthogonal - > re-compute x
    for ii in range(1, full_z.shape[0]-1):
        x = np.cross(full_y[ii], full_z[ii])
        full_x[ii] = x
    full_x /= np.linalg.norm(full_x, axis=1, keepdims=True)

    full_rots = np.empty((full_z.shape[0], 3, 3))
    for ii in range(full_z.shape[0]):
        full_rots[ii] = np.array([full_x[ii], full_y[ii], full_z[ii]]).T
    '''
    # alternative way to ensure orthogonality, to check
    for ii in range(full_rots.shape[0]):
        # ensure the rotation matrices are orthogonal
        full_rots[ii] = np.linalg.qr(full_rots[ii])[0]
    '''
    # test determinants
    #dets = np.linalg.det(full_rots)
    #print("Determinants of the rotation matrices:", dets)
    
    return full_rots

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

def get_rotations_slerp(positions: np.ndarray,
                          test_plot: bool = False,
                          ends_rots: np.ndarray = None
                          ) -> np.ndarray:
    
    zz = np.array([0, 0, 1])

    #########################################################################################
    # get all tangent unitary vectors: to do also on real data
    full_z = get_tangent_vectors(positions)

    #########################################################################################
    # Getting rotation matrices for the two ends: these are collected from the lab setup
    if ends_rots is None:
        ends_rots = sample_ends_rots(full_z)

    ##############################################################################################
    # Interpolating the ends frames: to do also on real data

    full_rots = interpolate_ends_frames_same_z_ends(ends_rots, full_z)

    ###############################################################################################
    if test_plot:
        plot_pos_rot(positions, full_rots)

    ###############################################################################################
    # converting to quats
    full_quats = batch_rot_to_quat(full_rots)

    return full_quats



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
    ax.legend()
    ax.axis('equal')
    plt.show()


if __name__ == "__main__":
    # Load the DLO shapes from a file
    shapes = np.load(SHAPES_PATH, allow_pickle=True)

    n_shapes = shapes.shape[0]
    print(f"Number of shapes: {n_shapes}")

    rotations = []
    start = time.time()
    for ii in tqdm.tqdm(range(n_shapes), desc="Computing rotations"):
        shape = shapes[ii]

        rot = get_rotations_slerp(shape, test_plot=TEST_PLOT)
        rotations.append(rot)

    end = time.time()
    print(f"Time taken to compute rotations: {end - start:.2f} seconds, avg: {(end - start) / n_shapes:.2f} seconds per shape")
    rotations = np.array(rotations)
    print(f"Rotations shape: {rotations.shape}")

    if SAVE_TO_FILE:
        name = SHAPES_PATH.split("/")[-1].replace(".npy", "_rotations.npy")
        np.save(f"gen_shapes/{name}", rotations)
        print(f"Rotations saved to gen_shapes/{name}")