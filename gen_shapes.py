'''
Script to generate DLO shapes (and angles) to be used as collocatoin points for the physics loss computation.
'''

import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import CubicSpline
from scipy.interpolate import interp1d
import tqdm

GEN_SHAPES_FOLDER = 'gen_shapes'
SAVE_TO_FILE = 1 # Save the generated shapes to a file
TEST_PLOT = 0 # Plot the generated shapes for testing
CHECK_ENDS_DISTRIBUTION = 0

N_SHAPES = 20  # Number of shapes to generate

LENGTH = 0.5  # Length of the DLO
N_ELEM = 50
N_RUNS = 100

END_0_X_LIMITS = [-0.25, -0.2] 
END_1_X_LIMITS = [0.2, 0.25]
END_0_Y_LIMITS = [-0.06, 0.06]
END_1_Y_LIMITS = [-0.06, 0.06]
END_0_Z_LIMITS = [-0.1, 0.1]
END_1_Z_LIMITS = [-0.1, 0.1]

def get_ends_positions():
    '''
    Generate random end positions for the DLO.
    Returns:
        end_0: np.array, position of the first end
        end_1: np.array, position of the second end
    '''
    end_0_x = np.random.uniform(END_0_X_LIMITS[0], END_0_X_LIMITS[1])
    end_0_y = np.random.uniform(END_0_Y_LIMITS[0], END_0_Y_LIMITS[1])
    end_0_z = np.random.uniform(END_0_Z_LIMITS[0], END_0_Z_LIMITS[1])

    end_1_x = np.random.uniform(END_1_X_LIMITS[0], END_1_X_LIMITS[1])
    end_1_y = np.random.uniform(END_1_Y_LIMITS[0], END_1_Y_LIMITS[1])
    end_1_z = np.random.uniform(END_1_Z_LIMITS[0], END_1_Z_LIMITS[1])

    end_0 = np.array([end_0_x, end_0_y, end_0_z])
    end_1 = np.array([end_1_x, end_1_y, end_1_z])

    dist = np.linalg.norm(end_1 - end_0)
    if dist > LENGTH and 0:
        # If the distance between the ends is less than the length of the DLO, regenerate the positions
        return get_ends_positions()
    return end_0, end_1, dist

def test_genaration():
    end_0_list = []
    end_1_list = []
    for ii in range(N_RUNS):
        end_0, end_1, _ = get_ends_positions()
        end_0_list.append(end_0)
        end_1_list.append(end_1)
    end_0_list = np.array(end_0_list)
    end_1_list = np.array(end_1_list)

    # Scatter plot of the end positions
    fig = plt.figure(figsize=(10, 10))
    ax = fig.add_subplot(111, projection='3d')
    ax.scatter(end_0_list[:, 0], end_0_list[:, 1], end_0_list[:, 2], c='r', label='End 0')
    ax.scatter(end_1_list[:, 0], end_1_list[:, 1], end_1_list[:, 2], c='b', label='End 1')
    # segment lines between end points
    for i in range(N_RUNS):
        ax.plot([end_0_list[i, 0], end_1_list[i, 0]], 
                [end_0_list[i, 1], end_1_list[i, 1]], 
                [end_0_list[i, 2], end_1_list[i, 2]], c='gray', alpha=0.5)
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title('End Positions of the DLO')
    ax.legend()
    ax.axis('equal')
    
    plt.show()

def add_middle_points(end_0: np.array, 
                      end_1: np.array,
                      n_middle_points = 4,
                      disp_mag = 0.03,
                      test_plot = False) -> np.array:
    '''
    Generate the middle points of the DLO.
    Args:
        end_0: np.array, position of the first end
        end_1: np.array, position of the second end
        n_middle_points: int, number of points to generate between the ends
    Returns:
        coarse_shape: np.array, ends + middle points
    '''
    positions = []
    k_gravity = np.random.uniform(2.0, 3.0)  # Random gravity factor to simulate gravity effect
    k_lateral = np.random.uniform(-1.0, 1.0)
    for ii in range(n_middle_points+2):
        alpha = ii / (n_middle_points + 1)
        pos = alpha * end_0 + (1 - alpha) * end_1
        positions.append(pos)
    coarse_shape = np.array(positions)
    # Adding random displacement to the middle points
    random_displacement = np.random.uniform(-disp_mag, disp_mag, size=coarse_shape.shape)
    random_displacement[0, :] *= 0.0  # No displacement for the first end
    random_displacement[-1, :] *= 0.0  # No displacement for the second end
    # gravity displecement: add z displecement towards the ground to the middle points to simulate gravity
    n_points = coarse_shape.shape[0]
    alpha = np.linspace(0, 1, n_points)
    gravity_profile = np.sin(np.pi * alpha)  # Sag is max at the middle
    #print(gravity_profile.shape)
    random_displacement[1:-1, 2] -= disp_mag * k_gravity * gravity_profile[1:-1]
    random_displacement[1:-1, 1] -= disp_mag * k_lateral * gravity_profile[1:-1]
    coarse_shape += random_displacement


    if test_plot:
        fig = plt.figure(figsize=(10, 10))
        ax = fig.add_subplot(111, projection='3d')
        ax.scatter(coarse_shape[:, 0], coarse_shape[:, 1], coarse_shape[:, 2], c='g', label='Coarse Shape')
        ax.plot([end_0[0], end_1[0]], [end_0[1], end_1[1]], [end_0[2], end_1[2]], c='gray', alpha=0.5)
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.set_title('Coarse Shape of the DLO')
        ax.legend()
        plt.show()
    return coarse_shape

def spline_interpolation(coarse_shape: np.array, 
                         n_elem: int, 
                         test_plot=False) -> np.array:
    '''
    Perform spline interpolation on the coarse shape to generate a fine shape.
    Args:
        coarse_shape: np.array, ends + middle points
        n_elem: int, number of elements in the fine shape
    Returns:
        fine_shape: np.array, fine shape after interpolation
    '''
    t = np.linspace(0, 1, len(coarse_shape))
    cs_x = CubicSpline(t, coarse_shape[:, 0])
    cs_y = CubicSpline(t, coarse_shape[:, 1])
    cs_z = CubicSpline(t, coarse_shape[:, 2])
    t_fine = np.linspace(0, 1, n_elem)
    fine_shape = np.array([cs_x(t_fine), cs_y(t_fine), cs_z(t_fine)]).T
    dist_segments = fine_shape[1:] - fine_shape[:-1]
    norm_segments = np.linalg.norm(dist_segments, axis=1)
    total_length = np.sum(norm_segments)

    if test_plot:
        fig = plt.figure(figsize=(10, 10))
        ax = fig.add_subplot(111, projection='3d')
        ax.plot(fine_shape[:, 0], fine_shape[:, 1], fine_shape[:, 2], c='b', label='Fine Shape')
        ax.scatter(coarse_shape[:, 0], coarse_shape[:, 1], coarse_shape[:, 2], c='g', label='Coarse Shape', alpha=0.5)
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.set_title('Fine Shape of the DLO after Spline Interpolation')
        ax.legend()
        ax.axis('equal')
        plt.tight_layout()
        plt.grid()
        plt.show()
    return fine_shape

def crop_to_length(fine_shape: np.array, 
                   target_length: float,
                   test_plot = False) -> np.array:
    '''
    Crop the fine shape to the specified length.
    Args:
        fine_shape: np.array, fine shape after interpolation
        length: float, length to crop to
    Returns:
        cropped_shape: np.array, fine shape cropped to the specified length
    '''
    dlo_length = np.linalg.norm(fine_shape[1:] - fine_shape[:-1], axis=1).sum()
    if dlo_length < target_length:
        raise ValueError(f'DLO length {dlo_length:.4f} is less than the specified length {target_length:.4f}. Cannot crop.')
    else:
        print(f'DLO length {dlo_length:.4f} is greater than the specified length {target_length:.4f}. Cropping...')
        diff = dlo_length - target_length
        print(f'Difference between DLO length and target length: {diff:.4f} m')
        ratio = diff / dlo_length
        subsegment_length = np.linalg.norm(fine_shape[1:] - fine_shape[:-1], axis=1).mean()
        print(f'Subsegment length: {subsegment_length:.4f} m')
        points_to_remove = int(diff / subsegment_length)
        print(f'Number of points to remove: {points_to_remove}')
        #points_to_remove = int(fine_shape.shape[0] * ratio)
        left_points_to_remove = points_to_remove // 2
        right_points_to_remove = points_to_remove - left_points_to_remove
        cropped_shape = fine_shape[left_points_to_remove:-right_points_to_remove, :]
        print(f'Removed {points_to_remove} points from the fine shape. New shape length: {cropped_shape.shape[0]}')
        new_length = np.linalg.norm(cropped_shape[1:] - cropped_shape[:-1], axis=1).sum()
        print(f'New length of the cropped shape: {new_length:.4f} m')
    if test_plot:
        fig = plt.figure(figsize=(10, 10))
        ax = fig.add_subplot(111, projection='3d')
        ax.scatter(cropped_shape[:, 0], cropped_shape[:, 1], cropped_shape[:, 2], c='r', label='Cropped Shape')
        ax.plot(fine_shape[:, 0], fine_shape[:, 1], fine_shape[:, 2], c='b', label='Fine Shape')
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.set_title('Cropped Shape of the DLO')
        ax.legend()
        ax.axis('equal')
        plt.tight_layout()
        plt.grid()
        plt.show()
    return cropped_shape, new_length

def arc_length_resample(fine_shape: np.array, 
                        target_length = 0.5, 
                        n_points = 50,
                        test_plot = False) -> np.array:
    segs = fine_shape[1:] - fine_shape[:-1]
    seg_lengths = np.linalg.norm(segs, axis=1)
    arc_lengths = np.insert(np.cumsum(seg_lengths), 0, 0.0)

    if arc_lengths[-1] < target_length:
        raise ValueError(f"Shape length {arc_lengths[-1]:.4f} is less than target {target_length}")

    # Interpolators for x, y, z over arc length
    fx = interp1d(arc_lengths, fine_shape[:, 0])
    fy = interp1d(arc_lengths, fine_shape[:, 1])
    fz = interp1d(arc_lengths, fine_shape[:, 2])

    arc_resample = np.linspace(0, target_length, n_points)
    resampled = np.vstack([fx(arc_resample), fy(arc_resample), fz(arc_resample)]).T
    length = np.linalg.norm(resampled[1:] - resampled[:-1], axis=1).sum()

    if test_plot:
        fig = plt.figure(figsize=(10, 10))
        ax = fig.add_subplot(111, projection='3d')
        ax.plot(fine_shape[:, 0], fine_shape[:, 1], fine_shape[:, 2], c='b', label='Original Fine Shape')
        ax.scatter(resampled[:, 0], resampled[:, 1], resampled[:, 2], c='r', label='Resampled Shape')
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.set_title('Arc Length Resampling of the DLO')
        ax.legend()
        ax.axis('equal')
        plt.tight_layout()
        plt.grid()
        plt.show()


    return resampled, length

from scipy.interpolate import interp1d

def symmetric_arc_crop(fine_shape: np.ndarray, target_length: float, n_points=51, test_plot=False) -> tuple:
    """
    Crop a fine shape symmetrically from both ends to retain the sagging middle,
    preserving a total arc length of `target_length`.

    Returns:
        cropped_shape: np.ndarray of shape (n_points, 3)
    """
    # Calculate segment lengths and arc length
    segments = fine_shape[1:] - fine_shape[:-1]
    seg_lengths = np.linalg.norm(segments, axis=1)
    arc_lengths = np.insert(np.cumsum(seg_lengths), 0, 0.0)
    total_length = arc_lengths[-1]

    if total_length < target_length:
        raise ValueError(f"Shape length {total_length:.4f} < target {target_length:.4f}")

    # Compute start and end of the cropped segment in arc-length space
    excess = total_length - target_length
    start_s = excess / 2
    end_s = total_length - (excess / 2)

    # Interpolation functions for each axis
    fx = interp1d(arc_lengths, fine_shape[:, 0])
    fy = interp1d(arc_lengths, fine_shape[:, 1])
    fz = interp1d(arc_lengths, fine_shape[:, 2])

    # Uniform resampling in the cropped arc-length segment
    arc_samples = np.linspace(start_s, end_s, n_points)
    #print("arc samples shape:", arc_samples.shape)
    cropped_shape = np.vstack([fx(arc_samples), fy(arc_samples), fz(arc_samples)]).T
    new_length = np.linalg.norm(cropped_shape[1:] - cropped_shape[:-1], axis=1).sum()

    if test_plot:
        fig = plt.figure(figsize=(10, 10))
        ax = fig.add_subplot(111, projection='3d')
        ax.plot(fine_shape[:, 0], fine_shape[:, 1], fine_shape[:, 2], c='b', label='Original Fine Shape')
        ax.scatter(cropped_shape[:, 0], cropped_shape[:, 1], cropped_shape[:, 2], c='r', label='Cropped Shape')
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.set_title('Symmetric Arc Crop of the DLO')
        ax.legend()
        ax.axis('equal')
        plt.tight_layout()
        plt.grid()
        plt.show()

    return cropped_shape, new_length


if __name__ == '__main__':
    lengths = []
    init_lengths = []
    errors = 0
    final_shapes = []
    end1 = []
    end2 = []
    for ii in tqdm.tqdm(range(N_SHAPES), desc='Generating DLO shapes'):
        end_0, end_1, init_length = get_ends_positions()
        init_lengths.append(init_length)
        coarse_shape = add_middle_points(end_0, end_1, test_plot=False, n_middle_points=2, disp_mag=0.10)
        fine_shape = spline_interpolation(coarse_shape, n_elem=800, test_plot=0)
        # _, length = crop_to_length(fine_shape, LENGTH, test_plot=False)
        try:
            cropped_shape, length = symmetric_arc_crop(fine_shape, LENGTH, n_points=N_ELEM+1, test_plot=TEST_PLOT)
            #print("cropped shape:", cropped_shape.shape)
            lengths.append(length)
            final_shapes.append(cropped_shape)
            end1.append(cropped_shape[0,:])
            end2.append(cropped_shape[-1,:])
        except ValueError as e:
            errors+=1
            continue
    
    if CHECK_ENDS_DISTRIBUTION:
        end1 = np.array(end1)
        end2 = np.array(end2)
        fig = plt.figure(figsize=(10, 10))
        ax = fig.add_subplot(111, projection='3d')
        ax.scatter(end1[:, 0], end1[:, 1], end1[:, 2], c='b', label='end1')
        ax.scatter(end2[:, 0], end2[:, 1], end2[:, 2], c='r', label='end2')
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        plt.show()

    print(f'Number of errors: {errors}')
    mean_length = np.mean(lengths)
    max_length = np.max(lengths)
    min_length = np.min(lengths)
    print(f'Mean length of the DLO shapes: {mean_length:.4f} m')
    print(f'Max length of the DLO shapes: {max_length:.4f} m')
    print(f'Min length of the DLO shapes: {min_length:.4f} m')

    mean_init_length = np.mean(init_lengths)
    max_init_length = np.max(init_lengths)
    min_init_length = np.min(init_lengths)
    print(f'Mean initial length of the DLO shapes: {mean_init_length:.4f} m')
    print(f'Max initial length of the DLO shapes: {max_init_length:.4f} m')
    print(f'Min initial length of the DLO shapes: {min_init_length:.4f} m')

    if SAVE_TO_FILE:
        print('Saving the generated shapes to a file...')
        # Save the final shapes to a file
        final_shapes = np.array(final_shapes)
        print(f'Shape of the final shapes: {final_shapes.shape}')
        random_id = np.random.randint(1000, 9999)
        n_shapes = final_shapes.shape[0]
        file_name = f'{GEN_SHAPES_FOLDER}/dlo_shapes_{n_shapes}_{random_id}.npy'
        np.save(file_name, final_shapes)
        print(f'Saved {n_shapes} DLO shapes to file: dlo_shapes_{n_shapes}_{random_id}.npy')

    