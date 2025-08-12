import os
import pickle
import torch
import numpy as np
from torch.utils.data import Dataset
from pipy.utils import rot_to_rotvec, rot_to_quat, rpy_to_rot, quat_to_rot
from dlo_elastica.dlo_model import DloModelParams
from gen_collocation_dataset import batch_quat_to_rot
from gen_rotations import get_rotations_slerp
from scipy.signal import savgol_filter
from operators import np_quat_slerp


# HELPER FUNCTIONS

def smooth_points(points: np.ndarray, window_length: int = 11, polyorder: int = 3) -> np.ndarray:
    """
    Apply Savitzky-Golay filter along the sequence (axis=0) for each dimension (X,Y,Z).
    """
    # Ensure window is not greater than number of points and is odd
    return savgol_filter(points, window_length=window_length, polyorder=polyorder, axis=0)

def smooth_points_strong_end(points: np.ndarray, 
                             core_window: int = 5, 
                             end_window: int = 31, 
                             polyorder: int = 3, 
                             end_fraction: float = 0.2) -> np.ndarray:
    """
    Applies stronger smoothing to start/end regions using a longer window length.
    """
    N = points.shape[0]
    end_len = int(end_fraction * N)
    smoothed = np.copy(points)

    # Strong smoothing for the ends
    end_len = max(end_len, end_window//2 + 1)  # make sure enough points for window
    end_len = min(end_len, N//2 - 1)  # avoid overlapping

    strong_smooth = savgol_filter(points, window_length=end_window, polyorder=polyorder, axis=0)
    normal_smooth = savgol_filter(points, window_length=core_window, polyorder=polyorder, axis=0)

    # Apply smoothed sections
    smoothed[:end_len] = strong_smooth[:end_len]
    smoothed[-end_len:] = strong_smooth[-end_len:]
    smoothed[end_len:-end_len] = normal_smooth[end_len:-end_len]

    return smoothed

def get_shape_directors(points, tcp_left, tcp_right, rotate=False):
    """
    Get the shape directors from the points and the TCPs.

    Args:
        points (np.ndarray): The points of the shape. (N, 3) shape where N is the number of points.
        tcp_left (np.ndarray): The left TCP. (7,) shape quaternion for left TCP.
        tcp_right (np.ndarray): The right TCP. (7,) shape quaternion for right TCP.
        rotate (bool): If True, rotate the shape directors by 180 degrees around the z-axis and x-axis.

    Returns:
        np.ndarray: The shape directors. (N, 3, 3) shape where N is the number of points.
    """
    left_quat =  tcp_left[3:].reshape(1, -1)  # (1, 4) shape quaternion for left TCP
    right_quat = tcp_right[3:].reshape(1, -1)
    left_rot = batch_quat_to_rot(left_quat)
    right_rot = batch_quat_to_rot(right_quat)
    #print("Left rotation:", left_rot.shape, "Right rotation:", right_rot.shape)
    # print("determinants:", np.linalg.det(left_rot), np.linalg.det(right_rot)) # OK

    
    if rotate:
        z_180 = np.array([[-1, 0, 0],
                      [0, -1, 0],
                      [0, 0, 1]])  # rotation matrix for 180 degrees around z-axis
        x_180 = np.array([[1, 0, 0],
                      [0, -1, 0],
                      [0, 0, -1]])  # rotation matrix for 180 degrees around x-axis
        #points = points.reshape((points.shape[0], 3, 1))  # (N, 3, 1) shape
        #points = np.matmul(rot_z_180, points).reshape((points.shape[0], 3))  # (N, 3) shape for consistency
        left_rot = left_rot[0]
        right_rot = right_rot[0]
        left_rot = left_rot  @ x_180 @ z_180
        right_rot = right_rot @ x_180 @ z_180
        left_rot = left_rot.reshape((1, 3, 3))
        right_rot = right_rot.reshape((1, 3, 3))

        #print("left rot shape after rotation:", left_rot.shape)
        #print("right rot shape after rotation:", right_rot.shape)

    # test angles interpolation
    #ends_rots = np.array([right_rot[0], left_rot[0]])  # (2, 3, 3) shape rotation matrices for the two ends
    ends_rots = np.array([left_rot[0], right_rot[0]])  # (2, 3, 3) shape rotation matrices for the two ends
    gen_quats = get_rotations_slerp(points, ends_rots=ends_rots)
    gen_rotations = batch_quat_to_rot(gen_quats)

    return gen_quats, gen_rotations
# HELPER FUNCTIONS

def np_align_to_x_axis(init_shape: np.ndarray, final_shape: np.ndarray, init_directors: np.ndarray, final_directors: np.ndarray, get_rot=False):
    """
    Find a rot matrix that aligns init shape to y axis
    Apply the same rot matrix to final shape and directors
    Args:
        init_shape: (3, n_elem+1)
        final_shape: (3, n_elem+1)
        init_directors: (3, 3, n_elem)
        final_directors: (3, 3, n_elem)
    """
    first_elem = init_shape[:,0]
    last_elem = init_shape[:,-1]
    direction = last_elem - first_elem
    angle = -np.arctan2(direction[1], direction[0])
    # get the rotation matrix
    rot = np.array([[np.cos(angle), -np.sin(angle), 0],
                    [np.sin(angle), np.cos(angle), 0],
                    [0, 0, 1]])
    
    # apply rotation
    temp = np.moveaxis(init_shape, 1, 0).reshape((init_shape.shape[1], 3, 1)) # (n_elem+1, 3, 3)
    temp= np.matmul(rot, temp)
    init_shape = np.moveaxis(temp, 0, 1).reshape((3, init_shape.shape[1]))

    temp = np.moveaxis(final_shape, 1, 0).reshape((init_shape.shape[1], 3, 1)) # (n_elem+1, 3, 3)
    temp = np.matmul(rot, temp)
    final_shape = np.moveaxis(temp, 0, 1).reshape((3, init_shape.shape[1]))

    # test rot transpose
    #rot = np.transpose(rot)
    #print("init directors before moveaxis", init_directors.shape)
    temp = np.moveaxis(init_directors, 2, 0) # (n_elem, 3, 3)
    #print("init_directors shape after moveaxis", temp.shape)
    #temp = np.matmul(rot, temp)
    temp = rot @ temp # (3, 3, n_elem)
    #print("temp shape", temp.shape)
    init_directors_rotated = np.moveaxis(temp, 0, 2)
    #print("final_directors shape", final_directors.shape)

    temp = np.moveaxis(final_directors, 2, 0) # (n_elem, 3, 3)
    #temp = np.matmul(rot, temp)
    temp = rot @ temp # (3, 3, n_elem)
    final_directors_rotated = np.moveaxis(temp, 0, 2)
    
    if get_rot:
        return init_shape, final_shape, init_directors_rotated, final_directors_rotated, rot
    else:
        return init_shape, final_shape, init_directors_rotated, final_directors_rotated


def rpy_to_quat(rpy):
    return rot_to_quat(rpy_to_rot(rpy))

def directors_rot_to_rotvec(directors) -> np.ndarray:
    new_directors = np.empty((5, directors.shape[2]))
    for i in range(directors.shape[2]):
        rotvec = rot_to_rotvec(directors[:,:,i])
        # encode angle into sin and cos
        sin = np.sin(rotvec[1])
        cos = np.cos(rotvec[1])
        new_directors[:,i] = np.array([rotvec[0][0], rotvec[0][1], rotvec[0][2], sin, cos])
    return new_directors

def directors_rot_to_quat(directors) -> np.ndarray:
    new_directors = np.empty((4, directors.shape[2]))
    for i in range(directors.shape[2]):
        quat = rot_to_quat(directors[:,:,i])
        new_directors[:,i] = quat
    return new_directors

def compute_lin_disp_actions_NoFlat(init_shape, final_shape):
    lin1 = final_shape[:,0] - init_shape[:,0]
    lin2 = final_shape[:,-1] - init_shape[:,-1]

    return lin1, lin2

def compute_rot_disp_actions_NoFlat(init_directors, final_directors):

    rot1_init = init_directors[:,:,0]
    rot2_init = init_directors[:,:,-1]
    rot1_final = final_directors[:,:,0]
    rot2_final = final_directors[:,:,-1]
    #rot1 = rot1_final @ rot1_init.transpose()
    #rot2 = rot2_final @ rot2_init.transpose()
    rot1 = rot1_init.transpose() @ rot1_final
    rot2 = rot2_init.transpose() @ rot2_final
    rot1 = rot_to_quat(rot1)
    rot2 = rot_to_quat(rot2)
    rot1 = np.array([rot1[0], rot1[1], rot1[2], rot1[3]])
    rot2 = np.array([rot2[0], rot2[1], rot2[2], rot2[3]])

    return rot1, rot2

def compute_node_directors(directors, compute_intermediate=True):
    """
    Compute the directors for each node
    Args:
        directors: (3, 3, n_elem) actual directors on segments (from pyelastica)
    Returns:
        directors: (3, 3, n_elem+1) computed directors on nodes (using slerp)
    """
    n_elem = directors.shape[2]
    n_nodes = n_elem + 1

    new_directors = np.empty((3, 3, n_nodes))
    new_directors[:,:,0] = directors[:,:,0]
    new_directors[:,:,-1] = directors[:,:,-1]
    if compute_intermediate:
        for i in range(1, n_elem):
            q1 = rot_to_quat(directors[:,:,i-1])
            q1 = np.array([q1[0], q1[1], q1[2], q1[3]])
            q2 = rot_to_quat(directors[:,:,i])
            q2 = np.array([q2[0], q2[1], q2[2], q2[3]])
            q_mid = np_quat_slerp(q1, q2, 0.5)
            new_directors[:,:,i] = quat_to_rot(q_mid)

    return new_directors

def compute_new_feasible_actions(init_shape: np.ndarray,
                                 length: float,
                                 max_lin_disp: float
                                    ) -> tuple:
    """
    Compute new feasible actions for the Cosserat rod.
    Feasible implies that final ends distance is less than the length of the rod.
    Args:
        init_shape: (3, n_elem+1) initial shape of the rod
        length: float, length of the rod
        max_lin_disp: float, maximum linear displacement for the actions
    Returns:
        lin1: (3,) linear displacement for the first end
        lin2: (3,) linear displacement for the second end
    """
    feasible_actions = False
    while not feasible_actions:
        lin1 = np.random.uniform(-max_lin_disp, max_lin_disp, size=(3,))
        lin2 = np.random.uniform(-max_lin_disp, max_lin_disp, size=(3,))
        new_end1 = init_shape[:,0] + lin1
        new_end2 = init_shape[:,-1] + lin2
        if np.linalg.norm(new_end1 - new_end2) < length:
            feasible_actions = True
    return lin1, lin2


def my_compute_curvatures(director_collection:np.array, 
                          elem_length:float, 
                          compute_intermediate=True) -> np.array:
    """
    Compute the curvatures for each node
    Args:
        director_collection: (3, 3, n_elem+1) actual directors on segments (from pyelastica)
        elem_length: length of each element
        compute_intermediate: if True, compute intermediate curvatures, otherwise only the first
    Returns:
        curvatures: (3, n_elem+1) computed curvatures on nodes

    Source for the theory: MODERN ROBOTICS  MECHANICS, PLANNING, AND CONTROL - Kevin M. Lynch and Frank C. Park

    Procedure:
    - compute relative rotation R_i to R_i+1
    - compute matrix logarithm of the relative rotation -> skew-symmetric matrix
    - extract the vector and divide by the length of the element (since the computed curvature is over the length of the element)
    """
    n_elem = director_collection.shape[2] - 1
    curvatures = np.empty((3, n_elem+1))
    cnt=0
    #print("Entering curvature computation")
    for ii in range(n_elem):
        # compute relative rotation
        R_i = director_collection[:,:,ii]
        #print("R_i", R_i)
        R_ip1 = director_collection[:,:,ii+1]
        #print("R_ip1", R_ip1)
        R_rel = np.matmul(np.transpose(R_i), R_ip1)
        #print("ii: {}, R_rel: {}".format(ii,R_rel))
        # compute matrix logarithm
        trace = np.clip(np.trace(R_rel), -1.0, 3.0)
        #print("trace", trace)
        theta = np.arccos((trace - 1) / 2)
        #print("theta", theta)
        if abs(theta) < 1e-10:  # if the angle is too small, set curvature to zero
            vector = np.zeros((3,))
            cnt+=1
        else:
            vector = (theta / (2 * np.sin(theta))) * np.array([R_rel[2, 1] - R_rel[1, 2], 
                                                              R_rel[0, 2] - R_rel[2, 0], 
                                                              R_rel[1, 0] - R_rel[0, 1]])
        # divide by the length of the element
        vector = vector / elem_length
        #print("vector", vector)
        # assign to the curvatures
        curvatures[:,ii] = vector
        if not compute_intermediate:
            return curvatures
        
    # Last element curvauture cannot be computed consistently with hthis method
    # For simplicity, we set it equal to the previous one
    # In the future, an alternative might be studied
    curvatures[:,n_elem] = curvatures[:,n_elem-1]
    norms = np.linalg.norm(curvatures, axis=0)
    normalized_vectors = curvatures / norms
    #print("normalized vectors", normalized_vectors)
    scaled_norms = (norms * elem_length) / (0.5 * np.pi)
    curvatures = np.concatenate((normalized_vectors, scaled_norms.reshape(1,-1)), axis=0)

    return curvatures, cnt/n_elem
        
def compute_linear_strain(positions: np.ndarray,
                          rotations: np.ndarray,
                          elem_length: float) -> np.ndarray:
    """
    Compute the linear strain for each node.
    Args:
        positions: (3, n_elem+1) positions of the nodes
        rotations: (3, 3, n_elem+1) rotations of the nodes
        elem_length: length of each element
    Returns:
        linear_strain: (3, n_elem+1) linear strain for each node
    """
    n_elem = positions.shape[1] - 1
    linear_strain = np.empty((3, n_elem+1))
    for ii in range(n_elem):
        # compute the relative position
        pos_i = positions[:,ii]
        pos_ip1 = positions[:,ii+1]
        rel_pos = pos_ip1 - pos_i
        # approx derivative of the position
        d_pos = rel_pos / elem_length
        rot_T = np.transpose(rotations[:,:,ii])
        # compute the linear strain
        linear_strain[:,ii] = rot_T @ d_pos
    # Last element linear strain cannot be computed consistently with this method
    # For simplicity, we set it equal to the previous one
    linear_strain[:,n_elem] = linear_strain[:,n_elem-1]

    # convert to 4d: unitary vector + norm
    norms = np.linalg.norm(linear_strain, axis=0, keepdims=True)
    normalized_vectors = linear_strain / norms
    # no scaling for now
    linear_strain = np.concatenate((normalized_vectors, norms), axis=0)  # (4, n_elem+1)
    return linear_strain
###################################################################################################

ALIGNMENT = True

###################################################################################################

# LABELLED DATASET 

class CosseratDataset_static(Dataset):
    """
    Using actual positions on actual nodes
    Directions are computed as the mean of the two adjacent segments
    """
    def __init__(self, src, n_data=None, start_idx=0, dlo_params:DloModelParams=None, exclude_ends=False):
        print(" ")
        print("LOADING DATASET")
        print("Exclude ends:", exclude_ends)

        if dlo_params is not None:
            print("Using provided dlo_params")
            length = dlo_params.length
            print("length", length)
        else:
            length = 0.5
            print("Default length set to", length)

        if isinstance(src, str):
            print("src is a string")
            # check if some .pkl files are in the folder - > if not, they are into subfolders
            if not any(file.endswith(".pkl") for file in os.listdir(src)):
                print("No .pkl files found in the folder. Checking subfolders...")
                # get names of subfolders
                src = [os.path.join(src, file) for file in os.listdir(src)]
                print("Subfolders found:", src)
            else:
                # src is a list of folders names
                src = [src]
        else:
            print("src is a list of strings")
        print("Reading data from {} sources".format(len(src)))

        self.data = []
        nan_cnt = 0
        self.input_size = None
        can_load = False
        iter_cnt = 0
        for data_folder in src:
            # Load all pickle files in the folder
            print("Processing data from {}...".format(data_folder))
            for ff,file in enumerate(os.listdir(data_folder)):
                if file.endswith(".pkl"):
                    file_path = os.path.join(data_folder, file)
                    with open(file_path, "rb") as f:
                        list_sequences = pickle.load(f)
                        n_elem = list_sequences[0]["init_shape"].shape[1] - 1
                        s_arcs = torch.tensor((np.arange(n_elem+1)/n_elem), dtype=torch.float32) * length # scaled to [0, length], shape (n_elem+1)
                        sequence = list_sequences[-1]
                        if can_load or start_idx == 0:
                            if n_data is not None and self.__len__() >= n_data:
                                print("Loaded only", n_data, "data")
                                print("Nan count:", nan_cnt)
                                print("DATASET LOADED")
                                return

                            init_shape = sequence["init_shape"] # np array (3, n_elem+1)
                            final_shape = sequence["final_shape"] # np array (3, n_elem+1)
                            init_directors = sequence["init_directors"].transpose(1,0,2) # np array (3, 3, n_elem)
                            final_directors = sequence["final_directors"].transpose(1,0,2) # np array (3, 3, n_elem)

                            if ALIGNMENT:
                                centroid = np.mean(init_shape, axis=1).reshape(3,1)
                                init_shape = init_shape - centroid
                                final_shape = final_shape - centroid
                                init_shape, final_shape, init_directors, final_directors = np_align_to_x_axis(init_shape, final_shape, init_directors, final_directors)

                            #plot_pos_rot(init_shape.transpose(), init_directors.transpose(2,0,1), rots_to_plot=[0,20, 49])
                            #plot_pos_rot(init_shape.transpose(), init_directors.transpose(2,0,1), rots_to_plot=[0,20, 49])

                            
                            init_directors = compute_node_directors(init_directors)
                            final_directors = compute_node_directors(final_directors)

                            curvatures, _ = my_compute_curvatures(final_directors, length/n_elem)
                            curvatures = torch.tensor(curvatures, dtype=torch.float32)

                            #linear_strain = compute_linear_strain(init_shape, init_directors, length/n_elem)
                            #linear_strain = torch.tensor(linear_strain, dtype=torch.float32)

                            init_shape = torch.tensor(init_shape, dtype=torch.float32)
                            final_shape = torch.tensor(final_shape, dtype=torch.float32)
                            
                            # TODO: Implement alignment by means of quaternions to avoid quat -> rot -> quat conversion
                            lin_a1, lin_a2 = compute_lin_disp_actions_NoFlat(init_shape, final_shape)
                            rot_a1, rot_a2 = compute_rot_disp_actions_NoFlat(init_directors, final_directors)

                            init_directors = torch.tensor(directors_rot_to_quat(init_directors), dtype=torch.float32)
                            final_directors = torch.tensor(directors_rot_to_quat(final_directors), dtype=torch.float32)


                            action1 = torch.tensor([lin_a1[0], lin_a1[1], lin_a1[2], rot_a1[0], rot_a1[1], rot_a1[2], rot_a1[3]], dtype=torch.float32)
                            action2 = torch.tensor([lin_a2[0], lin_a2[1], lin_a2[2], rot_a2[0], rot_a2[1], rot_a2[2], rot_a2[3]], dtype=torch.float32)
                            #youngs_modulus = torch.tensor(sequence["youngs_modulus"]/1e8, dtype=torch.float32)
                            #radius = torch.tensor((sequence["radius"]-0.004)/0.004, dtype=torch.float32)
                            
                            # check nan
                            if torch.isnan(init_shape).any() or torch.isnan(final_shape).any() or torch.isnan(init_directors).any() or torch.isnan(final_directors).any() or torch.isnan(action1).any() or torch.isnan(action2).any() or torch.isnan(curvatures).any() or torch.isnan(s_arcs).any():
                                nan_cnt += 1
                            else:
                                if exclude_ends:
                                    for ii in range(2, n_elem-2):
                                        self.data.append({
                                            "init_shape": init_shape[:,:],
                                            "final_pos": final_shape[:,ii],
                                            "init_directors": init_directors[:,:],
                                            "final_dir": final_directors[:,ii],
                                            "arc": s_arcs[ii],
                                            "action1": action1,
                                            "action2": action2,
                                            "curvature": curvatures[:,ii],
                                            #"linear_strain": linear_strain[:,ii],
                                            #"youngs_modulus": youngs_modulus,
                                            #"radius": radius,
                                        })
                                else:
                                    for ii in range(n_elem+1):
                                        self.data.append({
                                            "init_shape": init_shape[:,:],
                                            "final_pos": final_shape[:,ii],
                                            "init_directors": init_directors[:,:],
                                            "final_dir": final_directors[:,ii],
                                            "arc": s_arcs[ii],
                                            "action1": action1,
                                            "action2": action2,
                                            "curvature": curvatures[:,ii],
                                            #"linear_strain": linear_strain[:,ii],
                                            #"youngs_modulus": youngs_modulus,
                                            #"radius": radius,
                                        })

                        else: # can_load == False
                            iter_cnt += n_elem
                            if iter_cnt > start_idx:
                                can_load = True
                                    
        print("Loaded {} data, skipped {} entries".format(len(self.data), start_idx))
        print("Nan count:", nan_cnt)
        print("DATASET LOADED")

    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        return self.data[idx]
    
###########################################################################################################à
# UNLABELLED DATASET

class CosseratDataset_physics(Dataset):
    """
    Using "artificial" inputs - optimized for faster loading
    """
    def __init__(self, src, n_data=None, dlo_params=None, augmentation=False):
        print("\nLOADING DATASET")

        # Set default or provided DLO parameters
        length = dlo_params.length if dlo_params is not None else 0.5
        print(f"{'Using provided' if dlo_params else 'Default'} length: {length}")

        # Load .npz file directly
        file = np.load(src, allow_pickle=True)

        total_samples = file["init_shape"].shape[0]
        load_count = min(total_samples, n_data) if n_data else total_samples

        # Slice only once
        init_shape = file["init_shape"][:load_count]
        init_directors = file["init_directors"][:load_count]
        action1 = file["action1"][:load_count]
        action2 = file["action2"][:load_count]
        #youngs_modulus = file["youngs_modulus"][:load_count]
        #radius = file["radius"][:load_count]

        if 1:
            # Convert to torch tensors (efficiently)
            self.init_shape = torch.from_numpy(init_shape).float()
            self.init_directors = torch.from_numpy(init_directors).float()
            self.action1 = torch.from_numpy(action1).float()
            self.action2 = torch.from_numpy(action2).float()
            #self.youngs_modulus = torch.from_numpy(youngs_modulus).float()
            #self.radius = torch.from_numpy(radius).float()

        self.length = length
        self.data_len = load_count

        print(f"Loaded {self.data_len} data")
        print("DATASET LOADED")

    def __len__(self):
        return self.data_len

    def __getitem__(self, idx):
        return {
            "init_shape": self.init_shape[idx],
            "init_directors": self.init_directors[idx],
            "action1": self.action1[idx],
            "action2": self.action2[idx],
            #"youngs_modulus": self.youngs_modulus[idx],
            #"radius": self.radius[idx],
        }

    
#################################################################################################
# real data dataset

class CosseratDataset_real(Dataset):
    '''
    real, labels
    '''
    def __init__(self, 
                 master_src, 
                 n_data=None, 
                 dlo_params:DloModelParams=None,
                 smoothing = False,
                 smoothing_ground_truth = False,
                 ):
        
        print(" ")
        print("LOADING DATASET")

        if dlo_params is not None:
            print("Using provided dlo_params")
            length = dlo_params.length
            print("length", length)
        else:
            length = 0.5
            N_ELEM = 50
            print("default params set to", length, N_ELEM)

        nan_cnt = 0
        self.data = []
        s_arcs = torch.tensor((np.arange(N_ELEM+1)/N_ELEM), dtype=torch.float32) * length # scaled to [0, length], shape (n_elem+1)

        print("master src", master_src)
        for jj,src in enumerate(os.listdir(master_src)):
            #print("src", src)
            src = os.path.join(master_src, src)

            list_dir = os.listdir(src)
            #print(list_dir)
            list_dir = [file for file in list_dir if file.endswith(".pkl")] # for old data points.pkl
            list_dir.sort()
            #print(list_dir)
            
            for ii,file in enumerate(list_dir):
                curr_file = file
                
                # take only the files that end with "points.pkl", skipt first one
                if (not file.endswith(".pkl")) or ii<2: # for old data points.pkl
                    continue
                init_file = list_dir[ii-1]
                init_file = os.path.join(src, init_file)

                #print(file)

                # get initial data
                with open(init_file, 'rb') as f:
                    data = pickle.load(f) # dict_keys(['points', 'tcp_left', 'tcp_right'])
                points = data['points'] # (N, 3) shape where N is the number of points
                tcp_left = data['tcp_left']  # (7,) shape quaternion for left TCP
                tcp_right = data['tcp_right']   # (7,) shape quaternion for right TCP

                
                points = np.flip(points, axis=0)  # flip the points to match the order of the final data
                if smoothing:
                    points = smooth_points(points, window_length=25, polyorder=3)
                    #points = smooth_points_strong_end(points)
                #init_quats, init_rotations = get_shape_directors(points, tcp_right, tcp_left)
                #points = np.flip(points, axis=0)
                #init_quats = np.flip(init_quats, axis=0)
                #init_rotations = np.flip(init_rotations, axis=0)
                init_quats, init_rotations = get_shape_directors(points, tcp_left, tcp_right, rotate=1)
                #init_rotations = np.flip(init_rotations, axis=0)
                init_shape = points.copy().transpose(1, 0)  # (3, N) shape where N is the number of points
                init_quats = init_quats.transpose(1, 0)  #  (4, N) shape where N is the number of points
                init_rotations = init_rotations.transpose(1,2,0)  # (3, 3, N) shape where N is the number of points

                

                # get final data
                file = os.path.join(src, file)
                with open(file, 'rb') as f:
                    dataf = pickle.load(f) # dict_keys(['points', 'tcp_left', 'tcp_right'])
                points = dataf['points'] # (N, 3) shape where N is the number of points
                tcp_left_final = dataf['tcp_left']  # (7,) shape quaternion for left TCP
                tcp_right_final = dataf['tcp_right']   # (7,) shape quaternion for right TCP

                
                points = np.flip(points, axis=0)
                if smoothing_ground_truth: # no smoothing for ground truth data
                    points = smooth_points(points, window_length=25, polyorder=3)
                    #points = smooth_points_strong_end(points)
                #final_quats, final_rotations = get_shape_directors(points, tcp_right_final, tcp_left_final)
                #points = np.flip(points, axis=0)
                #init_quats = np.flip(init_quats, axis=0)
                #init_rotations = np.flip(init_rotations, axis=0)
                final_quats, final_rotations = get_shape_directors(points, tcp_left_final, tcp_right_final, rotate=1)
                #final_rotations = np.flip(final_rotations, axis=0)
                final_shape = points.copy().transpose(1, 0)  # (3, N) shape where N is the number of points
                final_quats = final_quats.transpose(1, 0) # (4, N) shape where N is the number of points
                final_rotations = final_rotations.transpose(1,2,0) # (3, 3, N) shape where N is the number of points

                if 0:
                    print("init_shape", init_shape.shape)
                    print("init_quats", init_quats.shape)
                    print("init_rotations", init_rotations.shape)
                    print("final_shape", final_shape.shape)
                    print("final_quats", final_quats.shape)
                    print("final_rotations", final_rotations.shape)
                
                # dataset preparation
                centroid = np.mean(init_shape, axis=1).reshape(3,1)
                init_shape = init_shape - centroid
                final_shape = final_shape - centroid
                init_shape, final_shape, init_directors, final_directors, transformation_rot = np_align_to_x_axis(init_shape, final_shape, init_rotations, final_rotations, get_rot = True)
                #final_directors = final_rotations.copy()
                #init_directors = init_rotations.copy()
                #plot_pos_rot(init_shape.transpose(), init_rotations.transpose(2,0,1), rots_to_plot=[0,20, points.shape[0]-1]) #, tcp_pos=[tcp_left[:3], tcp_right[:3]])
                #plot_pos_rot(init_shape.transpose(), init_rotations.transpose(2,0,1), rots_to_plot=[0,20, points.shape[0]-1]) #, tcp_pos=[tcp_left[:3], tcp_right[:3]])


                curvatures, _ = my_compute_curvatures(final_directors, length/N_ELEM)
                curvatures = torch.tensor(curvatures, dtype=torch.float32)

                lin_a1, lin_a2 = compute_lin_disp_actions_NoFlat(init_shape, final_shape)
                rot_a1, rot_a2 = compute_rot_disp_actions_NoFlat(init_directors, final_directors)

                action1 = torch.tensor([lin_a1[0], lin_a1[1], lin_a1[2], rot_a1[0], rot_a1[1], rot_a1[2], rot_a1[3]], dtype=torch.float32)
                action2 = torch.tensor([lin_a2[0], lin_a2[1], lin_a2[2], rot_a2[0], rot_a2[1], rot_a2[2], rot_a2[3]], dtype=torch.float32)

                init_shape = torch.tensor(init_shape, dtype=torch.float32)
                final_shape = torch.tensor(final_shape, dtype=torch.float32)
                
                init_directors = torch.tensor(directors_rot_to_quat(init_directors), dtype=torch.float32)
                final_directors = torch.tensor(directors_rot_to_quat(final_directors), dtype=torch.float32)

                # saving transformation parameters to transform back into original frame
                centroid = torch.tensor(centroid, dtype=torch.float32)
                transformation_rot = torch.tensor(transformation_rot, dtype=torch.float32)

                if torch.isnan(init_shape).any() or torch.isnan(final_shape).any() or torch.isnan(init_directors).any() or torch.isnan(final_directors).any() or torch.isnan(action1).any() or torch.isnan(action2).any() or torch.isnan(curvatures).any():
                    nan_cnt += 1
                    if 0:
                        print(curr_file)
                        print("init_shape nan:", torch.isnan(init_shape).any())
                        print("final_shape nan:", torch.isnan(final_shape).any())
                        print("init_directors nan:", torch.isnan(init_directors).any())
                        print("final_directors nan:", torch.isnan(final_directors).any())
                        print("action1 nan:", torch.isnan(action1).any())
                        print("action2 nan:", torch.isnan(action2).any())
                        print("curvatures nan:", torch.isnan(curvatures).any())
                        #print(curvatures)
                else:
                    for ii in range(N_ELEM+1):
                        self.data.append({
                            "init_shape": init_shape[:,:],
                            "final_pos": final_shape[:,ii],
                            "init_directors": init_directors[:,:],
                            "final_dir": final_directors[:,ii],
                            "arc": s_arcs[ii],
                            "action1": action1,
                            "action2": action2,
                            "curvature": curvatures[:,ii],
                            "file": file,  # store the file name for reference
                            "centroid": centroid,
                            "transformation_rot": transformation_rot
                        })
        print("Loaded {} data".format(len(self.data)))
        print("nan cnt", nan_cnt)
        print("DATASET LOADED")

    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        return self.data[idx]

            


##############################################################################################à


if __name__ == "__main__":

    # Example usage
    if 0:
        data_path = "gen_shapes/dlo_shapes_10_6842_full_data.npz"
        dataset = CosseratDataset_physics(data_path, n_data=None)
        print("Dataset length:", len(dataset))
        # print sample
        for i in range(5):
            sample = dataset[i]
            print(f"Sample {i}:")
            print("  init_shape:", sample["init_shape"].shape)
            print("  init_directors:", sample["init_directors"].shape)
            print("  action1:", sample["action1"].shape)
            print("  action2:", sample["action2"].shape)
            print("  youngs_modulus:", sample["youngs_modulus"])
            print("  radius:", sample["radius"])
            print()

    if 0:
        data_path = "data50_split/train"
        dataset = CosseratDataset_static(data_path, n_data=None, dlo_params=None, exclude_ends=False)
        print("Dataset length:", len(dataset))
        # print sample
        for i in range(5):
            sample = dataset[i]
            print(f"Sample {i}:")
            print("  init_shape:", sample["init_shape"].shape)
            print("  final_pos:", sample["final_pos"].shape)
            print("  init_directors:", sample["init_directors"].shape)
            print("  final_dir:", sample["final_dir"].shape)
            print("  arc:", sample["arc"])
            print("  action1:", sample["action1"].shape)
            print("  action2:", sample["action2"].shape)
            print("  curvature:", sample["curvature"].shape)
            #print("  linear_strain:", sample["linear_strain"].shape)
            #print("  youngs_modulus:", sample["youngs_modulus"])
            #print("  radius:", sample["radius"])
            print()

    if 1:
        data_path = "black_20250710_split/val"
        reral_dataset = CosseratDataset_real(data_path, n_data=None)
        sample = reral_dataset[0]
        print("Sample 0:")
        print(sample["init_shape"].shape)
        print(sample["init_directors"].shape)
        print(sample["action1"].shape)
        print(sample["action2"].shape)
        print(sample["final_pos"].shape)
        print(sample["final_dir"].shape)
        print(sample["arc"].shape)
        print("Dataset length:", len(reral_dataset))