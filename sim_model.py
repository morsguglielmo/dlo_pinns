'''
Load model and visualize predictions on test, simulated data.
'''

import torch
import numpy as np
import matplotlib.pyplot as plt

from model import DloNeuralField
from dataset import CosseratDataset_static
from torch.utils.data import DataLoader
from pipy.utils import rot_to_rotvec, quat_to_rot, rpy_to_rot

from operators import quat_multiply_np


SET_AXES_EQUAL = 0
PLOT_AXES_ANGLES = 0
PLOT_CURVATURE = 0
PLOT_PRED_SHAPE = 0

CURV_SCALE = 1.0

WEIGHTS = "static_weights/lucky-universe-56.pth" 


WEIGHTS = "weights50/drawn-bee-458.pth" 
WEIGHTS = "weights50/deft-frost-492.pth"

SEQUENCE = "data50_split/test"
#SEQUENCE = "data2003_split/val"

ACTION_DIM = 7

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

    N_ELEM = 50
    ANGLE_SIZE = 4
    LENGTH = 0.5

    model = DloNeuralField(n_elem=N_ELEM+1, angle_size=ANGLE_SIZE, action_dim = ACTION_DIM, width=300)
    #model = DloNf10(n_elem=N_ELEM+1, angle_size=ANGLE_SIZE, action_dim = ACTION_DIM, width=300)
    delta = LENGTH/(2*N_ELEM)
    end1 = delta
    end2 = LENGTH - delta
    end1 = 0
    end2 = LENGTH
    #model = Ansatz(n_elem=N_ELEM+1, angle_size=ANGLE_SIZE, action_dim = 7, end1=end1, end2=end2)
    state = torch.load(WEIGHTS, weights_only=True)
    model.load_state_dict(state["model_state_dict"])
    model.eval()

    data = CosseratDataset_static(SEQUENCE, n_data=204)
    dataloader = DataLoader(data, batch_size=1, shuffle=False)

    shape_len = 3*(N_ELEM)
    dir_len = N_ELEM * ANGLE_SIZE
    real_shape_list = []
    pred_shape_list = []
    real_dir_list = []
    pred_dir_list = []
    real_curv_list = []
    pred_curv_list = []
    seq_id = 1
    max_curv = 0.0
    print("Sequence ID: ", seq_id)
    with torch.no_grad():
        for jj, batch in enumerate(dataloader):
            if jj>=(N_ELEM+1)*seq_id and jj<(N_ELEM+1)*(seq_id+1):
                init_shape = batch["init_shape"]
                init_directors = batch["init_directors"]
                action1 = batch["action1"]
                print(action1.shape)
                action2 = batch["action2"]
                arc = batch["arc"]
                target_pos = batch["final_pos"]
                target_dir = batch["final_dir"]
                curv = batch["curvature"]
                if torch.max(torch.abs(curv)) > max_curv:
                    max_curv = torch.max(torch.abs(curv))
                print("target_curv",curv/CURV_SCALE)

                pos_pred, dir_pred, curv_pred= model(init_shape, init_directors, action1, action2, arc)
                #curv_pred *= CURV_SCALE
                print("curv pred", curv_pred)
                curv_pred = curv_pred[:,:3] * curv_pred[:,-1].reshape(-1,1)
                
                real_shape_list.append(target_pos.squeeze().detach().numpy())
                pred_shape_list.append(pos_pred.squeeze().detach().numpy())
                real_dir_list.append(target_dir.squeeze().detach().numpy())
                pred_dir_list.append(dir_pred.squeeze().detach().numpy())
                real_curv_list.append(curv_pred.squeeze().detach().numpy())
                pred_curv_list.append(curv_pred.squeeze().detach().numpy())

    print("max curve:", max_curv)

    arc_finer = torch.linspace(0.0, 1.0, 200).reshape(-1, 1) * LENGTH
    pos_finer, _, _= model(init_shape, init_directors, action1, action2, arc_finer)
    pos_finer = pos_finer.detach().numpy()

    init_shape = init_shape.squeeze().detach().numpy()
    init_shape = np.moveaxis(init_shape, 0, 1)
    print("Init shape shape: ", init_shape.shape)
    
    _real_shape = np.array(real_shape_list)
    _pred_shape = np.array(pred_shape_list)
    _real_dir = np.array(real_dir_list)
    _pred_dir = np.array(pred_dir_list)
    _real_curv = np.array(real_curv_list)
    _pred_curv = np.array(pred_curv_list)
    print("Real shape shape: ", _real_shape.shape)
    print("Pred shape shape: ", _pred_shape.shape)
    print("Real dir shape: ", _real_dir.shape)
    print("Pred dir shape: ", _pred_dir.shape)
    print("Real curv shape: ", _real_curv.shape)
    print("Pred curv shape: ", _pred_curv.shape)

    # compute real length
    diff = _real_shape[1:,:] - _real_shape[:-1,:]
    diff = np.linalg.norm(diff, axis=1)
    print("Diff: ", diff)
    print("Diff shape: ", diff.shape)
    real_length = np.sum(diff)
    print("Real length: ", real_length)

    # dilatation
    diff = _real_shape[2:,:] - _real_shape[:-2,:]
    diff = np.linalg.norm(diff, axis=1) / 2
    print("Diff: ", diff)
    print("Diff shape: ", diff.shape)

    # Check actions consistency
    if 0:
        # compute initial ends position + actions - > OK
        action1 = action1.squeeze().detach().numpy()
        action2 = action2.squeeze().detach().numpy()
        init_pos1 = init_shape[0,:]
        init_pos2 = init_shape[-1,:]
        comp_final_pos1 = init_pos1 + action1[:3]
        comp_final_pos2 = init_pos2 + action2[:3]
        target_final_pos1 = _real_shape[1,:] # bc we use middle points. in this case, 0 and -1 have been appended (only positions) as actual ends for plotting
        target_final_pos2 = _real_shape[-2,:]
        print("Initial ends position: ", init_pos1, init_pos2)
        print("Actions: ", action1[:3], action2[:3])
        print("Computed final ends position: ", comp_final_pos1, comp_final_pos2)
        print("Target final ends position: ", target_final_pos1, target_final_pos2)

    if 0:
        # compute initial ends rotations + actions
        init_directors = init_directors.squeeze().detach().numpy()
        init_dir1 = init_directors[:,0]
        init_dir2 = init_directors[:,-1]
        target_final_dir1 = _real_dir[0,:]
        target_final_dir2 = _real_dir[-1,:]
        quat_action1 = action1[0,3:7]
        quat_action2 = action2[0,3:7]
        print("quat action1: ", quat_action1)
        print("quat action2: ", quat_action2)
        if False:
            q0 = init_dir1[3]
            q1 = init_dir1[0]
            q2 = init_dir1[1]
            q3 = init_dir1[2]
            r0 = quat_action1[3]
            r1 = quat_action1[0]
            r2 = quat_action1[1]
            r3 = quat_action1[2]
        else:
            # inverse than above
            r0 = init_dir1[3]
            r1 = init_dir1[0]
            r2 = init_dir1[1]
            r3 = init_dir1[2]
            q0 = quat_action1[3]
            q1 = quat_action1[0]
            q2 = quat_action1[1]
            q3 = quat_action1[2]
        t0 = (r0 * q0 - r1 * q1 - r2 * q2 - r3 * q3)
        t1 = (r0 * q1 + r1 * q0 - r2 * q3 + r3 * q2)
        t2 = (r0 * q2 + r1 * q3 + r2 * q0 - r3 * q1)
        t3 = (r0 * q3 - r1 * q2 + r2 * q1 + r3 * q0)
        print("computed final dir1: ", t1, t2, t3, t0)
        print("target final dir1: ", target_final_dir1)

        r0 = init_dir2[3]
        r1 = init_dir2[0]
        r2 = init_dir2[1]
        r3 = init_dir2[2]
        q0 = quat_action2[3]
        q1 = quat_action2[0]
        q2 = quat_action2[1]
        q3 = quat_action2[2]
        t0 = (r0 * q0 - r1 * q1 - r2 * q2 - r3 * q3)
        t1 = (r0 * q1 + r1 * q0 - r2 * q3 + r3 * q2)
        t2 = (r0 * q2 + r1 * q3 + r2 * q0 - r3 * q1)
        t3 = (r0 * q3 - r1 * q2 + r2 * q1 + r3 * q0)
        print("computed final dir2: ", t1, t2, t3, t0)
        print("target final dir2: ", target_final_dir2)

        # test quaternion multiplication
        test1 = quat_multiply_np(quat_action1, init_dir1)
        test2 = quat_multiply_np(init_dir1, quat_action1)
        print("test1 quat_multiply_np(quat_action1, init_dir1): ", test1)
        print("test2 quat_multiply_np(init_dir1, quat_action1): ", test2)

    # convert directors to rotation vectors, then get d3, i.e. last column
    steps = len(real_dir_list)
    print("Steps: ", steps)
    SCALE = 0.005
    _real_mat = np.empty((steps, 3, 3))
    _pred_mat = np.empty((steps, 3, 3))
    _real_d3 = np.empty((steps, 3))
    _pred_d3 = np.empty((steps, 3))
    _real_d1 = np.empty((steps, 3))
    _pred_d1 = np.empty((steps, 3))
    _real_d2 = np.empty((steps, 3))
    _pred_d2 = np.empty((steps, 3))
    _real_curv_rotvec = np.empty((steps, 3))
    _pred_curv_rotvec = np.empty((steps, 3))
    for t in range(steps):
        _real_mat[t,:,:] = quat_to_rot(_real_dir[t,:])#.transpose(1,0)
        _pred_mat[t,:,:] = quat_to_rot(_pred_dir[t,:])#.transpose(1,0)
        #print(_real_mat[t,:,:])
        _real_d3[t,:] = _real_mat[t,:,2] * SCALE
        _pred_d3[t,:] = _pred_mat[t,:,2] * SCALE
        _real_d1[t,:] = _real_mat[t,:,0] * SCALE
        _pred_d1[t,:] = _pred_mat[t,:,0] * SCALE
        _real_d2[t,:] = _real_mat[t,:,1] * SCALE
        _pred_d2[t,:] = _pred_mat[t,:,1] * SCALE
        #print("dot product 3 1: ", np.dot(_real_d3[t,:], _real_d1[t,:]))
        #print("dot product 2 1: ", np.dot(_real_d2[t,:], _real_d1[t,:]))
        #print("dot product 3 2: ", np.dot(_real_d3[t,:], _real_d2[t,:]))
        #_real_curv_rotvec[t,:] = rpy_to_rotvec(_real_curv[t,:], mat=_real_mat[t,:,:]) * SCALE
        #_pred_curv_rotvec[t,:] = rpy_to_rotvec(_pred_curv[t,:], mat=_pred_mat[t,:,:]) * SCALE
        #_real_curv_rotvec[t,:] = SCALE *_real_mat[t,:,:] @ _real_curv[t,:] 
        #_pred_curv_rotvec[t,:] = SCALE * _pred_mat[t,:,:] @ _pred_curv[t,:]
        _real_curv_rotvec[t,:] = SCALE *_real_curv[t,:] 
        _pred_curv_rotvec[t,:] = SCALE *  _pred_curv[t,:] 


    pos_error_end0 = np.abs(_real_shape[0,:]-_pred_shape[0,:])
    pos_error_endL = np.abs(_real_shape[-1,:]-_pred_shape[-1,:])
    print("end0 error", pos_error_end0)
    print("endL error", pos_error_endL)

    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    ax.set_title("Real vs Predicted Shape")

    # Plot real shape
    ax.plot(_real_shape[:,0], _real_shape[:,1], _real_shape[:,2], color='r', marker='.', label='Real Shape')
    #ax.plot(_real_shape[-1,0], _real_shape[-1,1], _real_shape[-1,2], color='k', marker='o', label='Real Shape')
    # Plot predicted shape
    if PLOT_PRED_SHAPE:
        ax.plot(_pred_shape[:,0], _pred_shape[:,1], _pred_shape[:,2], color='g', marker='o', ls='', label='Predicted Shape')
        ax.plot(_pred_shape[-1,0], _pred_shape[-1,1], _pred_shape[-1,2], color='k', marker='o', ls='', label='Predicted Shape')
    if PLOT_AXES_ANGLES:
        # Plot real directors
        ax.quiver(_real_shape[:,0], _real_shape[:,1], _real_shape[:,2], _real_d3[:,0], _real_d3[:,1], _real_d3[:,2], color='r', length=0.01, normalize=True)
        ax.quiver(_real_shape[:,0], _real_shape[:,1], _real_shape[:,2], _real_d1[:,0], _real_d1[:,1], _real_d1[:,2], color='g', length=0.01, normalize=True)
        ax.quiver(_real_shape[:,0], _real_shape[:,1], _real_shape[:,2], _real_d2[:,0], _real_d2[:,1], _real_d2[:,2], color='b', length=0.01, normalize=True)
        # Plot predicted directors
        ax.quiver(_pred_shape[:,0], _pred_shape[:,1], _pred_shape[:,2], _pred_d3[:,0], _pred_d3[:,1], _pred_d3[:,2], color='r', length=0.01, normalize=True)
        ax.quiver(_pred_shape[:,0], _pred_shape[:,1], _pred_shape[:,2], _pred_d1[:,0], _pred_d1[:,1], _pred_d1[:,2], color='g', length=0.01, normalize=True)
        ax.quiver(_pred_shape[:,0], _pred_shape[:,1], _pred_shape[:,2], _pred_d2[:,0], _pred_d2[:,1], _pred_d2[:,2], color='b', length=0.01, normalize=True)
    if PLOT_CURVATURE:
        # Plot real curvature
        ax.quiver(_real_shape[:,0], _real_shape[:,1], _real_shape[:,2], _real_curv_rotvec[:,0], _real_curv_rotvec[:,1], _real_curv_rotvec[:,2], color='m')
        # Plot predicted curvature
        ax.quiver(_pred_shape[:,0], _pred_shape[:,1], _pred_shape[:,2], _pred_curv_rotvec[:,0], _pred_curv_rotvec[:,1], _pred_curv_rotvec[:,2], color='y')
    # Plot finer shape
    #ax.plot(pos_finer[:,0], pos_finer[:,1], pos_finer[:,2], color='y', label='Finer Shape')
    # Plot initial shape
    ax.plot(init_shape[:,0], init_shape[:,1], init_shape[:,2], color='k', marker='.', label='Initial Shape')
    ax.legend()



    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    #ax.axis('equal')

    if SET_AXES_EQUAL:
        set_axes_equal(ax)
    plt.show()
    plt.close()