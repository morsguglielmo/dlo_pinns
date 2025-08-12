import torch
from torch.nn.functional import normalize
from dlo_elastica.dlo_model import DloModelParams
from operators import batch_torch_quat_to_rot, element_wise_derivative, hat, quat_multiply
from const import DloConstants
import numpy as np

PI = np.pi

# QUATERIONS ARE IN THE FORM [x, y, z, w]

##############################################################
# from https://github.com/utiasSTARS/bingham-rotation-learning

## quats
def quat_norm_diff(q_a, q_b):
    assert(q_a.shape == q_b.shape)
    assert(q_a.shape[-1] == 4)
    if q_a.dim() < 2:
        q_a = q_a.unsqueeze(0)
        q_b = q_b.unsqueeze(0)
    return torch.min((q_a-q_b).norm(dim=1), (q_a+q_b).norm(dim=1)).squeeze()

def quat_chordal_squared_loss(q, q_target, reduce=True):
    assert(q.shape == q_target.shape)
    d = quat_norm_diff(q, q_target)
    losses =  2*d*d*(4. - d*d) 
    loss = losses.mean() if reduce else losses
    return loss

## Rotation matrices
def rotmat_frob_squared_norm_loss(C, C_target, reduce=True):
    """Return the Frobenius norm of the difference betwen two batchs of N rotation matrices."""
    assert(C.shape == C_target.shape)
    if C.dim() < 3:
        C = C.unsqueeze(dim=0)
        C_target = C_target.unsqueeze(dim=0)
    losses = (C - C_target).norm(dim=[1,2])**2 #6. - 2.*trace(C.bmm(C_target.transpose(1,2)))
    loss = losses.mean() if reduce else losses
    return loss

##############################################################

def vectorized_geodesic_error(pred: torch.Tensor, 
                              target: torch.Tensor) -> torch.Tensor:
    """
    Loss metric for quaternions. Provides smooth transition from q to -q.
    Args:
        pred: (batch, 4)
        target: (batch, 4)
    """
    # normalize preds
    pred = normalize(pred, dim=1)

    # Compute dot product
    dot_product = torch.sum(pred * target, dim=1, keepdim=True)

    # Compute geodesic loss
    loss = 1.0 - dot_product.squeeze(1) ** 2
    return loss.mean()


def vectorized_unitary_quat_criterion(quat: torch.Tensor, 
                                      beta: float = 1.0) -> torch.Tensor:
    """
    Loss metric for quaternion unitary constraint.
    Args:
        quat: (batch, 4)
        beta: weight for the loss
    """
    norm = torch.linalg.norm(quat, dim=1)
    return beta*((1.0 - norm)**2).mean()

# credits to: https://github.com/Martin-Bensch/tdcr-pinn.git
def pp_dot_loss_fn(pp_dot: torch.Tensor,
                  rot_pred: torch.Tensor) -> torch.Tensor:
    """
    pp_dot = R * v
    Args:
        pp_dot: (batch, 3, 1)
        rot_pred: (batch, 3, 3)
    """
    
    v = torch.tensor([0.0, 0.0, 1.0], device=pp_dot.device).reshape(1, 3, 1).expand(pp_dot.shape[0], -1, -1)
    dp_d = pp_dot - rot_pred @ v
    dp_d_sq = dp_d.pow(2)
    dp_mean_batch = torch.mean(dp_d_sq, 0, keepdim=True)
    dp_loss = torch.mean(dp_mean_batch)
    return dp_loss

# credits to: https://github.com/Martin-Bensch/tdcr-pinn.git
def rot_dot_loss_fn(R_d, R, u_hat):

    dR_d = R_d - R @ u_hat
    dR_d_sq = dR_d.pow(2)
    dR_mean_batch = torch.mean(dR_d_sq, 0, keepdim=True)
    dR_loss = torch.sum(dR_mean_batch) / 9
    return dR_loss

# credits to: https://github.com/Martin-Bensch/tdcr-pinn.git
def compute_pd_loss(p_d, R, v):
    dp_d = p_d - R @ v
    dp_d_sq = dp_d.pow(2)
    dp_mean_batch = torch.mean(dp_d_sq, 0, keepdim=True)
    dp_loss = torch.mean(dp_mean_batch)
    return dp_loss

def vv_dot_loss_fn():
    pass

# credits to: https://github.com/Martin-Bensch/tdcr-pinn.git
def uu_dot_loss_fn(uu_hat: torch.Tensor,
                  uu: torch.Tensor,
                  uu_dot: torch.Tensor,
                  Kbt: torch.Tensor,
                  Kse: torch.Tensor) -> torch.Tensor:
    """
    Loss regarding angular strain governing ODE (Cosserat model)
    u_dot = u_dot_ref - K_bt⁻¹ * [  hat(u) * K_bt * (u - u_ref) + hat(v) * K_se * (v - v_ref) + Rᵀ * l ]
    which simplified becomes:
    u_dot = - K_bt⁻¹ * [  hat(u) * K_bt * u ]
    Args:
        uu_hat: (batch, 3, 3)
        uu: (batch, 3, 1)
        uu_dot: (batch, 3, 1)
        Kbt: (3, 3)
        Kse: (3, 3)
    """
    
    Kbt_inv = torch.linalg.inv(Kbt)

    _Kbt_inv = Kbt_inv.expand(uu.shape[0], -1, -1) #shape (B,3,3)
    _Kbt = Kbt.expand(uu.shape[0], -1, -1)  #shape (B,3,3)
    #print("_Kbt_inv shape", _Kbt_inv.shape)
    #print("_Kbt shape", _Kbt.shape)

    d_uu = uu_dot + _Kbt_inv @ (uu_hat @ (_Kbt @ uu))
    d_uu_mean_batch = torch.mean(d_uu**2, dim=0)
    loss = torch.mean(d_uu_mean_batch)
    return loss
    
def compute_physics_loss(inputs,
                         model,
                         dlo_params: DloModelParams,
                         learn_curvature) -> torch.Tensor:
    """
    Master function to compute the physics loss for the DLO.
    Args:
        pos_pred: (b, 3)
        quat_pred: (b, 4)
        _uu: (b, 4)
        _vv: (b, 4)
        ss_physics: (b,1)
        youngs_modulus: (b,1)
        radius: (b,1)
        dlo_params: DloModelParams
        learn_curvature: bool, if True, curvature is learned
    """
    init_shape = inputs[0]
    init_directors = inputs[1]
    action1 = inputs[2]
    action2 = inputs[3]
    _arc = inputs[4]

    # compute predictions
    arc = _arc.detach().clone()
    pos_pred, dir_pred, _uu = model(init_shape, 
                                        init_directors, 
                                        action1, 
                                        action2, 
                                        arc)
    # compute predicions to be used for derivatives
    # check if model is in eval mode
    if model.training:
        model.eval() # set model to eval mode
        was_training = True
    arc_4d = _arc.detach()
    arc_4d.requires_grad = True
    pos_pred_4d, dir_pred_4d, _uu_4d = model(init_shape, 
                                                    init_directors, 
                                                    action1, 
                                                    action2, 
                                                    arc_4d)
    if was_training:
        model.train() # set model back to train mode

    uu_pred = (_uu[:,:3] * _uu[:,-1].unsqueeze(1) * 100 * (PI/2)).unsqueeze(-1) # in case _uu is 4 dim: vec + norm_scaled - shape (B,3,1)
    uu_4d = (_uu_4d[:,:3] * _uu_4d[:,-1].unsqueeze(1) * 100 * (PI/2)).unsqueeze(-1) # in case _uu is 4 dim: vec + norm_scaled - shape (B,3,1)

    dlo_const = DloConstants(dlo_params, device=pos_pred.device)
    Kse = dlo_const.get_Kse() #shape (3,3)
    Kbt = dlo_const.get_Kbt() #shape (3,3)

    rot_pred = batch_torch_quat_to_rot(dir_pred)#.transpose(-1,-2) # no transpose if it is applied in the dataset
    rot_pred_4d = batch_torch_quat_to_rot(dir_pred_4d)

    pp_dot = element_wise_derivative(pos_pred_4d, arc_4d).reshape(-1, 3, 1)
    pp_dot_loss = pp_dot_loss_fn(pp_dot, rot_pred)

    if learn_curvature:
        uu_hat = hat(uu_pred)
        #print("uu hat shape", uu_hat.shape)
        rot_dot = element_wise_derivative(rot_pred_4d, arc_4d)
        rot_dot_loss = rot_dot_loss_fn(rot_dot, rot_pred, uu_hat)
    else:
        rot_dot_loss = torch.tensor(0.0, device=pos_pred.device)

    if learn_curvature:
        uu_dot = element_wise_derivative(uu_4d, arc_4d).reshape(-1, 3, 1)
        #print("uu dot shape", uu_dot.shape)
        uu_dot_loss = uu_dot_loss_fn(uu_hat, uu_pred, uu_dot, Kbt, Kse)
    else:
        uu_dot_loss = torch.tensor(0.0, device=pos_pred.device)

    return pp_dot_loss, rot_dot_loss, uu_dot_loss
    
    


def compute_boundary_loss_pos_s0(preds: torch.tensor,
                                 init_shape: torch.tensor,
                                 action1: torch.tensor) -> torch.tensor:
    """
    Compute position boundary loss for s=0
    f(s=0,.) = p(0) + action1[:3]
    Args:
        preds (b, 3)
        init_shape (b, 3, n_elem)
        action1 (b, 7)
    """
    init_end1 = init_shape[:, :, 0] # bx3
    action1_lin = action1[:, :3] # bx3
    diff = preds - (init_end1 + action1_lin)
    return torch.mean(diff**2, dim=1).mean()

def compute_boundary_loss_pos_sL(preds: torch.tensor,
                                 init_shape: torch.tensor,
                                 action2: torch.tensor) -> torch.tensor:
    """
    Compute position boundary loss for s=1
    f(s=1,.) = p(-1) + action2[:3]
    Args:
        preds (b, 3)
        init_shape (b, 3, n_elem)
        action1 (b, 7)
    """
    init_end2 = init_shape[:, :, -1] # bx3
    action2_lin = action2[:, :3] # bx3
    diff = preds - (init_end2 + action2_lin)
    return torch.mean(diff**2, dim=1).mean()


def compute_boundary_loss_quat_s0(preds: torch.tensor,
                                  init_directors: torch.tensor,
                                  action1: torch.tensor) -> torch.tensor:
    """
    Compute quaternion boundary loss for s=0
    f(s=0,.) = action1[3:7] * q0
    Args:
        preds (b, 4)
        init_directors (b, 4, n_elem)
        action1 (b, 7)
    """
    init_dir1 = init_directors[:, :, 0] # bx4
    action1_rot = action1[:, 3:7] # bx4
    # actual_quat = quat_multiply(action1_rot, init_dir1)
    actual_quat = quat_multiply(init_dir1, action1_rot)
    return vectorized_geodesic_error(preds, actual_quat)
    #return quat_chordal_squared_loss(preds, actual_quat)


def compute_boundary_loss_quat_sL(preds: torch.tensor,
                                  init_directors: torch.tensor,
                                  action2: torch.tensor) -> torch.tensor:
    """
    Compute quaternion boundary loss for s=1
    f(s=1,.) = action2[3:7] * qL
    Args:
        preds (b, 4)
        init_directors (b, 4, n_elem)
        action2 (b, 7)
    """
    init_dir2 = init_directors[:, :, -1] # bx4
    action2_rot = action2[:, 3:7] # bx4
    #actual_quat = quat_multiply(action2_rot, init_dir2)
    actual_quat = quat_multiply(init_dir2, action2_rot)
    return vectorized_geodesic_error(preds, actual_quat)
    #return quat_chordal_squared_loss(preds, actual_quat)


def compute_total_length_loss(nodes: torch.Tensor,
                              dlo_params: DloModelParams,
                              samples: int,
                              delta: float = 0.0,
                              ) -> torch.Tensor:
    
    """
    Compute the total length loss for the DLO.
    Args:
        nodes: (samples * n_elem, 3)
        dlo_params: dlo params
        samples: number of samples
    """
    length = dlo_params.length - 2 * delta
    n_elem = nodes.shape[0] // samples
    losses = []
    for jj in range(samples):
        losses.append(compute_sample_length_loss(nodes[jj*n_elem:(jj+1)*n_elem], length))
    losses_tensor = torch.stack(losses)
    loss = torch.mean(losses_tensor)
    return loss

def compute_sample_length_loss(nodes: torch.Tensor,
                               length: float) -> torch.Tensor:
    """
    Compute the length loss for a single sample.
    Args:
        nodes: (n_elem, 3)
        length: length of the DLO
    """
    norms = torch.linalg.norm(nodes[1:] - nodes[:-1], dim=1)
    temp = torch.sum(norms) - length
    loss = temp ** 2
    return loss

def compute_boundary_loss_rot_s0(preds: torch.tensor,
                                  init_directors: torch.tensor,
                                  action1: torch.tensor) -> torch.tensor:
    """
    Compute quaternion boundary loss for s=0
    f(s=0,.) = action1[3:7] * q0
    Args:
        preds (b, 4)
        init_directors (b, 4, n_elem)
        action1 (b, 7)
    """
    init_dir1 = init_directors[:, :, 0] # bx4
    action1_rot = action1[:, 3:7] # bx4
    # actual_quat = quat_multiply(action1_rot, init_dir1)
    actual_quat = quat_multiply(init_dir1, action1_rot)
    actual_rot = batch_torch_quat_to_rot(actual_quat)
    return rotmat_frob_squared_norm_loss(preds, actual_rot)


def compute_boundary_loss_rot_sL(preds: torch.tensor,
                                  init_directors: torch.tensor,
                                  action2: torch.tensor) -> torch.tensor:
    """
    Compute quaternion boundary loss for s=1
    f(s=1,.) = action2[3:7] * qL
    Args:
        preds (b, 4)
        init_directors (b, 4, n_elem)
        action2 (b, 7)
    """
    init_dir2 = init_directors[:, :, -1] # bx4
    action2_rot = action2[:, 3:7] # bx4
    actual_quat = quat_multiply(init_dir2, action2_rot)
    actual_rot = batch_torch_quat_to_rot(actual_quat)
    return rotmat_frob_squared_norm_loss(preds, actual_rot)
