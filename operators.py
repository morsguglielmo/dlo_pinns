import torch
import numpy as np
from torch import arccos, sin

def batch_torch_quat_to_rot(q: torch.Tensor) -> torch.Tensor:
    """
    Convert a batch of quaternions to rotation matrices.
    Args:
        q (torch.Tensor): A tensor of shape (n,4) where each row is a quaternion (x, y, z, w).
    Returns:
        torch.Tensor: A tensor of shape (n,3,3) containing the corresponding rotation matrices.
    """
    
    # Normalize quaternions to avoid numerical instability
    q = q / q.norm(dim=1, keepdim=True)
    
    x, y, z, w = q.unbind(dim=1)

    # Compute the elements of the rotation matrix
    xx, yy, zz, ww = x*x, y*y, z*z, w*w
    xy, xz, yz, xw, yw, zw = x*y, x*z, y*z, x*w, y*w, z*w

    R = torch.stack([
        torch.stack([ww + xx - yy - zz, 2 * (xy - zw), 2 * (xz + yw)], dim=-1),
        torch.stack([2 * (xy + zw), ww - xx + yy - zz, 2 * (yz - xw)], dim=-1),
        torch.stack([2 * (xz - yw), 2 * (yz + xw), ww - xx - yy + zz], dim=-1)
    ], dim=1)

    return R.to(q.device)

def element_wise_derivative(tensor: torch.Tensor, 
                            tt: torch.Tensor,
                            scaling: float = 1.0) -> torch.Tensor:
    '''
    Computes the element-wise derivative of a tensor (output of NN) with respect to time (input to NN) using torch.autograd
    Args:
        tensor: torch.Tensor of shape (batch_size, m, n)
        tt: torch.Tensor of shape (batch_size, 1)
    Outputs:
        derivative: torch.Tensor of shape (batch_size, m, n)
    '''
    # add dimension to tensor in necessary
    if len(tensor.shape) == 2:
        tensor = tensor.unsqueeze(-1)
    _, m, n = tensor.shape
    derivatives = []

    for i in range(m):
        row_derivatives = []
        for j in range(n):
            grad = torch.autograd.grad(
                tensor[:, i, j], tt,
                grad_outputs=torch.ones_like(tensor[:, i, j]),
                create_graph=True,
                retain_graph=True
            )[0]  # shape: (batch_size, 1)
            row_derivatives.append(grad)
        row_derivatives = torch.stack(row_derivatives, dim=1)  # (batch_size, n, 1)
        derivatives.append(row_derivatives)
    
    # Stack rows: list of (batch_size, n, 1) → (batch_size, m, n)
    derivatives = torch.stack(derivatives, dim=1).squeeze(-1)
    return derivatives * scaling

def hat(uR: torch.Tensor) -> torch.Tensor:
    """
    Compute the skew symmetric representation of the given tensor
    Args:
        uR: tensor (N,3,1)

    Returns:
        uR_skew: tensor (-1, 3, 3)

    Credits: https://github.com/Martin-Bensch/tdcr-pinn.git
    """
    # Create generators
    ez = torch.FloatTensor([0,-1,0,1,0,0,0,0,0]).reshape((1,1,3,3))
    ey = torch.FloatTensor([0,0,1,0,0,0,-1,0,0]).reshape((1,1,3,3))
    ex = torch.FloatTensor([0,0,0,0,0,-1,0,1,0]).reshape((1,1,3,3))
    exyz = torch.cat([ex, ey, ez], dim=1)
    Exyz = torch.cat([exyz] * uR.shape[0], dim=0)

    uRN311 = uR.reshape((-1, 3, 1, 1))

    uRhat_ = uRN311 * Exyz.to(uR.device)

    uRhat = torch.sum(uRhat_, dim=1)
    return uRhat

def quat_multiply(quat1: torch.Tensor, quat2: torch.Tensor) -> torch.Tensor:
    """
    Multiply two quaternions in the form of (x, y, z, w).
    Args:
        quat1 (torch.Tensor): First quaternion of shape (b, 4).
        quat2 (torch.Tensor): Second quaternion of shape (b, 4).
    Returns:
        quat1_x_quat2: torch.Tensor: Resulting quaternion of shape (b, 4).
        
    Source: https://it.mathworks.com/help/aeroblks/quaternionmultiplication.html
    """
    device = quat1.device
    q0 = quat1[:, 3]
    q1 = quat1[:, 0]
    q2 = quat1[:, 1]
    q3 = quat1[:, 2]
    r0 = quat2[:, 3]
    r1 = quat2[:, 0]
    r2 = quat2[:, 1]
    r3 = quat2[:, 2]
    t0 = (r0 * q0 - r1 * q1 - r2 * q2 - r3 * q3)
    t1 = (r0 * q1 + r1 * q0 - r2 * q3 + r3 * q2)
    t2 = (r0 * q2 + r1 * q3 + r2 * q0 - r3 * q1)
    t3 = (r0 * q3 - r1 * q2 + r2 * q1 + r3 * q0)
    prod = torch.stack([t1, t2, t3, t0], dim=1)
    return prod.to(device)

def quat_multiply_np(quat1: np.ndarray, quat2: np.ndarray) -> np.ndarray:
    """
    Multiply two quaternions q1 x q2 in the form of (x, y, z, w).
    Args:
        q1 (np.ndarray): First quaternion of shape (4,).
        q2 (np.ndarray): Second quaternion of shape (4,).
    Returns:
        np.ndarray: Resulting quaternion of shape (4,).
    """
    
    q0 = quat1[3]
    q1 = quat1[0]
    q2 = quat1[1]
    q3 = quat1[2]
    r0 = quat2[3]
    r1 = quat2[0]
    r2 = quat2[1]
    r3 = quat2[2]
    t0 = (r0 * q0 - r1 * q1 - r2 * q2 - r3 * q3)
    t1 = (r0 * q1 + r1 * q0 - r2 * q3 + r3 * q2)
    t2 = (r0 * q2 + r1 * q3 + r2 * q0 - r3 * q1)
    t3 = (r0 * q3 - r1 * q2 + r2 * q1 + r3 * q0)

    return np.array([t1, t2, t3, t0])

def quat_slerp(q1: torch.Tensor, q2: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """
    Spherical linear interpolation (SLERP) between two quaternions.
    Args:
        q1 (torch.Tensor): First quaternion of shape (b, 4).
        q2 (torch.Tensor): Second quaternion of shape (b, 4).
        t (torch.Tensor): Interpolation parameter in the range [0, 1] of shape (b,).
    Returns:
        torch.Tensor: Interpolated quaternion of shape (b, 4).
    """

    # Compute the dot product
    dot = (q1 * q2).sum(dim=1)

    # Ensure the dot product is in the range [-1, 1]
    dot = torch.clamp(dot, -1.0, 1.0)

    # Compute half the angular distance between the quaternions
    theta = arccos(dot)
    
    # Compute the sin of the angle
    sin_theta = sin(theta) + 1e-6  # Avoid division by zero

    # Compute the weights for interpolation
    w1 = sin((1 - t) * theta) / sin_theta
    w2 = sin(t * theta) / sin_theta

    # Perform SLERP
    result = w1.unsqueeze(1) * q1 + w2.unsqueeze(1) * q2

    return result.to(q1.device)

def np_quat_slerp(q1:np.array, q2:np.array, t=0.5) -> np.array:
    """
    Spherical linear interpolation (SLERP) between two quaternions.
    Args:
        q1 (np.ndarray): First quaternion of shape (4,).
        q2 (np.ndarray): Second quaternion of shape (4,).
        t (float): Interpolation parameter in the range [0, 1].
    Returns:
        np.ndarray: Interpolated quaternion of shape (4,).

    See https://it.mathworks.com/help/nav/ref/quaternion.slerp.html
    """
    # Compute the dot product
    dot = np.dot(q1, q2)

    # Ensure the dot product is in the range [-1, 1]
    dot = np.clip(dot, -1.0, 1.0)

    # Compute half the angular distance between the quaternions
    theta = np.arccos(dot)
    
    # Compute the sin of the angle
    sin_theta = np.sin(theta)

    # Compute the interpolation coefficients
    s1 = np.sin((1 - t) * theta) / sin_theta
    s2 = np.sin(t * theta) / sin_theta

    # Perform SLERP
    temp = s1 * q1 + s2 * q2
    return temp / np.linalg.norm(temp)

# 6D to rotation matrix mapping
# Credits to: https://github.com/utiasSTARS/bingham-rotation-learning
# and 
# Yi Zhou et al. “On the Continuity of Rotation Representations in Neural Networks”. In:
# Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition
# (CVPR). 2019.

# N x 3 -> N x 3 (unit norm)
def normalize_vectors(vecs):
    if vecs.dim() < 2:
        vecs = vecs.unsqueeze(dim=0)
    return vecs/vecs.norm(dim=1, keepdim=True, p=2)
    
def sixD_to_rot(sixdim):
    if sixdim.dim() < 2:
        sixdim = sixdim.unsqueeze(dim=0)
    a1 = sixdim[:,0:3]#batch*3
    a2 = sixdim[:,3:6]#batch*3
        
    b1 = normalize_vectors(a1)
    '''
    # og
    z = cross_product(x,y_raw) 
    z = normalize_vectors(z)
    y = cross_product(z,x)
    '''
    b2 = normalize_vectors(a2 - torch.sum(b1*a2, dim=1, keepdim=True) * b1)
    b3 = normalize_vectors(torch.cross(b1, b2, dim=1))

    b1 = b1.view(-1, 3, 1)  # N x 3 x 1
    b2 = b2.view(-1, 3, 1)  # N x 3 x 1
    b3 = b3.view(-1, 3, 1)  # N x 3 x 1

    rotmat = torch.cat([b1, b2, b3], dim=2)  # N x 3 x 3
    
    return rotmat