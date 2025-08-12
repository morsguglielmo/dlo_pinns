import torch
import torch.nn as nn
import torch.nn.functional as F

from operators import quat_multiply, batch_torch_quat_to_rot, hat
from model import DloNeuralField, DloNf_AA

class Ansatz_full(nn.Module):
    '''
    Old actions
    '''
    def __init__(self, n_elem, angle_size, action_dim, end1, end2):
        super(Ansatz_full, self).__init__()
        self.nn = DloNeuralField(n_elem, angle_size, action_dim)
        self.end1 = end1
        self.end2 = end2

    def normalize_quats(self, quats):
        """
        Normalize the quaternions to unit length.
        quats: (B, 4)
        """
        norms = torch.norm(quats, dim=1, keepdim=True)
        return quats / norms
    
    def forward(self, init_shape, init_dir, action1, action2, arc_length_raw):

        pos, dir, uu = self.nn(init_shape, init_dir, action1, action2, arc_length_raw)

        target_pos1 = init_shape[:,:,0] + action1[:,:3]
        target_pos2 = init_shape[:,:,-1] + action2[:,:3]

        init_dir1 = init_dir[:, :, 0] # bx4
        action1_quat = action1[:, 3:7] # bx4
        target_dir1 = quat_multiply(action1_quat, init_dir1)
        init_dir2 = init_dir[:, :, -1] # bx4
        action2_quat = action2[:, 3:7] # bx4
        target_dir2 = quat_multiply(action2_quat, init_dir2)

        k_target_pos1 = (1/(self.end1-self.end2))*(arc_length_raw-self.end2)
        k_target_pos2 = (1/(self.end2-self.end1))*(arc_length_raw-self.end1)
        pos = k_target_pos2*target_pos2 + k_target_pos1*target_pos1 + k_target_pos2*k_target_pos1*pos
        dir = k_target_pos2*target_dir2 + k_target_pos1*target_dir1 + k_target_pos2*k_target_pos1*dir

        # Normalize the quaternions
        dir = self.normalize_quats(dir)

        return pos, dir, uu
    
class Ansatz(nn.Module):
    def __init__(self, n_elem, angle_size, action_dim, end1, end2, k_exp = 0.2):
        super(Ansatz, self).__init__()
        self.nn = DloNeuralField(n_elem, angle_size, action_dim)
        self.end1 = end1
        self.end2 = end2
        self.k_exp = k_exp
    
    def forward(self, init_shape, init_dir, action1, action2, arc_length_raw):

        pos, dir, uu = self.nn(init_shape, init_dir, action1, action2, arc_length_raw)

        target_pos1 = init_shape[:,:,0] + action1[:,:3]
        target_pos2 = init_shape[:,:,-1] + action2[:,:3]

        k_target_pos1 = (1/(self.end1-self.end2))*(arc_length_raw-self.end2)
        k_target_pos2 = (1/(self.end2-self.end1))*(arc_length_raw-self.end1)
        k1 = k_target_pos1#**(1/self.k_exp)
        k2 = k_target_pos2#**(1/self.k_exp)
        k12 = (k_target_pos1*k_target_pos2)**(self.k_exp)
        pos = k2*target_pos2 + k1*target_pos1 + k12*pos

        return pos, dir, uu
        
class Ansatz_pR(nn.Module):
    def __init__(self, n_elem, angle_size, action_dim, end1, end2, k_exp = 0.8):
        super(Ansatz_pR, self).__init__()
        self.nn = DloNf_AA(n_elem, angle_size, action_dim)
        self.end1 = end1
        self.end2 = end2
        self.k_exp = k_exp

    def log_SO3(self, R):
        # From matrix log map (Rodrigues' formula)
        trace = torch.diagonal(R, dim1=-2, dim2=-1).sum(-1)
        #print(trace.shape)
        theta = torch.acos(((trace - 1) / 2).clamp(-1.0, 1.0))
        #print(theta.shape)
        lnR = theta[..., None, None] / (2 * torch.sin(theta[..., None, None] + 1e-8)) * (R - R.transpose(-1, -2))
        #print(lnR.shape)
        return torch.stack([lnR[:, 2, 1], lnR[:, 0, 2], lnR[:, 1, 0]], dim=1)
    
    def expmap_SO3(self,w):
        theta = torch.linalg.norm(w, dim=-1, keepdim=True).clamp(min=1e-8)
        w_hat = hat(w / theta)
        I = torch.eye(3, device=w.device).expand(w.shape[0], 3, 3)
        sin_term = torch.sin(theta)[..., None]
        cos_term = 1 - torch.cos(theta)[..., None]
        w_hat_sq = torch.matmul(w_hat, w_hat)
        return I + sin_term * w_hat + cos_term * w_hat_sq
    
    def forward(self, init_shape, init_dir, action1, action2, arc_length_raw):

        pos, dir, uu = self.nn(init_shape, init_dir, action1, action2, arc_length_raw)

        target_pos1 = init_shape[:,:,0] + action1[:,:3]
        target_pos2 = init_shape[:,:,-1] + action2[:,:3]

        init_dir1 = init_dir[:, :, 0] # bx4
        action1_quat = action1[:, 3:7] # bx4
        target_dir1 = quat_multiply(init_dir1, action1_quat)
        target_dir1 = batch_torch_quat_to_rot(target_dir1)
        init_dir2 = init_dir[:, :, -1] # bx4
        action2_quat = action2[:, 3:7] # bx4
        target_dir2 = quat_multiply(init_dir2, action2_quat)
        target_dir2 = batch_torch_quat_to_rot(target_dir2)

        # Modulating parameters
        k1 = ((1/(self.end1-self.end2))*(arc_length_raw-self.end2))**(1/self.k_exp) # -(s-L)/L
        k2 = ((1/(self.end2-self.end1))*(arc_length_raw-self.end1))**(1/self.k_exp) # s/L
        #print(k1.shape)
        #print(k2.shape)
        #print(dir.shape)

        # position wrapping
        pos = k2*target_pos2 + k1*target_pos1 + ((k1*k2)**self.k_exp)*pos

        # rotation wrapping
        delta_R = torch.matmul(target_dir1.transpose(-1, -2), target_dir2)
        #print(delta_R.shape)
        theta_rel = self.log_SO3(delta_R)
        #print(theta_rel.shape)
        compL = k2*theta_rel
        #print(compL.shape)
        comp_interp = ((k1*k2)**self.k_exp)*dir
        #print(comp_interp.shape)
        theta_interp = comp_interp + compL
        R_rel = self.expmap_SO3(theta_interp)
        dir = torch.bmm(target_dir1, R_rel)

        return pos, dir, uu

if __name__ == "__main__":

    pass
