import torch
import torch.nn as nn
import torch.nn.functional as F
from operators import sixD_to_rot

class FiLM_Linear(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(FiLM_Linear, self).__init__()
        self.gamma = nn.Linear(1, input_dim)
        self.beta = nn.Linear(1, input_dim)
        self.linear = nn.Linear(input_dim, output_dim)

    def forward(self, x, t):
        """
        x: (B, feature_dim)
        t: (B, 1)
        """
        gamma = self.gamma(t)
        beta = self.beta(t)
        return self.linear(gamma * x + beta)
    
class FiLM_Linear_drop(nn.Module):
    def __init__(self, input_dim, output_dim, dropout_prob=0.3):
        super(FiLM_Linear_drop, self).__init__()
        self.gamma = nn.Linear(1, input_dim)
        self.beta = nn.Linear(1, input_dim)
        self.dropout = nn.Dropout(p=dropout_prob)
        self.linear = nn.Linear(input_dim, output_dim)

    def forward(self, x, t):
        gamma = self.gamma(t)
        beta = self.beta(t)
        modulated = gamma * x + beta
        modulated = self.dropout(modulated)
        return self.linear(modulated)


class DloNeuralField(nn.Module):
    def __init__(self, n_elem, angle_size, action_dim, width=300):
        super(DloNeuralField, self).__init__()

        state_dim = 3 * n_elem
        directors_dim = n_elem * angle_size
        activation = nn.Softplus()
        #activation = nn.GELU()
        #width = 256

        self.activation = activation
        self.angle_size = angle_size

        self.position_processor = nn.Sequential(
            nn.Flatten(),
            nn.Linear(state_dim, width),
            activation,
            nn.Linear(width, width),
            activation,
            nn.Linear(width, width),
            activation
        )
        self.director_processor = nn.Sequential(
            nn.Flatten(),
            nn.Linear(directors_dim, width),
            activation,
            nn.Linear(width, width),
            activation,
            nn.Linear(width, width),
            activation
        )
        self.action_processor = nn.Sequential(
            nn.Linear(action_dim, width),
            activation,
            nn.Linear(width, width),
            activation,
            nn.Linear(width, width),
            activation
        )
        self.combined_size = width * 4
        self.combined_processor = nn.Sequential(
            nn.Linear(self.combined_size, self.combined_size),
            activation,
            nn.Linear(self.combined_size, self.combined_size),
            activation,
            #nn.Linear(self.combined_size, self.combined_size),
            #activation
        )
        
        #self.pos_0 = FiLM_Linear(self.combined_size, width)
        self.pos_1 = FiLM_Linear(self.combined_size, width)
        self.pos_2 = FiLM_Linear(width, width)
        self.pos_3 = FiLM_Linear(width, 3)

        #self.dir_0 = FiLM_Linear(self.combined_size, width)
        self.dir_1 = FiLM_Linear(self.combined_size, width)
        self.dir_2 = FiLM_Linear(width, width)
        self.dir_3 = FiLM_Linear(width, angle_size)

        #self.uu_0 = FiLM_Linear(self.combined_size, width)
        self.uu_1 = FiLM_Linear(self.combined_size, width)
        self.uu_2 = FiLM_Linear(width, width)
        self.uu_3 = FiLM_Linear(width, 3) # 3

    def normalize_quats(self, quats):
        """
        Normalize the quaternions to unit length.
        quats: (B, 4)
        """
        norms = torch.norm(quats, dim=1, keepdim=True)
        return quats / norms

    def forward(self, init_shape, init_dir, action1, action2, arc_length_raw):
        """
        init_shape: (B, 3, n_elem)
        init_dir: (B, angle_size, n_elem)
        action1: (B, action_dim)
        action2: (B, action_dim)
        arc_length: (B,)
        """
        arc_length = arc_length_raw / 0.5 # normalize wrt total length

        # Process the inputs
        init_shape = self.position_processor(init_shape)
        init_dir = self.director_processor(init_dir)
        action1 = self.action_processor(action1)
        action2 = self.action_processor(action2)

        # Combine the inputs
        combined = torch.cat([init_shape, init_dir, action1, action2], dim=1)
        combined = self.combined_processor(combined)# + combined

        # State pipeline
        #pos = self.activation(self.pos_0(combined, arc_length))
        pos = self.activation(self.pos_1(combined, arc_length))
        pos = self.activation(self.pos_2(pos, arc_length))
        pos = self.pos_3(pos, arc_length)

        # Director pipeline
        #dir = self.activation(self.dir_0(combined, arc_length))
        dir = self.activation(self.dir_1(combined, arc_length))
        dir = self.activation(self.dir_2(dir, arc_length))
        dir = self.dir_3(dir, arc_length)
        # Normalize the quaternions
        dir = self.normalize_quats(dir)

        #uu = self.activation(self.uu_0(combined, arc_length))
        uu = self.activation(self.uu_1(combined, arc_length))
        uu = self.activation(self.uu_2(uu, arc_length))
        uu = self.uu_3(uu, arc_length)
        # OG
        #uu_vec = uu[:,:3]# / torch.norm(uu[:,:3], dim=1, keepdim=True)
        #uu_out = torch.cat([uu_vec, uu[:,-1].unsqueeze(1)], dim=1)

        uu_vec = uu[:,:3] / torch.norm(uu[:,:3], dim=1, keepdim=True)
        norm = torch.norm(uu[:,:3], dim=1)
        uu_out = torch.cat([uu_vec, norm.unsqueeze(1)], dim=1)
        
        return pos, dir, uu_out


class DloNf_AA(nn.Module):
    '''
    Dlo Neural Field with axis and angle representation.
    To be used with Ansatz_pR.
    '''
    def __init__(self, n_elem, angle_size, action_dim, width=300):
        super(DloNf_AA, self).__init__()

        state_dim = 3 * n_elem
        directors_dim = n_elem * angle_size
        activation = nn.Softplus()
        #activation = nn.GELU()
        #width = 256

        self.activation = activation
        self.angle_size = angle_size

        self.position_processor = nn.Sequential(
            nn.Flatten(),
            nn.Linear(state_dim, width),
            activation,
            nn.Linear(width, width),
            activation,
            nn.Linear(width, width),
            activation
        )
        self.director_processor = nn.Sequential(
            nn.Flatten(),
            nn.Linear(directors_dim, width),
            activation,
            nn.Linear(width, width),
            activation,
            nn.Linear(width, width),
            activation
        )
        self.action_processor = nn.Sequential(
            nn.Linear(action_dim, width),
            activation,
            nn.Linear(width, width),
            activation,
            nn.Linear(width, width),
            activation
        )
        self.combined_size = width * 4
        self.combined_processor = nn.Sequential(
            nn.Linear(self.combined_size, self.combined_size),
            activation,
            nn.Linear(self.combined_size, self.combined_size),
            activation,
            #nn.Linear(self.combined_size, self.combined_size),
            #activation
        )
        
        #self.pos_0 = FiLM_Linear(self.combined_size, width)
        self.pos_1 = FiLM_Linear(self.combined_size, width)
        self.pos_2 = FiLM_Linear(width, width)
        self.pos_3 = FiLM_Linear(width, 3)

        #self.dir_0 = FiLM_Linear(self.combined_size, width)
        self.dir_1 = FiLM_Linear(self.combined_size, width)
        self.dir_2 = FiLM_Linear(width, width)
        self.dir_3 = FiLM_Linear(width, 3)

        #self.uu_0 = FiLM_Linear(self.combined_size, width)
        self.uu_1 = FiLM_Linear(self.combined_size, width)
        self.uu_2 = FiLM_Linear(width, width)
        self.uu_3 = FiLM_Linear(width, 3)

    def forward(self, init_shape, init_dir, action1, action2, arc_length_raw):
        """
        init_shape: (B, 3, n_elem)
        init_dir: (B, angle_size, n_elem)
        action1: (B, action_dim)
        action2: (B, action_dim)
        arc_length: (B,)
        """
        arc_length = arc_length_raw / 0.5 # normalize wrt total length

        # Process the inputs
        init_shape = self.position_processor(init_shape)
        init_dir = self.director_processor(init_dir)
        action1 = self.action_processor(action1)
        action2 = self.action_processor(action2)

        # Combine the inputs
        combined = torch.cat([init_shape, init_dir, action1, action2], dim=1)
        combined = self.combined_processor(combined)# + combined

        # State pipeline
        #pos = self.activation(self.pos_0(combined, arc_length))
        pos = self.activation(self.pos_1(combined, arc_length))
        pos = self.activation(self.pos_2(pos, arc_length))
        pos = self.pos_3(pos, arc_length)

        # Director pipeline
        #dir = self.activation(self.dir_0(combined, arc_length))
        dir = self.activation(self.dir_1(combined, arc_length))
        dir = self.activation(self.dir_2(dir, arc_length))
        dir = self.dir_3(dir, arc_length)

        #uu = self.activation(self.uu_0(combined, arc_length))
        uu = self.activation(self.uu_1(combined, arc_length))
        uu = self.activation(self.uu_2(uu, arc_length))
        uu = self.uu_3(uu, arc_length)
        uu_vec = uu[:,:3] # / torch.norm(uu[:,:3], dim=1, keepdim=True)
        uu_out = torch.cat([uu_vec, uu[:,-1].unsqueeze(1)], dim=1)
        
        return pos, dir, uu_out
    
class DloNf10(nn.Module):
    '''
    Credits to: https://github.com/utiasSTARS/bingham-rotation-learning
    '''
    def __init__(self, n_elem, angle_size, action_dim, width=300):
        super(DloNf10, self).__init__()

        state_dim = 3 * n_elem
        directors_dim = n_elem * angle_size
        activation = nn.Softplus()
        #activation = nn.GELU()
        #width = 256

        self.activation = activation
        self.angle_size = angle_size

        self.position_processor = nn.Sequential(
            nn.Flatten(),
            nn.Linear(state_dim, width),
            activation,
            nn.Linear(width, width),
            activation,
            nn.Linear(width, width),
            activation
        )
        self.director_processor = nn.Sequential(
            nn.Flatten(),
            nn.Linear(directors_dim, width),
            activation,
            nn.Linear(width, width),
            activation,
            nn.Linear(width, width),
            activation
        )
        self.action_processor = nn.Sequential(
            nn.Linear(action_dim, width),
            activation,
            nn.Linear(width, width),
            activation,
            nn.Linear(width, width),
            activation
        )
        self.combined_size = width * 4
        self.combined_processor = nn.Sequential(
            nn.Linear(self.combined_size, self.combined_size),
            activation,
            nn.Linear(self.combined_size, self.combined_size),
            activation,
            #nn.Linear(self.combined_size, self.combined_size),
            #activation
        )
        
        #self.pos_0 = FiLM_Linear(self.combined_size, width)
        self.pos_1 = FiLM_Linear(self.combined_size, width)
        self.pos_2 = FiLM_Linear(width, width)
        self.pos_3 = FiLM_Linear(width, 3)

        #self.dir_0 = FiLM_Linear(self.combined_size, width)
        self.dir_1 = FiLM_Linear(self.combined_size, width)
        self.dir_2 = FiLM_Linear(width, width)
        self.dir_3 = FiLM_Linear(width, 10)

        #self.uu_0 = FiLM_Linear(self.combined_size, width)
        self.uu_1 = FiLM_Linear(self.combined_size, width)
        self.uu_2 = FiLM_Linear(width, width)
        self.uu_3 = FiLM_Linear(width, 4)
    
    def convert_Avec_to_A(self, A_vec):
        """ Convert BxM tensor to BxNxN symmetric matrices """
        """ M = N*(N+1)/2"""
        if A_vec.dim() < 2:
            A_vec = A_vec.unsqueeze(dim=0)
        
        if A_vec.shape[1] == 10:
            A_dim = 4
        elif A_vec.shape[1] == 55:
            A_dim = 10
        else:
            raise ValueError("Arbitrary A_vec not yet implemented")

        idx = torch.triu_indices(A_dim,A_dim)
        A = A_vec.new_zeros((A_vec.shape[0],A_dim,A_dim))   
        A[:, idx[0], idx[1]] = A_vec
        A[:, idx[1], idx[0]] = A_vec
        return A#.squeeze()
    
    def A_vec_to_quat(self, A_vec):
        A = self.convert_Avec_to_A(A_vec)
        # _, evs = torch.symeig(A, eigenvectors=True) # og, deprecated
        _, evs = torch.linalg.eigh(A, UPLO='L')
        return evs[:,:,0]#.squeeze()

    def forward(self, init_shape, init_dir, action1, action2, arc_length_raw):
        """
        init_shape: (B, 3, n_elem)
        init_dir: (B, angle_size, n_elem)
        action1: (B, action_dim)
        action2: (B, action_dim)
        arc_length: (B,)
        """
        arc_length = arc_length_raw / 0.5 # normalize wrt total length

        # Process the inputs
        init_shape = self.position_processor(init_shape)
        init_dir = self.director_processor(init_dir)
        action1 = self.action_processor(action1)
        action2 = self.action_processor(action2)

        # Combine the inputs
        combined = torch.cat([init_shape, init_dir, action1, action2], dim=1)
        combined = self.combined_processor(combined)# + combined

        # State pipeline
        #pos = self.activation(self.pos_0(combined, arc_length))
        pos = self.activation(self.pos_1(combined, arc_length))
        pos = self.activation(self.pos_2(pos, arc_length))
        pos = self.pos_3(pos, arc_length)

        # Director pipeline
        #dir = self.activation(self.dir_0(combined, arc_length))
        dir = self.activation(self.dir_1(combined, arc_length))
        dir = self.activation(self.dir_2(dir, arc_length))
        dir = self.dir_3(dir, arc_length)
        dir = self.A_vec_to_quat(dir)

        #uu = self.activation(self.uu_0(combined, arc_length))
        uu = self.activation(self.uu_1(combined, arc_length))
        uu = self.activation(self.uu_2(uu, arc_length))
        uu = self.uu_3(uu, arc_length)
        uu_vec = uu[:,:3] # / torch.norm(uu[:,:3], dim=1, keepdim=True)
        uu_out = torch.cat([uu_vec, uu[:,-1].unsqueeze(1)], dim=1)
        
        return pos, dir, uu_out
    
class DloNf6(nn.Module):
    '''
    Credits to: https://github.com/utiasSTARS/bingham-rotation-learning
    '''
    def __init__(self, n_elem, angle_size, action_dim, width=300):
        super(DloNf6, self).__init__()

        state_dim = 3 * n_elem
        directors_dim = n_elem * angle_size
        activation = nn.Softplus()
        #activation = nn.GELU()
        #width = 256

        self.activation = activation
        self.angle_size = angle_size

        self.position_processor = nn.Sequential(
            nn.Flatten(),
            nn.Linear(state_dim, width),
            activation,
            nn.Linear(width, width),
            activation,
            nn.Linear(width, width),
            activation
        )
        self.director_processor = nn.Sequential(
            nn.Flatten(),
            nn.Linear(directors_dim, width),
            activation,
            nn.Linear(width, width),
            activation,
            nn.Linear(width, width),
            activation
        )
        self.action_processor = nn.Sequential(
            nn.Linear(action_dim, width),
            activation,
            nn.Linear(width, width),
            activation,
            nn.Linear(width, width),
            activation
        )
        self.combined_size = width * 4
        self.combined_processor = nn.Sequential(
            nn.Linear(self.combined_size, self.combined_size),
            activation,
            nn.Linear(self.combined_size, self.combined_size),
            activation,
            #nn.Linear(self.combined_size, self.combined_size),
            #activation
        )
        
        #self.pos_0 = FiLM_Linear(self.combined_size, width)
        self.pos_1 = FiLM_Linear(self.combined_size, width)
        self.pos_2 = FiLM_Linear(width, width)
        self.pos_3 = FiLM_Linear(width, 3)

        #self.dir_0 = FiLM_Linear(self.combined_size, width)
        self.dir_1 = FiLM_Linear(self.combined_size, width)
        self.dir_2 = FiLM_Linear(width, width)
        self.dir_3 = FiLM_Linear(width, 6)

        #self.uu_0 = FiLM_Linear(self.combined_size, width)
        self.uu_1 = FiLM_Linear(self.combined_size, width)
        self.uu_2 = FiLM_Linear(width, width)
        self.uu_3 = FiLM_Linear(width, 4)

    def forward(self, init_shape, init_dir, action1, action2, arc_length_raw):
        """
        init_shape: (B, 3, n_elem)
        init_dir: (B, angle_size, n_elem)
        action1: (B, action_dim)
        action2: (B, action_dim)
        arc_length: (B,)
        """
        arc_length = arc_length_raw / 0.5 # normalize wrt total length

        # Process the inputs
        init_shape = self.position_processor(init_shape)
        init_dir = self.director_processor(init_dir)
        action1 = self.action_processor(action1)
        action2 = self.action_processor(action2)

        # Combine the inputs
        combined = torch.cat([init_shape, init_dir, action1, action2], dim=1)
        combined = self.combined_processor(combined)# + combined

        # State pipeline
        #pos = self.activation(self.pos_0(combined, arc_length))
        pos = self.activation(self.pos_1(combined, arc_length))
        pos = self.activation(self.pos_2(pos, arc_length))
        pos = self.pos_3(pos, arc_length)

        # Director pipeline
        #dir = self.activation(self.dir_0(combined, arc_length))
        dir = self.activation(self.dir_1(combined, arc_length))
        dir = self.activation(self.dir_2(dir, arc_length))
        dir = self.dir_3(dir, arc_length)
        dir = sixD_to_rot(dir)

        #uu = self.activation(self.uu_0(combined, arc_length))
        uu = self.activation(self.uu_1(combined, arc_length))
        uu = self.activation(self.uu_2(uu, arc_length))
        uu = self.uu_3(uu, arc_length)
        uu_vec = uu[:,:3] # / torch.norm(uu[:,:3], dim=1, keepdim=True)
        uu_out = torch.cat([uu_vec, uu[:,-1].unsqueeze(1)], dim=1)
        
        return pos, dir, uu_out
    
    
if __name__ == "__main__":

    model = DloNf10(3, 4, 7)
    print(model)
