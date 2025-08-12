import numpy as np
import torch

from dlo_elastica.dlo_model import DloModelParams

pi = np.pi

class DloConstants:
    def __init__(self, dlo_params: DloModelParams, device: torch.device = torch.device("cpu")):
        self.dlo_params = dlo_params
        self.device = device

    def get_Kse(self):
        cross_sectional_area = pi * self.dlo_params.radius**2
        alpha_c = 4/3
        shear_modulus = self.dlo_params.youngs_modulus / (2 * (1 + self.dlo_params.poission_ratio))
        SS = np.eye(3)
        SS[0, 0] = alpha_c * shear_modulus * cross_sectional_area
        SS[1, 1] = SS[0, 0]
        SS[2, 2] = self.dlo_params.youngs_modulus * cross_sectional_area

        return torch.tensor(SS, device=self.device)
    
    def get_Kbt(self):
        shear_modulus = self.dlo_params.youngs_modulus / (2 * (1 + self.dlo_params.poission_ratio))
        I1 = pi * self.dlo_params.radius**4 / 4 # area moment of inertia
        I2 = I1
        I3 = pi * self.dlo_params.radius**4 / 2
        BB = np.zeros((3, 3), dtype=np.float32)
        BB[0, 0] = self.dlo_params.youngs_modulus * I1
        BB[1, 1] = self.dlo_params.youngs_modulus * I2
        BB[2, 2] = shear_modulus * I3

        return torch.tensor(BB, device=self.device)
    
