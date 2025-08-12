'''
Load model, predict on sim, test data and save the results.
'''

import torch
from model import DloNeuralField
from dataset import CosseratDataset_static
from dlo_elastica.dlo_model import DloModelParams
from torch.utils.data import DataLoader
import os
import numpy as np
import time


DATA_PATH = "data50_split/test"
FOLDER = "test_preds"

WEIGHTS = "weights50/fearless-durian-516.pth"

OOD = True
if OOD:
    DATA_PATH = "ood_act_data"
    FOLDER = "test_preds_ood"

ANGLE_SIZE = 4
N_ELEM = 50

if __name__ == "__main__":

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    #device = torch.device("cpu")
    print("device:", device)
    
    # dlo config
    LENGTH = 0.5
    REF_YOUNGS_MODULUS = 1e7
    REF_RADIUS = 0.006
    REF_DENSITY = 1000
    dlo_params = DloModelParams(
            dt=1e-2,
            n_elem=N_ELEM,
            length=LENGTH,
            radius=REF_RADIUS,
            density=REF_DENSITY,
            youngs_modulus=REF_YOUNGS_MODULUS,
            nu=1.0,
            action_velocity=0.1,
        )

    
    # test config
    config = {
        "n_data": None,
        "batch_size": 4096,
        "angle_size": ANGLE_SIZE,
        "n_elem": N_ELEM,
        "dlo_params": dlo_params,
        "device": device,
        "k_geodesic": 1.0,
    }

    test_dataset = CosseratDataset_static(DATA_PATH, n_data=None)
    test_loader = DataLoader(test_dataset, batch_size=51, shuffle=False, drop_last=False)
    test_dataset_len = len(test_loader.dataset)
    print("test dataset len:", test_dataset_len)

    model = DloNeuralField(n_elem=dlo_params.n_elem+1, angle_size=ANGLE_SIZE, action_dim = 7).to(device)
    #model = DloNf10(n_elem=dlo_params.n_elem+1, angle_size=ANGLE_SIZE, action_dim = 7).to(device)
    state = torch.load(WEIGHTS,  weights_only=True, map_location=device)
    model.load_state_dict(state["model_state_dict"])
    #model.load_state_dict(torch.load(WEIGHTS, weights_only=True, map_location=device))
    model.eval()
    data_criterion = torch.nn.MSELoss()

    test_loss = 0.0
    mse = 0.0
    geo = 0.0
    norm = 0.0

    target_pos_list = []
    target_dir_list = []
    pred_pos_list = []
    pred_dir_list = []
    mse_losses = []
    geo_losses = []

    times = []
    
    with torch.no_grad():
        for i,batch in enumerate(test_loader):
            init_shape = batch["init_shape"].to(device)
            init_directors = batch["init_directors"].to(device)
            action1 = batch["action1"].to(device)
            action2 = batch["action2"].to(device)
            arc = batch["arc"].reshape(-1,1).to(device)
            target_pos = batch["final_pos"].to(device)
            target_dir = batch["final_dir"].to(device)
            
            start = time.time()
            pos_pred, dir_pred, _ = model(init_shape, init_directors, action1, action2, arc)
            times.append(time.time()-start)
            
            target_pos_list.append(target_pos)
            target_dir_list.append(target_dir)
            pred_pos_list.append(pos_pred)
            pred_dir_list.append(dir_pred)

    target_pos = torch.cat(target_pos_list, dim=0)
    pred_pos = torch.cat(pred_pos_list, dim=0)
    target_dir = torch.cat(target_dir_list, dim=0)
    pred_dir = torch.cat(pred_dir_list, dim=0)
    print("target_pos shape: ", target_pos.shape)
    print("pred_pos shape: ", pred_pos.shape)

    # save the data
    name = os.path.basename(WEIGHTS).split(".")[0]
    folder = os.path.basename(DATA_PATH) if not OOD else "ood"
    print(f"{FOLDER}/{name}_{folder}.npz")
    np.savez(f"{FOLDER}/{name}_{folder}.npz", 
            target_pos=target_pos.cpu().numpy(), 
            pred_pos=pred_pos.cpu().numpy(), 
            target_dir=target_dir.cpu().numpy(), 
            pred_dir=pred_dir.cpu().numpy())

    times = np.array(times)
    print("mean time:", np.mean(times)) # 0.0005461743621557733

    