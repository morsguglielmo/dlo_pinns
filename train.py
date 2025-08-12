'''
same as train4 but with generated shapes
'''

import torch
from dlo_elastica.dlo_model import DloModelParams
import wandb
import os
import random
from itertools import zip_longest
from tqdm import tqdm
import numpy as np

from model import DloNeuralField, DloNf10
from ansatz import Ansatz
from dataset import CosseratDataset_static, CosseratDataset_physics, CosseratDataset_real
from torch.utils.data import DataLoader

from losses import vectorized_geodesic_error # quat_chordal_squared_loss
from losses import compute_physics_loss, compute_boundary_loss_pos_s0, compute_boundary_loss_quat_s0, compute_boundary_loss_quat_sL, compute_boundary_loss_pos_sL

from print_config import print_config

DATASET_FOLDER = "data50_split"  # pyelastica genereated dataset

GEN_DATA_FILE_TRAIN = "gen_shapes/train_4672.npz" # spline generated shapes
GEN_DATA_FILE_VAL = "gen_shapes/val_7631.npz" # spline generated shapes

REAL_DATA_FOLDER = "red_20250711_laptop_all_cleaned" # real data

WEIGHTS_FOLDER = "weights50"

WANDB_MODE = "online"
LOG_STEPS = True # if true, log train losses every optimization step. if false, every epoch

LOAD_MODEL = False
if LOAD_MODEL:
    WEIGHTS = "weights50/deft-frost-492.pth" # deft-frost-492   fearless-durian-516
else:
    WEIGHTS = None

ANGLE_SIZE = 4
N_ELEM = 50
RES = 0.005

# train config
CONFIG = {"branch": "static",
          "gen_shapes_train": GEN_DATA_FILE_TRAIN,
          "gen_shapes_val": GEN_DATA_FILE_VAL,
            "dataset": "dataset", # in case of different dataset
            "real_data": False, # if True, use real data from specified folder
            "real_data_folder": REAL_DATA_FOLDER,
            "model": "nf",
            "load_model": LOAD_MODEL,
            "freeze": True,
            "weights": WEIGHTS, # None for no weights
            "lr": 1e-3, 
            "n_epochs": 3000,
            "max_global_step": None,
            "lr_decay_epoch": 11000, # for step decay
            "gamma": 0.1, # for step decay
            "batch_size": 128, 
            "n_elem": N_ELEM, 
            "angle_size": ANGLE_SIZE, 
            "data_points": None, # None for all data 1'600'000. 163200 for 10% of training data
            "use_physics": True, # if True, use physics loss
            "use_boundary": False, # Set to false. 'no_label_boundary' will be used instead. Might be used in the future for a custom boundary dataset
            "physics_points": None, # None for the whole dataset.
            "learn_curv": True, # Wether to evaluate data loss on curvature or not
            "physics_loss_curv": True, # Wether to evaluate physics loss on curvature or not
            "clip_gradients": True,
            "gradient_clip_value": 1.0,
            "physics_smoothing": True, # if True, introduce physics loss gradually during training (for curriculum learning)
            "smoothing_mode": "logistic", # "ramp" or "logistic"
            "no_label_boundary": True, # if True, compute boundary loss on same data points as the physics loss.
            "curriculum_training": False, # if True, collocation 's' range increases during training. No improvement observed.
            "start_physics_epoch": 30,
            "physics_coll_s_multiplier": 1,
            "n_length_loss_samples": 16, # might be used in the future for  length loss (subset of batch size to evaluate length loss on)
            "n_length_loss_elem":100, # might be used in the future for  length loss (discretization resolution)
            "model_width": 300,

            "k_geodesic": 1e-2,
            "k_p_dot": 1e-1,  # -1
            "k_rot_dot": 1e-5, # -6
            "k_u_dot": 1e-4, # -4
            "k_boundary_pos": 1e1,
            "k_boundary_dir": 1e-1,
            "k_curvature": 1e-2,
            }


def create_loaders(config):
    # Load dataset
    if config["real_data"]:
        train_path = os.path.join(REAL_DATA_FOLDER, "train")
        val_path = os.path.join(REAL_DATA_FOLDER, "val")
    else:
        train_path = os.path.join(DATASET_FOLDER, "train")
        val_path = os.path.join(DATASET_FOLDER, "val")

    if config["data_points"] is not None: 
        train_data = int(config["data_points"])
    else:
        train_data = None

    # Always use all data for validation
    val_data=None
    print("-----------------------------------------------------------------------------------")
    #if config["data_points"]>0 or config["data_points"] is None:
    print("Loading train dataset")
    if config["real_data"]:
        train_dataset = CosseratDataset_real(train_path, n_data=None) # for labelled data
        train_loader = DataLoader(train_dataset, batch_size=config["batch_size"], shuffle=True, drop_last=True)
    else:
        train_dataset = CosseratDataset_static(train_path, n_data=train_data) # for labelled data
        train_loader = DataLoader(train_dataset, batch_size=config["batch_size"], shuffle=True, drop_last=True)
    #else:
    #    train_loader = []

    print("Loading val dataset")
    if config["real_data"]:
        val_dataset = CosseratDataset_real(val_path, n_data=None) # for labelled data
        val_loader = DataLoader(train_dataset, batch_size=config["batch_size"], shuffle=False, drop_last=True)
    else:
        val_dataset = CosseratDataset_static(val_path, n_data=val_data)
        val_loader = DataLoader(val_dataset, batch_size=config["batch_size"], shuffle=False, drop_last=True)
    print("-----------------------------------------------------------------------------------")

    print("loading test dataset")
    if config["real_data"]:
        test_path = os.path.join(REAL_DATA_FOLDER, "test")
        test_dataset = CosseratDataset_real(test_path, n_data=None)
        test_loader = DataLoader(test_dataset, batch_size=config["batch_size"], shuffle=False, drop_last=True)
    else:
        test_loader = []

    # physics data
    if config["use_physics"] or config["no_label_boundary"]:
        print("Loading physics dataset train")
        ph_path = GEN_DATA_FILE_TRAIN # dataset classes form dataset2.py use the same shapes as labelled dataset
        physics_dataset_train = CosseratDataset_physics(ph_path, n_data=config["physics_points"])
        print("len train physics dataset:", len(physics_dataset_train))
        n_batches = len(train_loader)
        print("n train batches:", n_batches)
        physics_batch_size = len(physics_dataset_train) // n_batches if n_batches>0 else config["batch_size"]//4
        print("physics batch size train:", physics_batch_size)
        physics_loader = DataLoader(physics_dataset_train, batch_size=physics_batch_size, shuffle=True, drop_last=True)
        print("len train physics loader:", len(physics_loader))
        print("-----------------------------------------------------------------------------------")
    else:
        physics_loader = []

    if config["use_physics"]:
        print("Loading physics dataset val")
        ph_path = GEN_DATA_FILE_VAL # dataset classes form dataset2.py use the same shapes as labelled dataset
        physics_dataset_val = CosseratDataset_physics(ph_path, n_data=config["physics_points"])
        print("len val physics dataset:", len(physics_dataset_val))
        n_batches = len(val_loader)
        print("n val batches:", n_batches)
        physics_batch_size_val = len(physics_dataset_val) // n_batches # same number of batches as train
        print("physics batch size val:", physics_batch_size_val)
        physics_loader_val = DataLoader(physics_dataset_val, batch_size=config["batch_size"]//4, shuffle=True, drop_last=True)
        print("len val physics loader:", len(physics_loader_val))
        print("-----------------------------------------------------------------------------------")
    else:
        physics_loader_val = []
        
    # boundary_loader is null. Might be used in the future for a custom boundary dataset
    boundary_loader = []

    return train_loader, val_loader, physics_loader, physics_loader_val, boundary_loader, test_loader

def get_length_loss_data(config, 
                         init_shape_physics, 
                         init_directors_physics, 
                         action1_physics,
                         action2_physics, 
                         delta, 
                         device):
    actual_length_loss_samples = min(config["n_length_loss_samples"], init_shape_physics.shape[0])
    arcs_ = torch.linspace(start=delta, end=1-delta, steps=config["n_length_loss_elem"], device=device).reshape(-1,1).repeat(actual_length_loss_samples, 1)
    init_shape_ = torch.repeat_interleave(init_shape_physics[:actual_length_loss_samples,:,:], dim=0, repeats=config["n_length_loss_elem"])
    init_directors_ = torch.repeat_interleave(init_directors_physics[:actual_length_loss_samples,:,:], dim=0, repeats=config["n_length_loss_elem"])
    action1_ = torch.repeat_interleave(action1_physics[:actual_length_loss_samples,:], dim=0, repeats=config["n_length_loss_elem"])
    action2_ = torch.repeat_interleave(action2_physics[:actual_length_loss_samples,:], dim=0, repeats=config["n_length_loss_elem"])

    return init_shape_, init_directors_, action1_, action2_, arcs_, actual_length_loss_samples

def boundary_losses(model,
                    batch_physics,
                    config,
                    dlo_params,
                    device,
                    data_criterion):
    batch_physics_len = batch_physics["init_shape"].shape[0]
    init_shape_physics = batch_physics["init_shape"].to(device)
    init_directors_physics = batch_physics["init_directors"].to(device)
    action1_physics = batch_physics["action1"].to(device)
    action2_physics = batch_physics["action2"].to(device)
    
    # Option 1: Compute boundary directly from the input (no ground truth)
    if True:
        arc_physics0 = torch.tensor(0.0, device=device).reshape(-1,1).repeat(batch_physics_len, 1) # no need for requires grad
        arc_physics1 = torch.tensor(1.0, device=device).reshape(-1,1).repeat(batch_physics_len, 1) * dlo_params.length # no need for requires grad

        shape_pred_boundary_s0, directors_pred_boundary_s0, _ = model(init_shape_physics, init_directors_physics, action1_physics, action2_physics, arc_physics0)
        shape_pred_boundary_sL, directors_pred_boundary_sL, _ = model(init_shape_physics, init_directors_physics, action1_physics, action2_physics, arc_physics1)

        shape_boundary_loss_0 = compute_boundary_loss_pos_s0(shape_pred_boundary_s0, init_shape_physics, action1_physics)
        shape_boundary_loss_L = compute_boundary_loss_pos_sL(shape_pred_boundary_sL, init_shape_physics, action2_physics)
        directors_boundary_loss_0 = compute_boundary_loss_quat_s0(directors_pred_boundary_s0, init_directors_physics, action1_physics)
        directors_boundary_loss_L = compute_boundary_loss_quat_sL(directors_pred_boundary_sL, init_directors_physics, action2_physics)

        boundary_pos_loss = (shape_boundary_loss_0 + shape_boundary_loss_L) * config["k_boundary_pos"]
        boundary_dir_loss = (directors_boundary_loss_0 + directors_boundary_loss_L) * config["k_boundary_dir"]
        boundary_curv_loss = torch.tensor(0.0, device=device)
        
    # Option 2: Compute boundary from the ground truth
    else:
        target_pos = batch_physics["final_pos"].to(device)
        target_dir = batch_physics["final_dir"].to(device)
        target_curv = batch_physics["curvature"].to(device)
        arcs = batch_physics["arc"].reshape(-1,1).to(device)

        shape_pred_boundary, directors_pred_boundary, curvature_pred_boundary = model(init_shape_physics, init_directors_physics, action1_physics, action2_physics, arcs)

        boundary_pos_loss = data_criterion(shape_pred_boundary, target_pos)
        boundary_dir_loss = vectorized_geodesic_error(directors_pred_boundary, target_dir) * config["k_geodesic"]
        if LEARN_CURVATURE:
            boundary_curv_loss = data_criterion(curvature_pred_boundary, target_curv) * config["k_curvature"]
        else:
            boundary_curv_loss = torch.tensor(0.0, device=device)

    return boundary_pos_loss, boundary_dir_loss, boundary_curv_loss


def data_losses(model,
                batch,
                config,
                device,
                data_criterion,
                learn_curvature,
                mean_norm = False):
    
    init_shape = batch["init_shape"].to(device)
    init_directors = batch["init_directors"].to(device)
    action1 = batch["action1"].to(device)
    action2 = batch["action2"].to(device)
    arc = batch["arc"].reshape(-1,1).to(device)
    target_pos = batch["final_pos"].to(device)
    target_dir = batch["final_dir"].to(device)
    traget_curv = batch["curvature"].to(device)

    pos_pred, dir_pred, uu = model(init_shape, init_directors, action1, action2, arc)

    # DATA LOSS
    if mean_norm:
        errors = torch.norm(pos_pred - target_pos, dim=1)  # Shape: (b,)
        shape_batch_loss = errors.mean()
    else:
        shape_batch_loss = data_criterion(pos_pred, target_pos)

    dir_batch_loss = vectorized_geodesic_error(dir_pred, target_dir) * config["k_geodesic"]
    #dir_batch_loss = quat_chordal_squared_loss(dir_pred, target_dir) * config["k_geodesic"]
    if learn_curvature:
        curvature_batch_loss = data_criterion(uu, traget_curv) * config["k_curvature"]
    else:
        curvature_batch_loss = torch.tensor(0.0, device=device)

    return shape_batch_loss, dir_batch_loss, curvature_batch_loss

def physics_losses(model,
                    batch_physics,
                    dlo_params,
                    config,
                    device,
                    final_arc,
                    end1,
                    end2):
    
    n_steps = int(((final_arc - end1) // RES) * config["physics_coll_s_multiplier"])
    batch_physics_len = batch_physics["init_shape"].shape[0]
    init_shape_physics = batch_physics["init_shape"].to(device).repeat_interleave(n_steps, dim=0)
    init_directors_physics = batch_physics["init_directors"].to(device).repeat_interleave(n_steps, dim=0)
    action1_physics = batch_physics["action1"].to(device).repeat_interleave(n_steps, dim=0)
    action2_physics = batch_physics["action2"].to(device).repeat_interleave(n_steps, dim=0)
    #arc_physics = torch.linspace(start=end1, end=final_arc, steps=n_steps, device=device).reshape(-1,1).repeat(batch_physics_len, 1)
    arc_physics = torch.rand(n_steps, device=device).reshape(-1,1).repeat(batch_physics_len, 1) * final_arc
    arc_physics.requires_grad = True

    inputs = [init_shape_physics, init_directors_physics, action1_physics, action2_physics, arc_physics]
    p_dot_loss, rot_dot_loss, u_dot_loss = compute_physics_loss(inputs, model, dlo_params=dlo_params, learn_curvature=config["physics_loss_curv"])
    
    length_loss = torch.tensor(0.0, device=device) 

    return p_dot_loss, rot_dot_loss, u_dot_loss, length_loss

def val(model, 
        val_loader, 
        physics_loader, 
        device, 
        data_criterion, 
        config, 
        global_step, 
        dlo_params, 
        use_physics,
        k_phy_smoothing,
        end1,
        end2,
        log = True):
    
    val_loss = 0.0
    mse = 0.0
    geo = 0.0
    p_dot_val = 0.0
    rot_dot_val = 0.0
    u_dot_val = 0.0
    curv = 0.0
    boundary_pos = 0.0
    boundary_dir = 0.0
    model.eval()
    for batch in val_loader:
        (
            shape_batch_loss, 
            dir_batch_loss, 
            curvature_batch_loss
        ) = data_losses(
            model, 
            batch, 
            config, 
            device, 
            data_criterion,
            True,  # learn curvature
            False
        )
        mse += shape_batch_loss.item()
        
        curv += curvature_batch_loss.item()
        '''
        if config["real_data"]:
            batch_loss = shape_batch_loss + dir_batch_loss*0.1
            geo += dir_batch_loss.item()*0.1
        else:
            batch_loss = shape_batch_loss + dir_batch_loss
            geo += dir_batch_loss.item()
        '''
        batch_loss = shape_batch_loss + dir_batch_loss
        geo += dir_batch_loss.item()
        val_loss += batch_loss.item()

    for batch_physics in physics_loader:
        (
            boundary_pos_loss, 
            boundary_dir_loss, 
            _
        ) = boundary_losses(
            model, 
            batch_physics, 
            config, 
            dlo_params, 
            device, 
            data_criterion
        )
        boundary_pos += boundary_pos_loss.item()
        boundary_dir += boundary_dir_loss.item()

    if use_physics:
        for batch_physics in physics_loader:
            final_arc = end2
            (
                p_dot_loss, 
                rot_dot_loss, 
                u_dot_loss,
                _
            ) = physics_losses(
                model, 
                batch_physics, 
                dlo_params, 
                config, 
                device, 
                final_arc, 
                end1, 
                end2
            )
            p_dot_val += p_dot_loss.item() * config["k_p_dot"] * k_phy_smoothing
            rot_dot_val += rot_dot_loss.item() * config["k_rot_dot"] * k_phy_smoothing
            u_dot_val += u_dot_loss.item() * config["k_u_dot"] * k_phy_smoothing

    if False:
        for batch, batch_physics in tqdm(zip_longest(val_loader, physics_loader), total = max(len(physics_loader),len(val_loader))):
            model.eval()
            if batch is not None:
                shape_batch_loss, dir_batch_loss, curvature_batch_loss = data_losses(model, batch, config, device, data_criterion)
                mse += shape_batch_loss.item()
                geo += dir_batch_loss.item()
                curv += curvature_batch_loss.item()
                batch_loss = shape_batch_loss + dir_batch_loss
                val_loss += batch_loss.item()
            else:
                shape_batch_loss = torch.tensor(0.0, device=device)
                dir_batch_loss = torch.tensor(0.0, device=device)
                curvature_batch_loss = torch.tensor(0.0, device=device)
            if use_physics:
                final_arc = end2
                _physics_loss, _ = physics_losses(model, batch_physics, dlo_params, config, device, final_arc, end1, end2)
                physics_loss = _physics_loss * config["k_physics"] * k_phy_smoothing
                physics_val += physics_loss.item()
            else:
                physics_loss = torch.tensor(0.0, device=device)

    
    if len(val_loader) > 0:
        val_loss /= len(val_loader)
        mse /= len(val_loader)
        geo /= len(val_loader)
        curv /= len(val_loader)
    if len(physics_loader) > 0:
        p_dot_val /= len(physics_loader)
        rot_dot_val /= len(physics_loader)
        u_dot_val /= len(physics_loader)
        boundary_pos /= len(physics_loader)
        boundary_dir /= len(physics_loader)
    if log:        
        print("[VAL] step: {}, mse: {}, geo: {}, curv: {}".format(global_step, mse, geo, curv))
        print("[VAL] boundary pos: {}, boundary dir: {}".format(boundary_pos, boundary_dir))
        print("[VAL] p_dot: {}, rot_dot: {}, u_dot: {}".format(p_dot_val, rot_dot_val, u_dot_val))

        wandb.log(
            {
                "mse_val": mse,
                "geo_val": geo,
                "mse+geo_val": val_loss,
                "p_dot_val": p_dot_val,
                "rot_dot_val": rot_dot_val,
                "u_dot_val": u_dot_val,
                "curvature_loss_val": curv,
                "boundary_pos_val": boundary_pos,
                "boundary_dir_val": boundary_dir,
            },
            step=global_step,
        )
    else:
        print("[TEST] mse: {}, geo: {}, curv: {}".format(mse, geo, curv))


    return val_loss


def train(model, 
          optimizer,
          scheduler, 
          train_loader, 
          val_loader,
          boundary_loader,
          physics_loader, 
          val_physics_loader,
          data_criterion, 
          config, 
          dlo_params, 
          use_physics,
          device,
          test_loader
          ):
    
    wandb.init(config=config, project="NF", mode=WANDB_MODE)
    val_min_loss = 1e9
    global_step = 0
    physics_flag = False
    data_loss_curv = config["learn_curv"]
    print("config:")
    print_config(config)

    # L = [end1, end2] for physics loss
    delta = dlo_params.length/(2*dlo_params.n_elem)
    end1 = delta
    end2 = dlo_params.length - delta
    end1 = 0
    end2 = dlo_params.length
    stop_curr_ramp_flag = False
    phy_cnt = 0
    for epoch in range(config["n_epochs"]):
        last_lr = scheduler.get_last_lr()[0]
        # early stopping
        if last_lr<4e-5:
            print("lr: {} - Stopping training".format(last_lr))
            break
        print("Current epoch: {}, lr: {}, num_bad_epochs: {}".format(epoch, last_lr, scheduler.num_bad_epochs))
        train_loss = 0.0
        mse = 0.0
        geo = 0.0
        curv = 0.0
        p_dot = 0.0
        rot_dot = 0.0
        u_dot = 0.0
        boundary_pos = 0.0
        boundary_dir = 0.0
        boundary_curv = 0.0
        tot_length = 0.0

        max_len_loaders = max(len(train_loader), len(physics_loader), len(boundary_loader))

        # compute a smoothing factor for physics losses
        if config["physics_smoothing"]:
            if config["smoothing_mode"]=="ramp":
                # compute smoothing factor for introducin physics
                if ((epoch > config["start_physics_epoch"]-1) and (epoch < config["start_physics_epoch"]+10)) :
                    k_phy_smoothing = (epoch - config["start_physics_epoch"] + 1) / 10
                else:
                    k_phy_smoothing = 1.0
            else:
                k_phy_smoothing = 1 / (np.exp(-epoch+config["start_physics_epoch"]) +1)
        else:
            k_phy_smoothing = 1.0
        print("k pshysics smoothing", k_phy_smoothing)

        if config["smoothing_mode"]=="logistic":
            start_physics_epoch = config["start_physics_epoch"] - 5
        else:
            start_physics_epoch = config["start_physics_epoch"]

        model.train()
        for batch, batch_physics, batch_boundary in tqdm(zip_longest(train_loader, physics_loader, boundary_loader), total=max_len_loaders):
            
            # zero the gradients
            optimizer.zero_grad()

            # data loss, to compute always if batch is available
            if batch is not None:
                (
                    shape_batch_loss, 
                    dir_batch_loss, 
                    curvature_batch_loss
                ) = data_losses(
                    model, 
                    batch, 
                    config, 
                    device, 
                    data_criterion,
                    data_loss_curv
                )
                mse += shape_batch_loss.item()
                geo += dir_batch_loss.item()
                curv += curvature_batch_loss.item()
                data_loss = shape_batch_loss + dir_batch_loss
            else:
                #continue # skip if batch is None, since physics might be 0 too, an error will be raised
                shape_batch_loss = torch.tensor(0.0, device=device)
                dir_batch_loss = torch.tensor(0.0, device=device)
                curvature_batch_loss = torch.tensor(0.0, device=device)
                data_loss = shape_batch_loss + dir_batch_loss

            # boundary, to compute always if batch is available
            #if batch_boundary is not None:
            #if batch_physics is not None and use_physics:
            if batch_physics is not None:
                (
                    boundary_pos_loss, 
                    boundary_dir_loss, 
                    boundary_curv_loss
                ) = boundary_losses(
                    model, 
                    batch_physics, 
                    config, 
                    dlo_params, 
                    device, 
                    data_criterion
                )
                boundary_pos += boundary_pos_loss.item()
                boundary_dir += boundary_dir_loss.item()
                boundary_curv += boundary_curv_loss.item()
            else:
                boundary_pos_loss = torch.tensor(0.0, device=device)
                boundary_dir_loss = torch.tensor(0.0, device=device)
                boundary_curv_loss = torch.tensor(0.0, device=device)

            # physics loss, to compute only if epoch > start_physics_epoch
            if use_physics and batch_physics is not None and epoch>=start_physics_epoch:
                if not config["curriculum_training"] or stop_curr_ramp_flag:
                    final_arc = end2
                else:
                    final_arc = end1 + RES + RES * (epoch - start_physics_epoch) # 0.5 is the length of the arc, 0.5/0.005 = 100 steps
                    if final_arc>end2:
                        final_arc = end2
                        stop_curr_ramp_flag = True

                physics_flag = True
                
                (
                    _p_dot_loss, 
                    _rot_dot_loss, 
                    _u_dot_loss, 
                    length_loss
                ) = physics_losses(
                    model, 
                    batch_physics, 
                    dlo_params, 
                    config, 
                    device, 
                    final_arc, 
                    end1, 
                    end2
                )

                p_dot_loss = _p_dot_loss * config["k_p_dot"] * k_phy_smoothing
                rot_dot_loss = _rot_dot_loss * config["k_rot_dot"] * k_phy_smoothing
                u_dot_loss = _u_dot_loss * config["k_u_dot"] * k_phy_smoothing

                p_dot += p_dot_loss.item()
                rot_dot += rot_dot_loss.item()
                u_dot += u_dot_loss.item()
 
                # length loss, now always 0, keeping it for the future
                tot_length += length_loss.item()

            else:
                p_dot_loss = torch.tensor(0.0, device=device)
                rot_dot_loss = torch.tensor(0.0, device=device)
                u_dot_loss = torch.tensor(0.0, device=device)
                length_loss = torch.tensor(0.0, device=device)

            
            batch_loss = (
                # loss wrt labelled data
                shape_batch_loss + dir_batch_loss + curvature_batch_loss + 
                # labelled data loss for s=0 and s=L
                boundary_pos_loss + boundary_dir_loss + boundary_curv_loss + 
                # total length loss
                length_loss +
                # diff equation loss
                p_dot_loss + rot_dot_loss + u_dot_loss
            )

            batch_loss.backward()
            if config["clip_gradients"]:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=config["gradient_clip_value"])
            optimizer.step()
            train_loss += batch_loss.item()

            if LOG_STEPS: # and (global_step % (len(train_loader)//50) ==0):
                wandb.log(
                    {
                        "mse_train": shape_batch_loss.item(),
                        "geo_train": dir_batch_loss.item(),
                        "mse+geo_train": data_loss.item(),
                        "p_dot_loss_train": p_dot_loss.item(),
                        "rot_dot_loss_train": rot_dot_loss.item(),
                        "u_dot_loss_train": u_dot_loss.item(),
                        "boundary_pos_train": boundary_pos_loss.item(),
                        "boundary_dir_loss_train": boundary_dir_loss.item(),
                        "length_loss_train": length_loss.item(),
                        "curvature_loss_train": curvature_batch_loss.item(),
                    },
                    step=global_step,
                )
            global_step += 1
            if config["max_global_step"] is not None:
                if global_step == config["max_global_step"]:
                    print("Training finished for model {}. Report:".format(wandb.run.name))
                    print("config:")
                    print_config(config)
                    wandb.finish()
                    return

        if len(train_loader) > 0:
            train_loss /= len(train_loader)
            mse /= len(train_loader)
            geo /= len(train_loader)
            curv /= len(train_loader)
        if len(physics_loader) > 0:
            boundary_pos /= len(physics_loader)
            boundary_dir /= len(physics_loader)
            boundary_curv /= len(physics_loader)
            p_dot /= len(physics_loader)
            rot_dot /= len(physics_loader)
            u_dot /= len(physics_loader)
            tot_length /= len(physics_loader)

        print("[TRAIN] mse: {}, geo: {}, curv: {}, b_pos: {}, b_dir: {}".format(mse, geo, curv, boundary_pos, boundary_dir))
        print("[TRAIN] p_dot: {}, rot_dot: {}, u_dot: {}, length: {}".format(p_dot, rot_dot, u_dot, tot_length))



        # Validation
        val_loss = val(model, 
                       val_loader, 
                       val_physics_loader, 
                       device, 
                       data_criterion, 
                       config, 
                       global_step, 
                       dlo_params, 
                       physics_flag, 
                       k_phy_smoothing,
                       end1,
                       end2,
                       log = True)
        
        # Validation
        test_loss = val(model, 
                       test_loader, 
                       [], 
                       device, 
                       data_criterion, 
                       config, 
                       global_step, 
                       dlo_params, 
                       False, 
                       k_phy_smoothing,
                       end1,
                       end2,
                       log = False)
        
        if epoch>start_physics_epoch+10:
            scheduler.step(val_loss) # for reducing on plateau

        if val_loss < val_min_loss:
            val_min_loss = val_loss

            state = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
            }

            #name = "nf"+"_{}".format(config["lr"]) + "_{}".format(config["batch_size"]) + "_{}".format(config["data_points"])
            name = wandb.run.name
            torch.save(state, os.path.join(WEIGHTS_FOLDER, f"{name}.pth"))
        


    print("Training finished for model {}. Report:".format(wandb.run.name))
    print("config:")
    print_config(config)
    wandb.finish()


if __name__ == "__main__":

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    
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

    # train config
    config = CONFIG

    (
        train_loader,
        val_loader,
        physics_loader,
        physics_loader_val,
        boundary_loader,
        test_loader
    ) = create_loaders(
        config
    )

    if config["model"] == "nf":
        model = DloNeuralField(n_elem=dlo_params.n_elem+1, angle_size=ANGLE_SIZE, action_dim = 7, width = config["model_width"]).to(device)
    elif config["model"] == "ansatz":
        #delta = dlo_params.length/(2*dlo_params.n_elem)
        #end1 = delta
        #end2 = dlo_params.length - delta
        end1 = 0
        end2 = dlo_params.length
        model = Ansatz(n_elem=dlo_params.n_elem+1, angle_size=ANGLE_SIZE, action_dim = 7, end1=end1, end2=end2).to(device)
        config["use_boundary"] = False # using ansatz, boundaries are satisfied by construction
    elif config["model"] == "nf10":
        model = DloNf10(n_elem=dlo_params.n_elem+1, angle_size=ANGLE_SIZE, action_dim = 7, width = config["model_width"]).to(device)
    else:
        raise ValueError("Model not implemented")
    
    if LOAD_MODEL:
        state = torch.load(WEIGHTS, weights_only=True)
        model.load_state_dict(state["model_state_dict"])
        print("loaded ", WEIGHTS)
        if config["freeze"]:
            # freeze
            for param in model.parameters():
                param.requires_grad = False
            # Unfreeze FiLM layers
            for name, param in model.named_parameters():
                if "pos_" in name or "dir_" in name or "uu_" in name:
                    param.requires_grad = True

    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"])
    #scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=config["lr_decay_epoch"], gamma=config["gamma"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', threshold=1e-2, factor=0.5, patience=5)
    data_criterion = torch.nn.MSELoss()
    train(
        model, 
        optimizer,
        scheduler,
        train_loader, 
        val_loader,
        boundary_loader,
        physics_loader, 
        physics_loader_val,
        data_criterion, 
        config, 
        dlo_params, 
        config["use_physics"],
        device,
        test_loader
    )

    print("Training finished.")