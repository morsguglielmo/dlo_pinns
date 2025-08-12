import numpy as np
import os
import pickle
import argparse
from tqdm import tqdm
import time

from dlo_elastica.dlo_model import DloModel, DloModelParams
from dlo_elastica.action import Action
from dlo_elastica.plot import plot_interactive_3d

from pipy.tf import Frame, Rotation, Vector
from dlo_elastica.action import interpolate_waypoints, convert_action_to_local_frame, Action
import matplotlib.pyplot as plt
from dlo_elastica.plot import plot_frame
from pipy.utils import rpy_to_rot

RANDOM_RESET = 0
N_ELEM = 50
PARAM_RANGE = False # CHECK LINE 326, RADIUS_REF MIGHT BE FIXED
OOD = False

class DloDatasetBuilder:

    def __init__(self, length, n_elem=N_ELEM, radius=0.006, density=1000):
        self.length = length
        self.radius = radius
        self.density = density
        self.n_elem = n_elem
        self.dt = 1e-5
        # print(f"Length: {length:.4f}, Radius: {radius:.4f}, Density: {density}")

        self.last_position = np.zeros((3, n_elem + 1))
        self.last_position[0] = np.linspace(0, length, n_elem + 1)

        self.last_directors = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
        self.last_directors = np.tile(self.last_directors[:, :, np.newaxis], (1, n_elem))

    def set_init_position_directors(self, position, directors):
        self.last_position = position
        self.last_directors = directors

    def run_multi(self, action0, action1, youngs_modulus, aux_data=False, plot=False):

        dlo_params = DloModelParams(
            dt=self.dt,
            n_elem=self.n_elem,
            length=self.length,
            radius=self.radius,
            density=self.density,
            youngs_modulus=youngs_modulus,
            nu=1.0,
            action_velocity=0.1, # 0.1
        )
        # print(f"Running simulation with E: {youngs_modulus:.2E}")

        dlo = DloModel(dlo_params, position=self.last_position, directors=self.last_directors)
        if aux_data:
            dlo.build_model(gravity=True, damping=True, plane=False, fix_ends=True)
        else:
            dlo.build_model(action_multi_move=[action0, action1], gravity=True, damping=True, plane=False)

        dict_out = dlo.run_simulation(progress_bar=False)
        callback_data = dlo.get_callback_data()

        self.last_position = dict_out["final_shape"]
        self.last_directors = dict_out["final_directors"]

        if plot:
            _time = np.linspace(0, 1, len(callback_data["position"]))
            plot_interactive_3d(callback_data["position"], _time)

        return dict_out, callback_data


def sample_random_multi_action(num_nodes, linear_lim=0.1, angular_lim=np.pi / 4):
    for _ in range(100):
        action1, action2 = sample_random_actions(num_nodes, linear_lim, angular_lim)
        if action1 is not None and action2 is not None:
            return action1, action2
    else:
        return None, None


def random_value(low, high):
    return np.random.uniform(low, high)


def sample_random_actions(num_nodes, linear_lim=0.1, angular_lim=np.pi / 4):

    # sample random actions within the limits on the local frame
    action1 = Action(
        idx=0,
        x=random_value(-linear_lim, linear_lim),
        y=random_value(-linear_lim, linear_lim),
        z=random_value(-linear_lim, linear_lim),
        roll=random_value(-angular_lim, angular_lim),
        pitch=random_value(-angular_lim / 2, angular_lim / 2),
        yaw=0.0,
    )
    action2 = Action(
        idx=num_nodes - 1,
        x=random_value(-linear_lim, linear_lim),
        y=random_value(-linear_lim, linear_lim),
        z=random_value(-linear_lim, linear_lim),
        roll=random_value(-angular_lim, angular_lim),
        pitch=random_value(-angular_lim / 2, angular_lim / 2),
        yaw=0.0,
    )

    return action1, action2


def compute_reset_configuration(l, youngs_modulus=1e7, n_elem=N_ELEM, radius=0.006, density=1000):
    builder = DloDatasetBuilder(l, n_elem=n_elem, radius=radius, density=density)
    feasible_reset_config = False
    while(not feasible_reset_config):
        random_z = np.random.uniform(l / 10, l / 4) # l / 10, l / 4
        if 1:
            random_roll1 = np.random.uniform(np.pi / 8, np.pi / 4) # np.pi / 8, np.pi / 2
            random_roll2 = np.random.uniform(np.pi / 8, np.pi / 4) # np.pi / 8, np.pi / 2
            random_pitch1 = np.random.uniform(-np.pi / 8, np.pi / 8)
            random_pitch2 = np.random.uniform(-np.pi / 8, np.pi / 8)
        else:
            random_roll1 = 0.0
            random_roll2 = 0.0
            random_pitch1 = 0.0
            random_pitch2 = 0.0

        lim = 0.05 # 0.05
        random_x1 = np.random.uniform(-lim, lim)
        random_y1 = np.random.uniform(-lim, lim)
        random_x2 = np.random.uniform(-lim, lim)
        random_y2 = np.random.uniform(-lim, lim)

        candidate_dist = np.sqrt((random_x2+l-random_x1)**2 + (random_y2-random_y1)**2 + (2*random_z)**2)
        feasible_reset_config = candidate_dist < l
        print("feas reset", feasible_reset_config)

    action1 = Action(
        idx=0,
        x=random_x1,
        y=random_y1,
        z=random_z,
        roll=random_roll1,
        pitch=random_pitch1,
        yaw=0.0,
    )
    action2 = Action(
        idx=n_elem - 1,
        x=random_x2,
        y=random_y2,
        z=-random_z,
        roll=-random_roll2,
        pitch=random_pitch2,
        yaw=0.0,
    )
    dict_out, _ = builder.run_multi(action1, action2, youngs_modulus, plot=False)

    dict_out, _ = builder.run_multi(action1, action2, youngs_modulus, plot=False, aux_data=True)

    return dict_out["final_shape"], dict_out["final_directors"]


def compute_waypoints_trajectory(positions, directors, num_steps=10, plot=False):

    lin_disp = 0.05 # 0.05
    ang_disp = np.pi / 4 # np.pi / 4

    # define target poses
    vec_1 = Vector(positions[0, 0], positions[1, 0], positions[2, 0])
    vec_2 = Vector(positions[0, -1], positions[1, -1], positions[2, -1])

    rot_1 = Rotation(directors[:, :, 0].T)
    rot_2 = Rotation(directors[:, :, -1].T)

    frame_1 = Frame(rot_1, vec_1)
    frame_2 = Frame(rot_2, vec_2)

    init_dist = np.linalg.norm(frame_2.p.to_numpy() - frame_1.p.to_numpy())
    if np.isnan(init_dist):
        raise Exception("Nan init")
    else:
        print("init dist", init_dist)

    feasible_actions = False
    cnt=0
    while(not feasible_actions):
        if not OOD:
            disp_1 = Vector(
                np.random.uniform(-lin_disp, lin_disp),
                np.random.uniform(-lin_disp, lin_disp),
                np.random.uniform(-lin_disp, lin_disp),
            )
            disp_2 = Vector(
                np.random.uniform(-lin_disp, lin_disp),
                np.random.uniform(-lin_disp, lin_disp),
                np.random.uniform(-lin_disp, lin_disp),
            )
        else:
            delta = 0.015
            if np.random.rand() > 0.5:
                disp_1 = Vector(
                    np.random.uniform(lin_disp, delta+lin_disp),
                    np.random.uniform(lin_disp, delta+lin_disp),
                    np.random.uniform(lin_disp, delta+lin_disp),
                )
                disp_2 = Vector(
                    np.random.uniform(lin_disp, delta+lin_disp),
                    np.random.uniform(lin_disp, delta+lin_disp),
                    np.random.uniform(lin_disp, delta+lin_disp),
                )
            else:
                disp_1 = Vector(
                    np.random.uniform(-delta-lin_disp, -lin_disp),
                    np.random.uniform(-delta-lin_disp, -lin_disp),
                    np.random.uniform(-delta-lin_disp, -lin_disp),
                )
                disp_2 = Vector(
                    np.random.uniform(-delta-lin_disp, -lin_disp),
                    np.random.uniform(-delta-lin_disp, -lin_disp),
                    np.random.uniform(-delta-lin_disp, -lin_disp),
                )

        roll_1 = np.random.uniform(-ang_disp, ang_disp)
        roll_2 = np.random.uniform(-ang_disp, ang_disp)
        pitch_1 = np.random.uniform(-ang_disp, ang_disp)
        pitch_2 = np.random.uniform(-ang_disp, ang_disp)

        rot_1 = Rotation()
        rot_2 = Rotation()
        if 1:
            rot_1.do_rotX(roll_1)
            rot_1.do_rotY(pitch_1)
            rot_2.do_rotX(roll_2)
            rot_2.do_rotY(pitch_2)

        target_1 = frame_1 * Frame(rot_1, disp_1)
        target_2 = frame_2 * Frame(rot_2, disp_2)

        target_dist = np.linalg.norm(target_2.p.to_numpy() - target_1.p.to_numpy())
        feasible_actions = target_dist < 0.5
        if not feasible_actions:
            print("discarded actions")
            cnt += 1
            if cnt > 10:
                raise Exception("Cannot find feasible actions")

    # returning actions for ease of dataset generation
    action1 = np.concatenate([Frame(rot_1, disp_1).p.to_numpy(), Frame(rot_1, disp_1).M.get_rpy()])
    action2 = np.concatenate([Frame(rot_2, disp_2).p.to_numpy(), Frame(rot_2, disp_2).M.get_rpy()])

    target_pose1 = np.concatenate([target_1.p.to_numpy(), target_1.M.get_rpy()])
    target_pose2 = np.concatenate([target_2.p.to_numpy(), target_2.M.get_rpy()])

    initial_pose1 = np.concatenate([frame_1.p.to_numpy(), frame_1.M.get_rpy()])
    initial_pose2 = np.concatenate([frame_2.p.to_numpy(), frame_2.M.get_rpy()])

    waypoints1 = interpolate_waypoints(initial_pose1, target_pose1, num_steps)
    waypoints2 = interpolate_waypoints(initial_pose2, target_pose2, num_steps)

    if plot:
        fig = plt.figure()
        ax = fig.add_subplot(111, projection="3d")
        ax.plot(init_positions[0], init_positions[1], init_positions[2], "b")

        for waypoint in waypoints1:
            x = waypoint[:3]
            Q = rpy_to_rot(waypoint[3:])
            plot_frame(ax, x, Q)

        for waypoint in waypoints2:
            x = waypoint[:3]
            Q = rpy_to_rot(waypoint[3:])
            plot_frame(ax, x, Q)

        plt.axis("equal")
        plt.tight_layout()
        plt.show()

    return waypoints1, waypoints2, action1, action2


if __name__ == "__main__":

    argparser = argparse.ArgumentParser()
    argparser.add_argument("--path", type=str, default="transfer/transfer")
    argparser.add_argument("--n_seq", type=int, default=10)
    args = argparser.parse_args()

    print("N ELEM:", N_ELEM)

    #LENGTH_RANGE = [0.45, 0.6]
    LENGTH = 0.5

    if PARAM_RANGE:
        # TODO: increase the range
        YOUNGS_MODULUS_RANGE = [1e5, 1e8]
        RADIUS_RANGE = [0.004, 0.006]
        OUTPUT_PATH = args.path + "_E_{:.2E}_{:.2E}_R_{}_{}".format(YOUNGS_MODULUS_RANGE[0], YOUNGS_MODULUS_RANGE[1], RADIUS_RANGE[0] * 1000, RADIUS_RANGE[1] * 1000)
    else:
        # default values
        REF_YOUNGS_MODULUS = 1e8 # 1e7
        REF_RADIUS = 0.006 # 0.006
        OUTPUT_PATH = args.path + "_E_{:.2E}_R_{}".format(REF_YOUNGS_MODULUS, REF_RADIUS * 1000) # OG
    
    # OUTPUT_PATH = args.path + "_E_{:.2E}".format(REF_YOUNGS_MODULUS)
    os.makedirs(OUTPUT_PATH, exist_ok=True)

    files_in_output = os.listdir(OUTPUT_PATH)
    files_ids = [int(f.split("_")[0]) for f in files_in_output if f.endswith(".pkl")]
    if len(files_ids) > 0:
        curr_id = max(files_ids) + 1
    else:
        curr_id = 0

    print("curr_id: ", curr_id)
    print("number of sequences to generate: ", args.n_seq)
    print("*" * 20)

    times = []

    for i in tqdm(range(curr_id, curr_id + args.n_seq)):

        # sample random length within the range
        #L = np.random.uniform(LENGTH_RANGE[0], LENGTH_RANGE[1])
        if PARAM_RANGE:
            # REF_RADIUS = np.random.uniform(RADIUS_RANGE[0], RADIUS_RANGE[1])
            REF_RADIUS = 0.006
            REF_YOUNGS_MODULUS = np.random.uniform(YOUNGS_MODULUS_RANGE[0], YOUNGS_MODULUS_RANGE[1])
        L = LENGTH
        print("L: {}, E: {}, R: {}".format(L,REF_YOUNGS_MODULUS, REF_RADIUS))

        # print("resetting configuration...")
        # reset the initial shape
        if False:
            init_positions, init_directors = compute_reset_configuration(
                l=L, youngs_modulus=REF_YOUNGS_MODULUS, radius=REF_RADIUS
            )

        builder = DloDatasetBuilder(length=L, n_elem=N_ELEM, radius=REF_RADIUS, density=1000)

        if RANDOM_RESET:
            init_positions, init_directors = compute_reset_configuration(
            l=L, youngs_modulus=REF_YOUNGS_MODULUS, radius=REF_RADIUS
            )
            builder.set_init_position_directors(init_positions, init_directors)
        else:
            init_positions = builder.last_position
            init_directors = builder.last_directors
            builder.set_init_position_directors(init_positions, init_directors)

        list_shapes = []
        list_shapes.append(init_positions)

        for w in range(5):
            print(f"Sequence {i}, Waypoint {w}")

            start_time = time.time()

            try:

                waypoints1, waypoints2, a1, a2 = compute_waypoints_trajectory(
                    builder.last_position, builder.last_directors, num_steps=10
                )
            except Exception as e:
                print(f"Error: {e}")
                continue

            list_sequences = []
            _time=0

            for wit in range(10):
                action1 = convert_action_to_local_frame(
                    action_idx=0,
                    target=waypoints1[wit],
                    dlo_shape=builder.last_position,
                    dlo_directors=builder.last_directors,
                )
                action2 = convert_action_to_local_frame(
                    action_idx=builder.n_elem,                       # TODO: check this
                    target=waypoints2[wit],
                    dlo_shape=builder.last_position,
                    dlo_directors=builder.last_directors,
                )
                dict_out, _ = builder.run_multi(action1, action2, youngs_modulus=REF_YOUNGS_MODULUS, aux_data=False)
                list_shapes.append(dict_out["final_shape"])

                if wit == 0:
                    starting_shape = dict_out["init_shape"]
                    starting_directors = dict_out["init_directors"]

                _time += builder.dt * dict_out["total_steps"]
                list_sequences.append(
                    {
                        #"init_shape": dict_out["init_shape"],
                        "init_shape": starting_shape,
                        "final_shape": dict_out["final_shape"],
                        #"init_directors": dict_out["init_directors"],
                        "init_directors": starting_directors,
                        "final_directors": dict_out["final_directors"],
                        "action1": a1,
                        "action2": a2,
                        "time": _time,
                        "youngs_modulus": REF_YOUNGS_MODULUS,
                        "radius": REF_RADIUS
                    }
                )

            times.append(time.time()-start_time)
            if w>0:
                # save the data
                filename = os.path.join(OUTPUT_PATH, f"{str(i).zfill(4)}_{str(w).zfill(2)}.pkl")
                pickle.dump(list_sequences, open(filename, "wb"))

    

        if 0:
            # plot
            _time = np.linspace(0, 1, len(list_shapes))
            plot_interactive_3d(list_shapes, _time)

    times = np.array(times)
    print("mean time:", np.mean(times)) # 1.772891981601715