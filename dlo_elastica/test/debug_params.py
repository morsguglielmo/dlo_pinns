import numpy as np
import argparse
from termcolor import cprint
from decimal import Decimal
import matplotlib.pyplot as plt
from tqdm import tqdm

from cosserat_model.dlo_model import DloModel, DloModelParams
from cosserat_model.action import Action
from cosserat_model.plot import plot_interactive_3d


class DloDatasetBuilder:

    def __init__(self, config, verbose):

        self.verbose = verbose
        self.config = config
        self.out_dict = {}

        self.dlo_params = DloModelParams(
            dt=config["dt"],
            n_elem=50,
            length=config["length"],
            radius=config["radius"],
            density=config["density"],
            youngs_modulus=config["youngs_modulus"],
            nu=config["nu"],
            action_velocity=config["action_velocity"],
        )

        self.last_position = np.zeros((3, self.dlo_params.n_elem + 1))
        self.last_position[0] = np.linspace(0, self.dlo_params.length, self.dlo_params.n_elem + 1)

        random_z = np.random.uniform(0.01, 0.45)
        self.last_position[2] = np.array([random_z] * (self.dlo_params.n_elem + 1))

        self.last_directors = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
        self.last_directors = np.tile(self.last_directors[:, :, np.newaxis], (1, self.dlo_params.n_elem))

    def set_init_position_directors(self, position, directors):
        self.last_position = position
        self.last_directors = directors

    def run_multi(self, action0, action1):

        dlo = DloModel(self.dlo_params, position=self.last_position, directors=self.last_directors)
        dlo.build_model(action_multi_move=[action0, action1], gravity=True, damping=True, plane=False)

        dict_out = dlo.run_simulation(progress_bar=self.verbose)
        callback_data = dlo.get_callback_data()

        self.last_position = dict_out["final_shape"]
        self.last_directors = dict_out["final_directors"]

        if self.verbose:
            plot_interactive_3d(callback_data["position"], callback_data["time"])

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
        pitch=random_value(-angular_lim, angular_lim),
        yaw=0.0,  # random_value(-angular_lim, angular_lim),
    )
    action2 = Action(
        idx=num_nodes - 1,
        x=random_value(-linear_lim, linear_lim),
        y=random_value(-linear_lim, linear_lim),
        z=random_value(-linear_lim, linear_lim),
        roll=random_value(-angular_lim, angular_lim),
        pitch=random_value(-angular_lim, angular_lim),
        yaw=0.0,  # random_value(-angular_lim, angular_lim),
    )

    return action1, action2


def compute_reset_configuration(l, youngs_modulus):
    CONFIG = BASE_CONFIG.copy()
    CONFIG["length"] = l
    CONFIG["youngs_modulus"] = youngs_modulus
    builder = DloDatasetBuilder(CONFIG, verbose=False)
    action1 = Action(idx=0, x=0.0, y=0.0, z=l / 10, roll=np.pi / 4, pitch=0.0, yaw=0.0)
    action2 = Action(idx=builder.dlo_params.n_elem - 1, x=0.0, y=0.0, z=-l / 10, roll=-np.pi / 4, pitch=0.0, yaw=0.0)
    dict_out, _ = builder.run_multi(action1, action2)
    return dict_out["final_shape"], dict_out["final_directors"]


def denormalize_youngs_modulus(normalized_E, min_value, max_value):
    log_min = np.log(min_value)
    log_max = np.log(max_value)

    log_E = normalized_E * (log_max - log_min) + log_min
    E = np.exp(log_E)

    return E


def loop(positions, directors, plot=False):
    num_nodes = len(positions[0]) - 1
    action1, action2 = sample_random_multi_action(num_nodes=num_nodes, linear_lim=MAX_DISP, angular_lim=MAX_ANGLE)

    values_E = [1e5, 5e5, 1e6, 5e6, 1e7, 5e7, 1e8, 5e8, 1e9]
    out_shapes = []
    out_dirs = []
    for z, e in enumerate(values_E):

        # update config
        CONFIG = BASE_CONFIG.copy()
        CONFIG["length"] = round(l, 5)
        CONFIG["youngs_modulus"] = e
        # cprint(f"Young's Modulus: {Decimal(e):.2E}", "white")

        # create dataset builder
        builder = DloDatasetBuilder(CONFIG, verbose=VERBOSE)
        builder.set_init_position_directors(positions, directors)
        dict_out, callback_data = builder.run_multi(action1, action2)

        out_shapes.append(dict_out["final_shape"])
        out_dirs.append(dict_out["final_directors"])

    if plot:
        fig = plt.figure(figsize=(10, 5))
        ax = fig.add_subplot(111, projection="3d")

        ax.plot(positions[0], positions[1], positions[2], label="initial shape", color="black")
        for i, out_shape in enumerate(out_shapes):

            err_center = np.linalg.norm(out_shape - out_shapes[3], axis=0).mean()
            e = values_E[i]
            ax.plot(out_shape[0], out_shape[1], out_shape[2], label=f"E {Decimal(e):.2E}, err: {err_center:.3f}")

        plt.legend()
        plt.axis("equal")
        plt.tight_layout()
        plt.show()

    return out_shapes, out_dirs


if __name__ == "__main__":

    argparser = argparse.ArgumentParser()
    argparser.add_argument("--path", type=str, default="dataset_nn_approx")
    args = argparser.parse_args()

    BASE_CONFIG = {
        "dt": 1e-5,  # time step
        "nu": 1,  # damping coefficient for the simulation
        "node_gap": 0.01,  # number of elements
        "radius": 0.005,  # radius of the rod (m)
        "density": 1e3,  # density of the rod (kg/m^3)
        "action_velocity": 0.1,  # m/s (velocity of the action which influences the number of steps during simulation)
    }

    YOUNGS_MODULUS_MIN = 1e5
    YOUNGS_MODULUS_MAX = 1e8
    LENGTH_MIN = 0.4
    LENGTH_MAX = 0.6
    VERBOSE = False
    N = 200

    MAX_DISP = 0.01
    MAX_ANGLE = 0.392

    print("resetting the initial shape")

    # sample new length
    l = np.random.uniform(LENGTH_MIN, LENGTH_MAX)
    positions, directors = compute_reset_configuration(l, 1e6)

    for i in tqdm(range(50)):
        out_shapes, out_dirs = loop(positions, directors)

        positions = out_shapes[3]
        directors = out_dirs[3]

    for i in range(10):
        out_shapes, out_dirs = loop(positions, directors, plot=True)

        positions = out_shapes[3]
        directors = out_dirs[3]
