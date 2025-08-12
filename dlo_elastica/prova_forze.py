import numpy as np
import matplotlib.pyplot as plt

from dlo_elastica.dlo_model import DloModel, DloModelParams
from dlo_elastica.action import Action
from dlo_elastica.plot import plot_interactive_3d
from dlo_elastica.action import convert_action_to_local_frame, Action
from dlo_elastica.plot import plot_frame

if __name__ == "__main__":

    dlo_params = DloModelParams(
        dt=1e-5,
        n_elem=50,
        length=0.5,
        radius=0.006,
        density=1e3,
        youngs_modulus=1e7,
        nu=1.0,
        action_velocity=0.1,
    )
    mass = dlo_params.density * np.pi * dlo_params.radius ** 2 * dlo_params.length
    gravity_force = mass * 9.81
    print("gravity force: ", gravity_force)

    if True:
        init_position = np.zeros((3, dlo_params.n_elem + 1))
        init_position[0] = np.linspace(0, dlo_params.length, dlo_params.n_elem + 1)

        init_directors = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
        #init_directors = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        init_directors = np.tile(init_directors[:, :, np.newaxis], (1, dlo_params.n_elem))

        force0 = Action(idx=0, x=0.0, y=0.0, z=500.0, roll=0, pitch=0.0, yaw=0.0)
        force1 = Action(idx=50, x=0.0, y=0.0, z=500.0, roll=0, pitch=0.0, yaw=0.0)

    else:
        action0 = Action(idx=0, x=0.0, y=0.0, z=0.0, roll=0, pitch=0.785, yaw=0.0)
        action1 = Action(idx=50, x=0.0, y=0.0, z=-0.1, roll=0, pitch=0.0, yaw=0.0)

    dlo = DloModel(dlo_params, position=init_position, directors=init_directors)
    # dlo.build_model(gravity=True, damping=True, plane=False, fix_ends=False)
    dlo.build_model(gravity=False, damping=True, plane=False, fix_ends=False, action_multi_force=[force0, force1])

    dict_out = dlo.run_simulation(progress_bar=False, total_steps=2000)
    callback_data = dlo.get_callback_data()

    print("simulation time: ", callback_data["time"][-1])
    print("simulation steps: ", callback_data["step"][-1])

    print("directors shape: ", callback_data["directors"][0].shape)

    time = np.linspace(0, 1, len(callback_data["position"]))

    if False:
        plot_interactive_3d(callback_data["position"], time)

    else:
        init_pos = callback_data["position"][0]
        init_rot = callback_data["directors"][0].T

        last_pos = callback_data["position"][-1]
        last_rot = callback_data["directors"][-1].T

        print(init_pos.shape, init_rot.shape)
        print("start node initial position: ", init_pos[:, 0])
        print("start node initial directors: ", init_rot[0, :])
        print("start node final position: ", last_pos[:, 0])
        print("end node initial position: ", init_pos[:, -1])
        print("end node final position: ", last_pos[:, -1])

        frame0_pos = init_pos[:, 0]
        frame0_rot = init_rot[0]

        frame50_pos = init_pos[:, 49]
        frame50_rot = init_rot[49]

        frame0_pos2 = last_pos[:, 0]
        frame0_rot2 = last_rot[0]

        frame50_pos2 = last_pos[:, 49]
        frame50_rot2 = last_rot[49]

        fig = plt.figure()
        ax = fig.add_subplot(111, projection="3d")

        ax.plot(init_pos[0], init_pos[1], init_pos[2], label="initial shape")
        ax.plot(last_pos[0], last_pos[1], last_pos[2], label="final shape")

        plot_frame(ax, frame0_pos, frame0_rot)
        plot_frame(ax, frame50_pos, frame50_rot)

        plot_frame(ax, frame0_pos2, frame0_rot2)
        plot_frame(ax, frame50_pos2, frame50_rot2)

        plt.axis("equal")
        plt.tight_layout()
        plt.legend()
        plt.show()
