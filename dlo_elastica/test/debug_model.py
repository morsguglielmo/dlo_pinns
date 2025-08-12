from cosserat_model.dlo_model import DloModel, DloModelParams
from cosserat_model.action import Action
from cosserat_model.plot import plot_interactive_3d


CONFIG = {
    "dt": 1e-5,  # time step
    "nu": 1,  # damping coefficient for the simulation
    "node_gap": 0.01,  # number of elements
    "length": 0.5,  # length of the rod (m)
    "radius": 0.005,  # radius of the rod (m)
    "density": 1e3,  # density of the rod (kg/m^3)
    "youngs_modulus": 1e6,  # young's modulus of the rod (Pa)
    "action_velocity": 0.1,  # m/s (velocity of the action which influences the number of steps during simulation)
}

dlo_params = DloModelParams(
    dt=CONFIG["dt"],
    n_elem=int(CONFIG["length"] / CONFIG["node_gap"]),
    length=CONFIG["length"],
    radius=CONFIG["radius"],
    density=CONFIG["density"],
    youngs_modulus=CONFIG["youngs_modulus"],
    nu=CONFIG["nu"],
    action_velocity=CONFIG["action_velocity"],
)


dlo = DloModel(dlo_params)
action1 = Action(idx=49, x=0.0, y=0.1, z=-0.1, roll=0.0, pitch=0.0, yaw=0.0)
action2 = Action(idx=0, x=0.0, y=0.1, z=0.1, roll=0.0, pitch=0.0, yaw=0.0)
dlo.build_model(action_multi_move=[action1, action2], gravity=True, damping=True, plane=False)
dict_out = dlo.run_simulation()

callback_data = dlo.get_callback_data()

plot_interactive_3d(callback_data["position"], callback_data["time"])

# Save the data
# with open("U_50cm.pkl", "wb") as f:
#    pickle.dump(dict_out, f)
