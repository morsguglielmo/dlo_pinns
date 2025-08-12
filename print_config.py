'''
Fancy printing of configuration parameters using Rich.
'''

from rich.console import Console
from rich.table import Table

# Configuration dictionary
config = {
    "model": "nf",
    "lr": 1e-4, 
    "n_epochs": 300, 
    "lr_decay_epoch": 11000, 
    "gamma": 0.1, 
    "batch_size": 128, 
    "n_elem": 50, 
    "angle_size": 4, 
    "data_points": 200000,
    "use_physics": True,
    "use_boundary": True,
    "physics_points": None,
    "start_physics_epoch": 15,
    "n_length_loss_samples": 16,
    "n_length_loss_elem": 100,
    "k_geodesic": 1e-2,
    "k_physics": 1e-2, 
    "k_boundary_pos": 1,
    "k_boundary_dir": 1e-2,
    "k_length": 1e-2,
    "k_curvature": 1e-5,
}

def print_config(config):
    """
    Pretty print the configuration dictionary using Rich.
    Args:
        config (dict): Configuration dictionary to print.
    """
    # Pretty print with Rich
    console = Console()
    table = Table(title="Train configuration", title_style="bold cyan")

    table.add_column("Key", style="magenta", no_wrap=True)
    table.add_column("Value", style="green")

    for key in sorted(config):
        table.add_row(key, str(config[key]))

    console.print(table)

if __name__ == "__main__":
    print_config(config)
