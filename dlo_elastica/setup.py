from setuptools import setup, find_packages

setup(
    name="dlo_elastica",
    version="1.0",
    packages=find_packages(),
    install_requires=[
        "matplotlib",
        "wandb",
        "tqdm",
        "shutils",
        "numpy",
        "scipy",
    ],
)
