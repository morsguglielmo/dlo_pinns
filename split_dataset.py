import os
import shutil
from typing import Union

def split_dataset(src: Union[str,list], dest_name: str, sizes = [0.8, 0.1]) -> None:
    """Split dataset into train, val and test
    
    Args:
        src: Path to folder containing .pkl files, OR list of paths to folders containing .pkl files, OR path to folder containing subfolders with .pkl files.
        dest_name: Name of the folder to save the split datasets. train and val subfolder will be created inside this folder.
        sizes: List of sizes for train and val datasets. The test dataset will be the rest of the files. The sum of the sizes should be less than 1.0.
    """

    # check if sizes are valid
    if len(sizes) != 2:
        raise ValueError("sizes should be a list of two values")
    if sum(sizes) >= 1.0:
        raise ValueError("sizes should be less than 1.0")

    if isinstance(src, str):
        print("src is a string")
        # check if some .pkl files are in the folder - > if not, they are into subfolders
        if not any(file.endswith(".pkl") for file in os.listdir(src)):
            print("No .pkl files found in the folder. Checking subfolders...")
            # get names of files in the folder
            src = [os.path.join(src, file) for file in os.listdir(src)]
            print("Subfolders found:", src)
        else:
            src = [src]
    
    print("Reading data from {} sources".format(len(src)))

    # count number of pickle files
    n_files = 0
    for data_folder in src:
        for file in os.listdir(data_folder):
            if file.endswith(".pkl"):
                n_files += 1

    # split files
    train_size = sizes[0]
    val_size = sizes[1]
    train_files = int(n_files * train_size)
    val_files = int(n_files * val_size)
    test_files = n_files - train_files - val_files
    print("Number of files: {} (train: {}, val: {}, test: {})".format(n_files, train_files, val_files, test_files))

    # create folders
    os.makedirs(dest_name, exist_ok=True)
    dest_train = os.path.join(dest_name, "train")
    os.makedirs(dest_train, exist_ok=True)
    dest_val = os.path.join(dest_name, "val")
    os.makedirs(dest_val, exist_ok=True)
    dest_test = os.path.join(dest_name, "test")
    os.makedirs(dest_test, exist_ok=True)

    # split files
    n_files = 0
    for folder_id,data_folder in enumerate(src):
        print("Processing data from {}...".format(data_folder))
        for file in os.listdir(data_folder):
            if file.endswith(".pkl"):
                n_files += 1
                file_path = os.path.join(data_folder, file)
                new_name = ("{}_" + file).format(folder_id)
                if n_files <= train_files:
                    dest = os.path.join(dest_train, new_name)
                elif n_files > train_files and n_files <= train_files + val_files:
                    dest = os.path.join(dest_val, new_name)
                else:
                    dest = os.path.join(dest_test, new_name)
                shutil.copy(file_path, dest)

    print("Split complete. {} files copied.".format(n_files))

if __name__ == "__main__":
    
    src = "data_yellow_20250701_1"
    dest_name = "data_yellow_20250701_1_split"
    split_dataset(src, dest_name, sizes=[0.8, 0.1])
                


    
    