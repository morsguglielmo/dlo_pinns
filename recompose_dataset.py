import os
import shutil

def recompose_dataset(src, dest_name):
    """
    Recompose a dataset from a source folder containing subfolders with files.
    The recomposed dataset will be saved in the destination folder.
    
    Args:
        src (str): Source folder containing subfolders with files.
        dest_name (str): Destination folder to save the recomposed dataset.
    """
    
    # Check if the source is a directory
    if not os.path.isdir(src):
        raise ValueError("Source must be a directory")
    
    # Create destination directory if it doesn't exist
    os.makedirs(dest_name, exist_ok=True)

    for i in range(8):  # data2003/data0_E_1.00E+07_R_6.0
        # Create subfolder for each index
        subfolder_name = os.path.join(dest_name, "data{}_E_1.00E+07_R_6.0".format(i))
        os.makedirs(subfolder_name, exist_ok=True)
    
    # Iterate through subfolders in the source directory
    for subfolder in os.listdir(src):
        subfolder_path = os.path.join(src, subfolder)
        
        # Check if it's a directory
        if os.path.isdir(subfolder_path):
            for file in os.listdir(subfolder_path):
                
                # get firs character of the file name
                first_char = file[0]
                # to integer
                dest_subfolder_id = int(first_char)
                
                file_path = os.path.join(subfolder_path, file)

                new_name = file[2:]  # Remove the first two characters from the file name
                # Create destination file path
                dest_folder = os.path.join(dest_name, "data{}_E_1.00E+07_R_6.0".format(dest_subfolder_id))
                # Create destination file path
                dest_file_path = os.path.join(dest_folder, new_name)
                
                # Copy the file to the destination folder
                shutil.copy(file_path, dest_file_path)
    
    print("Recomposition complete. Files copied to {}.".format(dest_name))


if __name__ == "__main__":

    src = "data2003_split"
    dest_name = "data0904"
    
    recompose_dataset(src, dest_name)