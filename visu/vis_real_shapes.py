'''
Script to visualize real dataset shapes.
Iterate over sequences, plot real shapes and save selected sequences.
'''

import os
import pickle
import numpy as np
import matplotlib.pyplot as plt

DATASET_FOLDER = 'data_black_20250701_1_split_manually/test'
SAVE_FILE = 'saved_files.txt'

# Global variable to store the key press
last_key = None

saved_files = []

def on_key(event):
    global last_key
    if event.key in ['m', 'c']:
        last_key = event.key
        plt.close()  # Close the plot window

def visualize_point_cloud(points, file_path, index):
    global last_key
    last_key = None

    fig = plt.figure()
    fig.canvas.mpl_connect('key_press_event', on_key)
    ax = fig.add_subplot(111, projection='3d')
    ax.plot(points[:, 0], points[:, 1], points[:, 2], 'o', markersize=1)
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title(f"[{index+1}] Press 'm' to Save, 'c' to Continue")
    #ax.axis('equal')
    plt.show()

    if last_key == 'm':
        saved_files.append(file_path)
    elif last_key == 'c':
        print("Continued without saving.")

if __name__ == '__main__':

    print("Visualizing point clouds from dataset...")
    print("Press 'm' to save the sequence, 'c' to continue without saving.")
    
    for jj, src_dir in enumerate(os.listdir(DATASET_FOLDER)):
        full_src_path = os.path.join(DATASET_FOLDER, src_dir)
        if not os.path.isdir(full_src_path):
            continue

        files = sorted(f for f in os.listdir(full_src_path) if f.endswith('.pkl'))

        for ii, file_name in enumerate(files):
            full_file_path = os.path.join(full_src_path, file_name)
            with open(full_file_path, 'rb') as f:
                data = pickle.load(f)

            points = data['points']
            print(f"File: {full_file_path}, Points shape: {points.shape}")
            visualize_point_cloud(points, full_file_path, ii)
    # Save the list of saved files to a text file
    with open(SAVE_FILE, 'w') as f:
        for file in saved_files:
            f.write(file + '\n')
    print(f"Saved files list written to {SAVE_FILE}")
    print("Visualization complete.")
    print(f"Total files saved: {len(saved_files)}")

