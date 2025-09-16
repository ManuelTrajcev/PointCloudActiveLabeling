import open3d as o3d
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import tkinter as tk
from tkinter import simpledialog
import json
import os
import threading
import time


def segment_and_label_point_cloud(file_path):
    BASE_PATH = "/media/manuel/MT/FINKI/SEMESTAR V/DATASCIENCE/NAPREDNA_SEMINARSKA/New folder/BelHouse3D/data/belhouse3d/processed/semseg/IID-nonoccluded/train/blocks/"

    points = np.load(file_path)
    points = points[:, :3].astype(np.float64)

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)

    # ---- Step 1: RANSAC ----
    max_plane_idx = 6
    avg_dist = np.mean(pcd.compute_nearest_neighbor_distance())
    pl_to_plane_dist = avg_dist * 2.5
    points_per_plane = 4
    num_iterations = 100000

    segments = {}
    rest = pcd
    global_idx_map = np.arange(len(pcd.points))
    segment_indices = []

    for i in range(max_plane_idx):
        color = plt.get_cmap("tab20")(i)[:3]
        model, inliers = rest.segment_plane(
            distance_threshold=pl_to_plane_dist,
            ransac_n=points_per_plane,
            num_iterations=num_iterations
        )
        inlier_cloud = rest.select_by_index(inliers)
        inlier_cloud.paint_uniform_color(color)

        segments[i] = inlier_cloud
        global_indices = global_idx_map[inliers]
        segment_indices.append((global_indices, color))

        rest = rest.select_by_index(inliers, invert=True)
        global_idx_map = global_idx_map[np.setdiff1d(np.arange(len(global_idx_map)), inliers)]
        print(f"RANSAC plane {i + 1}/{max_plane_idx} extracted.")

    # ---- Step 2: DBSCAN ----
    dists = rest.compute_nearest_neighbor_distance()
    eps = np.mean(dists) * 1.5
    min_points = 4
    dbscan_labels = np.array(rest.cluster_dbscan(eps=eps, min_points=min_points))
    max_dbscan_label = dbscan_labels.max()

    print(f"DBSCAN found {max_dbscan_label + 1} clusters.")
    rest_points = np.asarray(rest.points)

    for i in range(max_dbscan_label + 1):
        mask = dbscan_labels == i
        indices = global_idx_map[mask]
        color = plt.get_cmap("tab20")(i + max_plane_idx)[:3]

        cluster = o3d.geometry.PointCloud()
        cluster.points = o3d.utility.Vector3dVector(rest_points[mask])
        cluster.paint_uniform_color(color)

        segments[max_plane_idx + i] = cluster
        segment_indices.append((indices, color))

    # ---- Step 3: Combine all segments ----
    all_labels = -np.ones(len(pcd.points), dtype=int)
    all_colors = np.zeros((len(pcd.points), 3))
    component_list = []

    filtered_segment_indices = []
    new_idx = 0

    for idx, (indices, color) in enumerate(segment_indices):
        if len(indices) >= 100:
            filtered_segment_indices.append((indices, color))
            new_idx += 1
        else:
            print(f"Segment {idx} removed (only {len(indices)} points)")

    for idx, (indices, color) in enumerate(filtered_segment_indices):
        for i in indices:
            all_labels[i] = idx
            all_colors[i] = color
        component_list.append(indices)

    print(f"Segments: {len(filtered_segment_indices)} ")

    # ---- Step 4: Tkinter GUI for labeling with threading ----
    label_names = []
    current_segment_idx = 0

    def visualize_segment():
        if current_segment_idx < len(component_list):
            indices = component_list[current_segment_idx]
            temp_pcd = o3d.geometry.PointCloud()
            temp_pcd.points = o3d.utility.Vector3dVector(np.asarray(pcd.points)[indices])
            color = all_colors[indices[0]]
            temp_pcd.paint_uniform_color(color)

            o3d.visualization.draw_geometries([temp_pcd], window_name=f"Segment {current_segment_idx}")

    def on_submit():
        nonlocal current_segment_idx
        label = entry.get()
        label_names.append(label)

        current_segment_idx += 1
        entry.delete(0, tk.END)

        if current_segment_idx < len(component_list):
            label_text.set(f"Label for component {current_segment_idx}")
            vis_thread = threading.Thread(target=visualize_segment)
            vis_thread.start()
        else:
            root.quit()

    # Initialize Tkinter GUI
    root = tk.Tk()
    root.title("Label Segments")
    root.geometry("300x150")

    label_text = tk.StringVar()
    label_text.set(f"Label for component {current_segment_idx}")

    tk.Label(root, textvariable=label_text).pack()

    entry = tk.Entry(root)
    entry.pack()

    submit_button = tk.Button(root, text="OK", command=on_submit)
    submit_button.pack()

    if component_list:
        vis_thread = threading.Thread(target=visualize_segment)
        vis_thread.start()

    root.mainloop()

    # ---- Step 5: Merge segments with same label ----
    ADJACENT_DISTANCE_THRESHOLD = 0.05

    centroids = []
    for indices in component_list:
        pts = np.asarray(pcd.points)[indices]
        centroid = pts.mean(axis=0)
        centroids.append(centroid)
    centroids = np.array(centroids)

    merged_groups = []
    used = set()

    for i in range(len(label_names)):
        if i in used:
            continue
        group = [i]
        for j in range(i + 1, len(label_names)):
            if j in used:
                continue
            if label_names[i] == label_names[j]:
                dist = np.linalg.norm(centroids[i] - centroids[j])
                if dist < ADJACENT_DISTANCE_THRESHOLD:
                    group.append(j)
                    used.add(j)
        used.update(group)
        merged_groups.append(group)

    final_labels = -np.ones(len(pcd.points), dtype=int)
    final_colors = np.zeros((len(pcd.points), 3))
    label_to_color = {}
    final_label_names = []

    cmap = cm.get_cmap("tab20", len(merged_groups))

    for new_idx, group in enumerate(merged_groups):
        merged_indices = np.concatenate([component_list[i] for i in group])
        color = cmap(new_idx % 20)[:3]

        for idx in merged_indices:
            final_labels[idx] = new_idx
            final_colors[idx] = color

        label_to_color[new_idx] = color
        final_label_names.append(label_names[group[0]])

    final_pcd = o3d.geometry.PointCloud()
    final_pcd.points = o3d.utility.Vector3dVector(np.asarray(pcd.points))
    final_pcd.colors = o3d.utility.Vector3dVector(final_colors)
    o3d.visualization.draw_geometries([final_pcd])
    # Save results
    # base_name = os.path.splitext(os.path.basename(file_path))[0]
    # ply_path = os.path.join("RESULTS", f"{base_name}_labeled_merged_segments.ply")
    # json_path = os.path.join("RESULTS", f"{base_name}_segment_labels.json")
    # txt_path = os.path.join("RESULTS", f"{base_name}_per_point_labels.txt")
    #
    # o3d.io.write_point_cloud(ply_path, final_pcd)
    # print(f"Saved: {ply_path}")


    ## .NPY file
    points_array = np.asarray(final_pcd.points)
    labels_array = final_labels.reshape(-1, 1)

    labeled_points_data = np.hstack((points_array, labels_array))

    # TRAIN_DIR = os.path.join(BASE_PATH, "train/blocks/")
    npy_path = os.path.join(BASE_PATH, f"{file_path}_labeled.npy")
    np.save(npy_path, labeled_points_data)
    print(f"Saved: {npy_path}")


    # label_info = {
    #     "labels": [
    #         {
    #             "index": i,
    #             "name": name,
    #             "color": [float(c) for c in label_to_color[i]]
    #         }
    #         for i, name in enumerate(final_label_names)
    #     ]
    # }
    # with open(json_path, "w") as f:
    #     json.dump(label_info, f, indent=4)
    # print(f"Saved: {json_path}")
    #
    # np.savetxt(txt_path, final_labels, fmt="%d")
    # print(f"Saved: {txt_path}")

    return npy_path


# Example usage of the function
if __name__ == "__main__":
    BASE_PATH = "/media/manuel/MT/FINKI/SEMESTAR V/DATASCIENCE/NAPREDNA_SEMINARSKA/New folder/BelHouse3D/data/belhouse3d/processed/semseg/IID-nonoccluded/train/blocks/"
    FILE_NAME = "House1_floor0_bathroom_block_0.npy"
    full_path = os.path.join(BASE_PATH, FILE_NAME)

    npy_path = segment_and_label_point_cloud(full_path)

    # Optional: Load and visualize the final result
    # final_pcd = o3d.io.read_point_cloud(npy_path)
    print(f"Final Merged Point Cloud: {npy_path}")
    # o3d.visualization.draw_geometries([final_pcd])