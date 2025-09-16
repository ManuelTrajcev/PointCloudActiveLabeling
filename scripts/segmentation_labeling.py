import open3d as o3d
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import tkinter as tk
from tkinter import simpledialog


import numpy as np
import open3d as o3d


points = np.load("DATA/House1_floor0_bathroom_block_0.npy")

# Ensure correct shape
if points.shape[0] == 3 and points.ndim == 2:
    points = points.T  # convert (3,N) -> (N,3)

# Ensure float
points = points.astype(np.float64)

# Create point cloud
pcd = o3d.geometry.PointCloud()
pcd.points = o3d.utility.Vector3dVector(points)



# ---- Step 1: RANSAC ----
max_plane_idx = 6
avg_dist = np.mean(pcd.compute_nearest_neighbor_distance())
pl_to_plane_dist = avg_dist * 2.5
points_per_plane = 4
num_iterations = 100000

segment_models = {}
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

    # Save component
    segments[i] = inlier_cloud
    global_indices = global_idx_map[inliers]
    segment_indices.append((global_indices, color))

    # Prepare rest for next round
    rest = rest.select_by_index(inliers, invert=True)
    global_idx_map = global_idx_map[np.setdiff1d(np.arange(len(global_idx_map)), inliers)]
    print(f"RANSAC plane {i+1}/{max_plane_idx} extracted.")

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
all_segments = o3d.geometry.PointCloud()
all_labels = -np.ones(len(pcd.points), dtype=int)
all_colors = np.zeros((len(pcd.points), 3))
component_list = []

filtered_segments = {}
filtered_segment_indices = []
new_idx = 0

# Filter segments with less than 100 points
for idx, (indices, color) in enumerate(segment_indices):
    if len(indices) >= 100:
        filtered_segments[new_idx] = segments[idx]
        filtered_segment_indices.append((indices, color))
        new_idx += 1
    else:
        print(f"Segment {idx} removed (only {len(indices)} points)")

# Combine and assign labels/colors
for idx, (indices, color) in enumerate(filtered_segment_indices):
    for i in indices:
        all_labels[i] = idx
        all_colors[i] = color
    component_list.append(indices)

all_segments.points = o3d.utility.Vector3dVector(np.asarray(pcd.points))
all_segments.colors = o3d.utility.Vector3dVector(all_colors)

print(f"Segments: {len(filtered_segment_indices)} ")

# ---- Step 4: Tkinter prompt for labeling ----
def get_label_with_color(idx, color):
    root = tk.Tk()
    root.title(f"Label for component {idx}")
    root.geometry("300x150")

    canvas = tk.Canvas(root, width=60, height=60)
    canvas.create_rectangle(10, 10, 50, 50, fill='#%02x%02x%02x' % tuple(int(255 * x) for x in color))
    canvas.pack()

    label_var = tk.StringVar()
    entry = tk.Entry(root, textvariable=label_var)
    entry.pack()
    entry.focus_set()

    def submit():
        root.quit()

    btn = tk.Button(root, text="OK", command=submit)
    btn.pack()
    root.mainloop()
    label = label_var.get()
    root.destroy()
    return label

label_names = []

for idx, indices in enumerate(component_list):
    color = all_colors[indices[0]]
    temp_pcd = o3d.geometry.PointCloud()
    temp_pcd.points = o3d.utility.Vector3dVector(np.asarray(pcd.points)[indices])
    temp_pcd.paint_uniform_color(color)
    o3d.visualization.draw_geometries([temp_pcd])
    label = get_label_with_color(idx, color)
    label_names.append(label)

# ---- Optional: Print all labels ----
for idx, name in enumerate(label_names):
    print(f"Component {idx}: {name}")

import numpy as np
from sklearn.neighbors import KDTree
import open3d as o3d
import json

# Threshold for adjacency (how close centroids must be)
ADJACENT_DISTANCE_THRESHOLD = 0.05

# Compute centroids for each segment
centroids = []
for indices in component_list:
    pts = np.asarray(pcd.points)[indices]
    centroid = pts.mean(axis=0)
    centroids.append(centroid)
centroids = np.array(centroids)

# Find which segments are spatially adjacent and have same label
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

# Assign new labels and colors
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
    final_label_names.append(label_names[group[0]])  # Use first name from group

# Create and save the final point cloud
final_pcd = o3d.geometry.PointCloud()
final_pcd.points = o3d.utility.Vector3dVector(np.asarray(pcd.points))
final_pcd.colors = o3d.utility.Vector3dVector(final_colors)

# Save as .ply
o3d.io.write_point_cloud("RESULTS/labeled_merged_segments.ply", final_pcd)
print("Saved: labeled_merged_segments.ply")

label_info = {
    "labels": [
        {
            "index": i,
            "name": name,
            "color": [float(c) for c in label_to_color[i]]
        }
        for i, name in enumerate(final_label_names)
    ]
}
with open("RESULTS/segment_labels.json", "w") as f:
    json.dump(label_info, f, indent=4)
print("Saved: segment_labels.json")

# Optional: Save per-point labels
np.savetxt("RESULTS/per_point_labels.txt", final_labels, fmt="%d")
print("Saved: per_point_labels.txt")

pcd = o3d.io.read_point_cloud('RESULTS/labeled_merged_segments.ply')
o3d.visualization.draw_geometries([pcd])

# Saved: labeled_merged_segments.ply
# Saved: segment_labels.json
# Saved: per_point_labels.txt

def segment_point_cloud():
    return

def get_points_with_labels(pcd, final_labels):
    points = np.asarray(pcd.points)
    points_with_labels = np.hstack([points, final_labels.reshape(-1, 1)])
    return points_with_labels
