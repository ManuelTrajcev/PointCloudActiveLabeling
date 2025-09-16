import numpy as np
import tensorflow as tf
import open3d as o3d

def load_pointcloud(npy_file, num_points=2048, use_colors=True, use_normals=True):
    # Load the npy file (N, 4) -> [x, y, z, label]
    data = np.load(npy_file)
    points = data[:, :3]  # (N, 3)
    labels = data[:, 3].astype(np.int32)  # (N,)

    # normals
    if use_normals:
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)
        pcd.estimate_normals()
        normals = np.asarray(pcd.normals)  # (N, 3)
    else:
        normals = np.zeros_like(points)

    # colors
    if use_colors:
        max_label = labels.max()
        cmap = np.random.rand(max_label + 1, 3)  # random color per class
        colors = cmap[labels]  # (N, 3)
    else:
        colors = np.zeros_like(points)

    # Build features (N, 9)
    features = np.hstack([points, colors, normals])

    return features.astype(np.float32), labels


def make_dataset(npy_file, batch_size=8, num_points=2048, shuffle=True):
    features, labels = load_pointcloud(npy_file)
    data_len = features.shape[0]

    if data_len < num_points:
        padding_needed = num_points - data_len
        features = np.pad(features, ((0, padding_needed), (0, 0)), 'constant', constant_values=0)
        labels = np.pad(labels, ((0, padding_needed)), 'constant', constant_values=0)

    # features, labels = load_pointcloud(npy_file, num_points=num_points)

    def _sample_fn(_):
        choice = np.random.choice(features.shape[0], num_points, replace=False)
        sampled_points = features[choice, :]   # (num_points, 9)
        sampled_labels = labels[choice]        # (num_points,)
        return sampled_points.astype(np.float32), sampled_labels.astype(np.int32)

    # Wrap numpy sampling in tf.data
    dataset = tf.data.Dataset.range(1000000)  # dummy infinite indices
    dataset = dataset.map(lambda _: tf.py_function(
        _sample_fn, [0], [tf.float32, tf.int32]),
        num_parallel_calls=tf.data.experimental.AUTOTUNE)

    if shuffle:
        dataset = dataset.shuffle(100)

    dataset = dataset.batch(batch_size, drop_remainder=True).prefetch(2)
    return dataset
