import os
import tensorflow as tf
import numpy as np

from dataloader import make_dataset
from model import get_model, placeholder_inputs

BATCH_SIZE = 8
NUM_POINT = 2048
CHECKPOINT_PATH = "./checkpoints/model_round2.ckpt"


def predict(input_file):
    tf.compat.v1.reset_default_graph()

    # Dataset
    dataset, = make_dataset(input_file, batch_size=BATCH_SIZE, num_points=NUM_POINT, shuffle=False),
    iterator = tf.compat.v1.data.make_one_shot_iterator(dataset)
    points, labels = iterator.get_next()

    # Placeholders
    pointclouds_pl, labels_pl = placeholder_inputs(BATCH_SIZE, NUM_POINT)
    is_training_pl = tf.placeholder(tf.bool, shape=())

    # Build model
    with tf.variable_scope("pointnet", reuse=tf.AUTO_REUSE):
        pred = get_model(pointclouds_pl, is_training_pl)
        pred_softmax = tf.nn.softmax(pred, axis=-1)

    # Saver
    saver = tf.train.Saver()

    with tf.Session() as sess:
        # Restore weights
        saver.restore(sess, CHECKPOINT_PATH)
        print(f"Model restored from {CHECKPOINT_PATH}")

        predictions = []
        ground_truth = []
        batch_idx = 0

        while True:
            try:
                batch_points, batch_labels = sess.run([points, labels])
                batch_idx += 1
                print(f"\nProcessing batch {batch_idx} ...")

                feed_dict = {pointclouds_pl: batch_points,
                             is_training_pl: False}
                probs = sess.run(pred_softmax, feed_dict=feed_dict)
                preds = np.argmax(probs, axis=-1)

                predictions.append(preds)
                ground_truth.append(batch_labels)

                print(f"  Batch points shape: {batch_points.shape}")
                print(f"  Batch predictions shape: {preds.shape}")
                print(f"  Batch labels shape: {batch_labels.shape}")

            except tf.errors.OutOfRangeError:
                print("\nAll batches processed.")
                break

        predictions = np.concatenate(predictions, axis=0)
        ground_truth = np.concatenate(ground_truth, axis=0)

        print("\nFinal predictions shape:", predictions.shape)
        print("Final ground truth shape:", ground_truth.shape)

        return predictions, ground_truth


if __name__ == "__main__":
    BASE_PATH = "/media/manuel/MT/FINKI/SEMESTAR V/DATASCIENCE/NAPREDNA_SEMINARSKA/New folder/BelHouse3D/data/belhouse3d/processed/semseg/IID-nonoccluded/"
    PREDICT_FILE = os.path.join(BASE_PATH, "test/blocks/House27_floor0_bathroom_block_0.npy")

    preds, gts = predict(PREDICT_FILE)
    print("\nExample prediction for batch[0]:", preds[0])
