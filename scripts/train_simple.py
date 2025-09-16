import tensorflow as tf
import numpy as np
from model import placeholder_inputs, get_model, get_loss
from dataloader import make_dataset

# --- Parameters ---
BATCH_SIZE = 8
NUM_POINT = 2048
NUM_EPOCHS = 2   # for testing
BASE_PATH = "/media/manuel/MT/FINKI/SEMESTAR V/DATASCIENCE/NAPREDNA_SEMINARSKA/New folder/BelHouse3D/data/belhouse3d/processed/semseg/"

# 1. Build dataset
train_dataset = make_dataset(f"{BASE_PATH}IID-nonoccluded/train/blocks/House1_floor0_bathroom_block_0.npy",
                             batch_size=BATCH_SIZE,
                             num_points=NUM_POINT)

iterator = tf.compat.v1.data.make_one_shot_iterator(train_dataset)
next_batch = iterator.get_next()   # (points, labels)

# 2. Placeholders
pointclouds_pl, labels_pl = placeholder_inputs(BATCH_SIZE, NUM_POINT)
is_training_pl = tf.compat.v1.placeholder(tf.bool, shape=())

# 3. Build model & loss
pred = get_model(pointclouds_pl, is_training_pl)
loss = get_loss(pred, labels_pl)

optimizer = tf.compat.v1.train.AdamOptimizer(learning_rate=1e-3)
train_op = optimizer.minimize(loss)

# 4. Accuracy
correct = tf.equal(tf.argmax(pred, 2), tf.cast(labels_pl, tf.int64))
accuracy = tf.reduce_mean(tf.cast(correct, tf.float32))

# --- Training loop ---
with tf.compat.v1.Session() as sess:
    sess.run(tf.compat.v1.global_variables_initializer())

    for epoch in range(NUM_EPOCHS):
        try:
            while True:  # go until dataset ends
                points_batch, labels_batch = sess.run(next_batch)

                feed_dict = {
                    pointclouds_pl: points_batch,
                    labels_pl: labels_batch,
                    is_training_pl: True
                }
                _, loss_val, acc_val = sess.run([train_op, loss, accuracy], feed_dict=feed_dict)

                print(f"Epoch {epoch}, Loss {loss_val:.4f}, Acc {acc_val:.4f}")
        except tf.errors.OutOfRangeError:
            print(f"Epoch {epoch} finished")
            pass
