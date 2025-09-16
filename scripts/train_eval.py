import os
import tensorflow as tf
import numpy as np

from dataloader import make_dataset
from model import get_model, get_loss, placeholder_inputs

BATCH_SIZE = 8
NUM_POINT = 2048
NUM_EPOCHS = 10
LEARNING_RATE = 1e-3
BASE_PATH = "/media/manuel/MT/FINKI/SEMESTAR V/DATASCIENCE/NAPREDNA_SEMINARSKA/New folder/BelHouse3D/data/belhouse3d/processed/semseg/"

TRAIN_FILE = f"{BASE_PATH}IID-nonoccluded/train/blocks/House1_floor0_bathroom_block_0.npy"
VAL_FILE   = f"{BASE_PATH}IID-nonoccluded/test/blocks/House27_floor0_bathroom_block_0.npy"


def train():
    train_dataset, = make_dataset(TRAIN_FILE, batch_size=BATCH_SIZE, num_points=NUM_POINT, shuffle=True),
    val_dataset,   = make_dataset(VAL_FILE,   batch_size=BATCH_SIZE, num_points=NUM_POINT, shuffle=False),

    train_iterator = tf.compat.v1.data.make_one_shot_iterator(train_dataset)
    val_iterator   = tf.compat.v1.data.make_one_shot_iterator(val_dataset)

    train_points, train_labels = train_iterator.get_next()
    val_points,   val_labels   = val_iterator.get_next()

    pointclouds_pl, labels_pl = placeholder_inputs(BATCH_SIZE, NUM_POINT)
    is_training_pl = tf.placeholder(tf.bool, shape=())

    # Model + loss
    pred = get_model(pointclouds_pl, is_training_pl)
    loss = get_loss(pred, labels_pl)

    # Optimizer
    optimizer = tf.train.AdamOptimizer(LEARNING_RATE)
    train_op = optimizer.minimize(loss)

    # Accuracy
    correct = tf.equal(tf.argmax(pred, -1), tf.cast(labels_pl, tf.int64))
    accuracy = tf.reduce_mean(tf.cast(correct, tf.float32))

    # Training Loop
    with tf.Session() as sess:
        sess.run(tf.global_variables_initializer())

        for epoch in range(NUM_EPOCHS):
            # Train
            train_losses, train_accs = [], []
            for step in range(100):  # num steps per epoch
                batch_points, batch_labels = sess.run([train_points, train_labels])
                feed_dict = {pointclouds_pl: batch_points,
                             labels_pl: batch_labels,
                             is_training_pl: True}
                _, loss_val, acc_val = sess.run([train_op, loss, accuracy], feed_dict=feed_dict)
                train_losses.append(loss_val)
                train_accs.append(acc_val)

            print(f"Epoch {epoch+1}/{NUM_EPOCHS} - Train loss: {np.mean(train_losses):.4f}, acc: {np.mean(train_accs):.4f}")

            # Eval
            val_losses, val_accs = [], []
            for step in range(20):  # eval steps
                batch_points, batch_labels = sess.run([val_points, val_labels])
                feed_dict = {pointclouds_pl: batch_points,
                             labels_pl: batch_labels,
                             is_training_pl: False}
                loss_val, acc_val = sess.run([loss, accuracy], feed_dict=feed_dict)
                val_losses.append(loss_val)
                val_accs.append(acc_val)

            print(f"            Val loss: {np.mean(val_losses):.4f}, acc: {np.mean(val_accs):.4f}")


if __name__ == "__main__":
    train()
