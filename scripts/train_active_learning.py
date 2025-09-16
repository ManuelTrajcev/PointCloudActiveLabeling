import os
import tensorflow as tf
import numpy as np

from dataloader import make_dataset
from model import get_model, get_loss, placeholder_inputs
from scripts.segmentation_labeling import segment_and_label_point_cloud

BATCH_SIZE = 8
NUM_POINT = 2048
NUM_EPOCHS = 1  # per AL round
LEARNING_RATE = 1e-3
ROUNDS = 2  # AL rounds
BUDGET = 2  # new files to label per round

BASE_PATH = "/media/manuel/MT/FINKI/SEMESTAR V/DATASCIENCE/NAPREDNA_SEMINARSKA/New folder/BelHouse3D/data/belhouse3d/processed/semseg/IID-nonoccluded/"

TRAIN_DIR = os.path.join(BASE_PATH, "train/blocks/")
VAL_FILE = os.path.join(BASE_PATH, "test/blocks/House27_floor0_bathroom_block_0.npy")

os.makedirs("./checkpoints", exist_ok=True)


def list_blocks(folder):
    return [os.path.join(folder, f) for f in os.listdir(folder) if f.endswith(".npy")]


def active_train():
    all_files = list_blocks(TRAIN_DIR)
    np.random.shuffle(all_files)

    labeled_files = all_files[:2]  # seed 2 blocks
    unlabeled_files = all_files[2:]

    tf.compat.v1.reset_default_graph()

    for r in range(ROUNDS):
        print(f"\n=== Active Learning Round {r + 1}/{ROUNDS} ===")
        print(f"Labeled pool: {len(labeled_files)} files | Unlabeled pool: {len(unlabeled_files)} files")

        if r > 0:
            # checkpoint path for the previous round
            checkpoint_path = f"./checkpoints/model_round{r}.ckpt"
            saver.restore(sess, checkpoint_path)
            print(f"Model restored from {checkpoint_path}")


        # Build train dataset from labeled pool
        for f in labeled_files:
            file = np.load(f)
            NUM_POINT = len(file)

            print(f"Points: {NUM_POINT} in file: {f}")
            train_dataset, = make_dataset(labeled_files[0], batch_size=BATCH_SIZE, num_points=NUM_POINT, shuffle=True),
            # for f in labeled_files[1:]:
            #     ds, = make_dataset(f, batch_size=BATCH_SIZE, num_points=NUM_POINT, shuffle=True),
            #     train_dataset = train_dataset.concatenate(ds)

            val_file = np.load(f)
            NUM_POINT_VAL = len(val_file)
            val_dataset, = make_dataset(VAL_FILE, batch_size=BATCH_SIZE, num_points=NUM_POINT_VAL, shuffle=False),

            # Iterators
            train_iterator = tf.compat.v1.data.make_one_shot_iterator(train_dataset)
            val_iterator = tf.compat.v1.data.make_one_shot_iterator(val_dataset)

            train_points, train_labels = train_iterator.get_next()
            val_points, val_labels = val_iterator.get_next()

            # Placeholders
            pointclouds_pl, labels_pl = placeholder_inputs(BATCH_SIZE, NUM_POINT_VAL)
            is_training_pl = tf.placeholder(tf.bool, shape=())

            # Model + loss (scoped to avoid duplicate vars)
            with tf.variable_scope("pointnet", reuse=tf.AUTO_REUSE):
                pred = get_model(pointclouds_pl, is_training_pl)

            loss = get_loss(pred, labels_pl)

            # Optimizer
            optimizer = tf.train.AdamOptimizer(LEARNING_RATE)
            train_op = optimizer.minimize(loss)

            # Accuracy
            correct = tf.equal(tf.argmax(pred, -1), tf.cast(labels_pl, tf.int64))
            accuracy = tf.reduce_mean(tf.cast(correct, tf.float32))

            saver = tf.train.Saver(max_to_keep=ROUNDS)

            # Train & Eval
            with tf.Session() as sess:
                sess.run(tf.global_variables_initializer())

                for epoch in range(NUM_EPOCHS):
                    # Train
                    train_losses, train_accs = [], []
                    for step in range(50):
                        batch_points, batch_labels = sess.run([train_points, train_labels])
                        feed_dict = {pointclouds_pl: batch_points,
                                     labels_pl: batch_labels,
                                     is_training_pl: True}
                        _, loss_val, acc_val = sess.run([train_op, loss, accuracy], feed_dict=feed_dict)
                        train_losses.append(loss_val)
                        train_accs.append(acc_val)

                    print(
                        f"Epoch {epoch + 1}/{NUM_EPOCHS} - Train loss: {np.mean(train_losses):.4f}, acc: {np.mean(train_accs):.4f}")

                    # Eval
                    val_losses, val_accs = [], []
                    for step in range(10):
                        batch_points, batch_labels = sess.run([val_points, val_labels])
                        feed_dict = {pointclouds_pl: batch_points,
                                     labels_pl: batch_labels,
                                     is_training_pl: False}
                        loss_val, acc_val = sess.run([loss, accuracy], feed_dict=feed_dict)
                        val_losses.append(loss_val)
                        val_accs.append(acc_val)

                    print(f"            Val loss: {np.mean(val_losses):.4f}, acc: {np.mean(val_accs):.4f}")

            # === Uncertainty sampling ===
            scores = {}
            total_files = len(unlabeled_files[:5])  # currently sampling only 5 files
            for idx, f in enumerate(unlabeled_files[:5], start=1):
                file = np.load(f)
                NUM_POINT = len(file)
                ds, = make_dataset(f, batch_size=1, num_points=NUM_POINT, shuffle=False),
                it = tf.compat.v1.data.make_one_shot_iterator(ds)
                pts, _ = it.get_next()

                try:
                    batch_points = sess.run(pts)

                    if batch_points.shape[0] < BATCH_SIZE:
                        batch_points = np.pad(batch_points, ((0, BATCH_SIZE - batch_points.shape[0]), (0, 0), (0, 0)),
                                              'constant')

                    feed = {pointclouds_pl: batch_points,
                            is_training_pl: False}
                    logits = sess.run(pred, feed_dict=feed)
                    probs = tf.nn.softmax(logits, axis=-1).eval(session=sess)
                    entropy = -np.sum(probs * np.log(probs + 1e-8), axis=-1).mean()
                    scores[f] = entropy

                    print(f"[{idx}/{total_files}] Processed: {f}")
                    print(f"   Entropy: {entropy:.6f}")
                    print(f"   Files left in this round: {total_files - idx}")

                except Exception as e:
                    print(f"Scoring error on {f}: {e}")
                    continue

            # Pick top-k uncertain
            if scores:
                selected = sorted(scores, key=scores.get, reverse=True)[:BUDGET]
                print(f"Acquired {len(selected)} new labeled blocks: {selected}")
                labeled_files.extend(selected)

                unlabeled_files = [f for f in unlabeled_files if f not in selected]

                for file_name in selected:
                    file_path = os.path.join(BASE_PATH, file_name)
                    npy_path = segment_and_label_point_cloud(file_path)

                    print(f"File {file_name} has been segmented and labeled. Results saved to: {npy_path}")

                    unlabeled_files.append(npy_path)

                print(f"Remaining unlabeled files: {len(unlabeled_files)}")
                print(f"Total labeled files: {len(labeled_files)}")

            # saving model
            save_path = saver.save(sess, f"./checkpoints/model_round{r + 1}.ckpt")
            print(f"Model saved after round {r + 1}: {save_path}")


if __name__ == "__main__":
    active_train()
