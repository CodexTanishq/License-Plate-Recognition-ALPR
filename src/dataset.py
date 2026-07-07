import config
import pandas as pd
import tensorflow as tf


def load_data():

    # Read CSV files
    df_train = pd.read_csv(config.TRAIN_CSV, header=None)
    df_test = pd.read_csv(config.TEST_CSV, header=None)

    # Using only numbers and capital letters
    df_train = df_train[df_train.iloc[:, 0] < 36]
    df_test = df_test[df_test.iloc[:, 0] < 36]

    # Labels
    y_train = df_train.iloc[:, 0].astype("int32")
    y_test = df_test.iloc[:, 0].astype("int32")

    # Images
    X_train = df_train.iloc[:, 1:]
    X_test = df_test.iloc[:, 1:]

    # Create tf datasets
    train_dataset = tf.data.Dataset.from_tensor_slices(
        (
            X_train.values,
            y_train.values
        )
    )

    test_dataset = tf.data.Dataset.from_tensor_slices(
        (
            X_test.values,
            y_test.values
        )
    )

    # Preprocessing
    def preprocess(image, label):

        image = tf.cast(image, tf.float32) / 255.0
        image = tf.reshape(image, (28, 28, 1))

        return image, label

    train_dataset = (
        train_dataset
        .map(preprocess, num_parallel_calls=tf.data.AUTOTUNE)
        .shuffle(10000)
        .batch(config.BATCH_SIZE)
        .prefetch(tf.data.AUTOTUNE)
    )

    test_dataset = (
        test_dataset
        .map(preprocess, num_parallel_calls=tf.data.AUTOTUNE)
        .batch(config.BATCH_SIZE)
        .prefetch(tf.data.AUTOTUNE)
    )

    return train_dataset, test_dataset

import random

def load_optuna_data():
    sample_size = config.OPTUNA_SAMPLE_SIZE

    # Load, filter, and sample
    df_train = pd.read_csv(config.TRAIN_CSV, header=None)
    df_train = df_train[df_train.iloc[:, 0] < 36]
    df_train = df_train.sample(n=sample_size, random_state=42)

    y_train = df_train.iloc[:, 0].astype("int32")
    X_train = df_train.iloc[:, 1:]

    train_dataset = tf.data.Dataset.from_tensor_slices((X_train.values, y_train.values))

    def preprocess(image, label):
        image = tf.cast(image, tf.float32) / 255.0
        image = tf.reshape(image, (28, 28, 1))
        return image, label

    train_dataset = (
        train_dataset
        .map(preprocess, num_parallel_calls=tf.data.AUTOTUNE)
        .shuffle(10000)
        .batch(config.BATCH_SIZE)
        .prefetch(tf.data.AUTOTUNE)
    )
    return train_dataset

def load_test_data():

    df_test = pd.read_csv(config.TEST_CSV, header=None)
    df_test = df_test[df_test.iloc[:, 0] < 36]

    y_test = df_test.iloc[:, 0].astype("int32")
    X_test = df_test.iloc[:, 1:]

    test_dataset = tf.data.Dataset.from_tensor_slices(
        (
            X_test.values,
            y_test.values
        )
    )

    def preprocess(image, label):

        image = tf.cast(image, tf.float32) / 255.0
        image = tf.reshape(image, (28, 28, 1))

        return image, label

    test_dataset = (
        test_dataset
        .map(preprocess, num_parallel_calls=tf.data.AUTOTUNE)
        .batch(config.BATCH_SIZE)
        .prefetch(tf.data.AUTOTUNE)
    )

    return test_dataset