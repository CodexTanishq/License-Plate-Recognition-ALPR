from keras import layers, models, optimizers
import config


# def create_model(trial):

#     # Hyperparamter
#     filters1 = trial.suggest_categorical("filters1", [32, 64])
#     filters2 = trial.suggest_categorical("filters2", [64, 128])
#     kernel_size = trial.suggest_categorical("kernel_size", [3, 5])
#     dense_units = trial.suggest_categorical("dense_units", [64, 128, 256])
#     dropout = trial.suggest_float("dropout", 0.2, 0.5)
#     learning_rate = trial.suggest_float("learning_rate", 1e-4, 1e-2, log=True)

#     # main model
#     model = models.Sequential()

#     # Data Augmentation
#     model.add(layers.Input(shape=(config.IMAGE_SIZE, config.IMAGE_SIZE, 1)))
#     model.add(layers.RandomRotation(config.ROTATION_RANGE / 360.0))
#     model.add(layers.RandomTranslation(
#         height_factor=config.HEIGHT_SHIFT,
#         width_factor=config.WIDTH_SHIFT
#         )
#     )
#     model.add(layers.RandomZoom(
#         height_factor=(-config.ZOOM_RANGE, config.ZOOM_RANGE),
#         width_factor=(-config.ZOOM_RANGE, config.ZOOM_RANGE)
#         )
#     )

#     # CNN
#     model.add(
#         layers.Conv2D(
#             filters=filters1,
#             kernel_size=(kernel_size, kernel_size),
#             activation="relu",
#             padding="same"
#         )
#     )
#     model.add(layers.MaxPooling2D())
#     model.add(
#         layers.Conv2D(
#             filters=filters2,
#             kernel_size=(kernel_size, kernel_size),
#             activation="relu",
#             padding="same"
#         )
#     )
#     model.add(layers.MaxPooling2D())

#     # fully connected layer part of cnn
#     model.add(layers.Flatten())
#     model.add(
#         layers.Dense(
#             dense_units,
#             activation="relu"
#         )
#     )
#     model.add(layers.Dropout(dropout))
#     model.add(
#         layers.Dense(
#             config.NUM_CLASSES,
#             activation="softmax"
#         )
#     )

#     optimizer = optimizers.Adam(learning_rate=learning_rate)

#     model.compile(
#         optimizer=optimizer,
#         loss="sparse_categorical_crossentropy",
#         metrics=["accuracy"]
#     )

#     return model


def create_best_model():

    #Best hyperparameter values found from optuna study
    filters1 = 64
    filters2 = 128
    kernel_size = 5
    dense_units = 128
    dropout = 0.4245159898069851
    learning_rate = 0.0002666213982302411

    model = models.Sequential()

    # Data Augmentation
    model.add(layers.Input(shape=(config.IMAGE_SIZE, config.IMAGE_SIZE, 1)))
    model.add(layers.RandomRotation(config.ROTATION_RANGE / 360.0))
    model.add(layers.RandomTranslation(
        height_factor=config.HEIGHT_SHIFT,
        width_factor=config.WIDTH_SHIFT
    )
)

    model.add(
        layers.RandomZoom(
            height_factor=(-config.ZOOM_RANGE, config.ZOOM_RANGE),
            width_factor=(-config.ZOOM_RANGE, config.ZOOM_RANGE)
        )
    )

    # CNN
    model.add(
        layers.Conv2D(
            filters=filters1,
            kernel_size=(kernel_size, kernel_size),
            activation="relu",
            padding="same"
        )
    )
    model.add(layers.MaxPooling2D())
    model.add(
        layers.Conv2D(
            filters=filters2,
            kernel_size=(kernel_size, kernel_size),
            activation="relu",
            padding="same"
        )
    )
    model.add(layers.MaxPooling2D())

    # fully connected layer part
    model.add(layers.Flatten())
    model.add(
        layers.Dense(
            dense_units,
            activation="relu"
        )
    )
    model.add(layers.Dropout(dropout))
    model.add(
        layers.Dense(
            config.NUM_CLASSES,
            activation="softmax"
        )
    )

    optimizer = optimizers.Adam(learning_rate=learning_rate)

    model.compile(
        optimizer=optimizer,
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model