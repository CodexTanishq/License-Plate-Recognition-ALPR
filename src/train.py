import config
import dataset
import model
import utils

import pandas as pd
import tensorflow as tf
import keras
from keras.callbacks import EarlyStopping
import optuna
import os

# print("TensorFlow:", tf.__version__)
# print("GPUs:", tf.config.list_physical_devices("GPU"))

# # Load data
# optuna_train_dataset = dataset.load_optuna_data()
# test_dataset = dataset.load_test_data()

# os.makedirs("logs", exist_ok=True)

# # Optuna hyperparameter tuning
# def objective(trial):

#     print(f"\n>>> Trial {trial.number + 1}/{config.N_TRIALS}")

#     cnn = model.create_model(trial)

#     early_stopping = EarlyStopping(
#         monitor="val_loss",
#         patience=3,
#         restore_best_weights=True
#     )

#     history = cnn.fit(
#         optuna_train_dataset,
#         epochs=config.EPOCHS,
#         validation_data=(test_dataset,),
#         callbacks=[early_stopping],
#         verbose=1
#     )

#     history_df = pd.DataFrame(history.history)
#     history_df.insert(0, "epoch", range(1, len(history_df) + 1))

#     history_df.to_csv(
#         f"logs/trial_{trial.number + 1}.csv",
#         index=False
#     )

#     test_loss, test_acc = cnn.evaluate(
#         test_dataset,
#         verbose=0
#     )

#     print(f"\nValidation Accuracy : {test_acc:.2f}")

#     return test_acc

# # Run optuna study
# study = optuna.create_study(
#     direction="maximize"
# )

# study.optimize(
#     objective,
#     n_trials=config.N_TRIALS
# )

# # Results
# print(">>> BEST RESULT")

# print(f"Bestvalidation acc: {study.best_value:.4f}")

# print("\nBest Hyperparameters\n")

# for key, value in study.best_params.items():
#     print(f"{key} : {value}")

# best_trial = study.best_trial

cnn = model.create_best_model()

train_dataset, test_dataset = dataset.load_data()

early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=3,
    restore_best_weights=True
)

history = cnn.fit(
    train_dataset,
    epochs=config.EPOCHS,
    validation_data=(test_dataset,),
    callbacks=[early_stopping],
    verbose=1
)

test_loss, test_acc = cnn.evaluate(
    test_dataset,
    verbose=0
)

y_true = []
y_pred = []

for images, labels in test_dataset:

    predictions = cnn.predict(images, verbose=0)

    y_true.extend(labels.numpy())
    y_pred.extend(predictions.argmax(axis=1))

print(f"\nFinal Validation Accuracy : {test_acc:.2f}")

utils.plotAccuracyAndError(history)
utils.confusion_matrix(y_true, y_pred)

cnn.save("models/best_emnist_cnn.keras")

print("\nModel saved")