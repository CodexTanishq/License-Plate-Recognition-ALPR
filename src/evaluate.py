import config
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report

# Load the model
model = tf.keras.models.load_model("models/best_emnist_cnn.keras")

# read the test data
df = pd.read_csv(config.TEST_CSV, header=None)

y_true = df.iloc[:, 0].values

X_test = (df.iloc[:, 1:].values.astype(np.float32)/ 255.0)

X_test = X_test.reshape(-1, 28, 28, 1)

# main predictions
predictions = model.predict(X_test, batch_size=256, verbose=1)
y_pred = np.argmax(predictions, axis=1)

accuracy = np.mean(y_pred == y_true)
print(f"\nAccuracy : {accuracy:.2f}\n")


print(classification_report(y_true, y_pred))
cm = confusion_matrix(y_true, y_pred, normalize="true")
fig, ax = plt.subplots(figsize=(20,20))
disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot(
    cmap="Blues",
    values_format=".2f",
    xticks_rotation="vertical",
    ax=ax,
    colorbar=True
)
plt.title("Normalized Confusion Matrix")
plt.savefig("Normalized_confusion_matrix.png", dpi=500, bbox_inches="tight")
plt.show()

# finding the major confusions means those which occured max times
cm_counts = confusion_matrix(y_true, y_pred)

pairs = []

for i in range(cm_counts.shape[0]):
    for j in range(cm_counts.shape[1]):
        if i != j and cm_counts[i, j] > 0:
            pairs.append((cm_counts[i, j], i, j))

pairs.sort(reverse=True)

print("\nTop 30 Confusions\n")

for count, true_label, pred_label in pairs[:30]:
    print(
        f"True: {true_label:2d}  "
        f"Pred: {pred_label:2d}  "
        f"Count: {count}"
    )

# Wrong predicts
wrong = np.where(y_true != y_pred)[0]
plt.figure(figsize=(15,15))
for i in range(36):
    idx = wrong[i]
    plt.subplot(6,6,i+1)
    plt.imshow(X_test[idx].reshape(28,28), cmap="gray")
    plt.title(f"T:{y_true[idx]} P:{y_pred[idx]}", fontsize=8)
    plt.axis("off")

plt.tight_layout()
plt.savefig("wrong_predictions.png", dpi=300)
plt.show()