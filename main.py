


import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf

from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay



SEED = 42
keras.utils.set_random_seed(SEED)



IMG_SIZE = (128, 128)
BATCH_SIZE = 64
EPOCHS = 10
AUTOTUNE = tf.data.AUTOTUNE



print("TensorFlow version:", tf.__version__)

gpus = tf.config.list_physical_devices("GPU")

print("GPUs found:", len(gpus))
print("GPU is ON" if gpus else "No GPU - turn it on in Kaggle Settings > Accelerator > GPU")



# Check available datasets in Kaggle
print("Inside /kaggle/input:",
      os.listdir("/kaggle/input") if os.path.exists("/kaggle/input")
      else "Not on Kaggle")

# Six image classes
SCENES = {
    "buildings", "forest", "glacier",
    "mountain", "sea", "street"
}

def find_folder(name):
    """
    Find the folder called name that directly
    contains all six image class folders.
    """

    for root in ["/kaggle/input", "."]:

        if not os.path.exists(root):
            continue

        for path, subfolders, _ in os.walk(root, followlinks=True):

            if (os.path.basename(path) == name
                    and SCENES.issubset(set(subfolders))):
                return path

    raise FileNotFoundError(
        f"Could not find {name}. "
        "Please click 'Add Input' and add the Intel Image Classification dataset."
    )

# Find training and testing folders
TRAIN_DIR = find_folder("seg_train")
TEST_DIR = find_folder("seg_test")

# Display folder locations and classes
print("\nTrain folder:", TRAIN_DIR)
print("Train classes:", sorted(os.listdir(TRAIN_DIR)))

print("\nTest folder:", TEST_DIR)
print("Test classes:", sorted(os.listdir(TEST_DIR)))



# Load training dataset (90% of training images)
train_ds = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    validation_split=0.1,
    subset="training",
    seed=SEED
)

# Load validation dataset (10% of training images)
val_ds = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    validation_split=0.1,
    subset="validation",
    seed=SEED
)

# Load test dataset
# shuffle=False keeps the test images in the same order
test_ds = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False
)


class_names = train_ds.class_names
NUM_CLASSES = len(class_names)

print("\nClass names:", class_names)
print("Number of classes:", NUM_CLASSES)



test_counts = pd.Series(
    [
        os.path.basename(os.path.dirname(p))
        for p in test_ds.file_paths
    ]
).value_counts().sort_index()

print("\nTest images per class:")
print(test_counts.to_string())



print("\nTraining images:", len(train_ds.file_paths))
print("Validation images:", len(val_ds.file_paths))
print("Testing images:", len(test_ds.file_paths))



# Get one batch of training images and labels
images, labels = next(iter(train_ds))

# Select 9 random images
num_images = min(9, len(images))
pick = np.random.choice(len(images), num_images, replace=False)

# Display images
plt.figure(figsize=(10, 10))

for k, i in enumerate(pick):
    plt.subplot(3, 3, k + 1)

    plt.imshow(images[i].numpy().astype("uint8"))

    plt.title(class_names[int(labels[i])], fontsize=13)
    plt.axis("off")

plt.suptitle("9 Random Training Images", fontsize=15)
plt.tight_layout()
plt.show()



print(
    "Pixel values before scaling:",
    "min =", float(tf.reduce_min(images)),
    ", max =", float(tf.reduce_max(images))
)



# Prefetch prepares the next batch while the current batch is processing
train_ds = train_ds.prefetch(AUTOTUNE)
val_ds = val_ds.prefetch(AUTOTUNE)
test_ds = test_ds.prefetch(AUTOTUNE)




# Keep test images in their original order
test_images = np.concatenate([
    x.numpy().astype("uint8") for x, _ in test_ds
])

test_labels = np.concatenate([
    y.numpy() for _, y in test_ds
])

print("Test images:", test_images.shape)
print("Test labels:", test_labels.shape)



def plot_history(history, title):
    """Plot training and validation accuracy and loss."""

    h = history.history

    acc_key = next(
        (k for k in ["accuracy", "acc"] if k in h), None
    )

    val_acc_key = next(
        (k for k in ["val_accuracy", "val_acc"] if k in h), None
    )

    if acc_key is None or val_acc_key is None:
        raise ValueError("Accuracy metrics are missing from training history.")

    epochs = range(1, len(h[acc_key]) + 1)

    plt.figure(figsize=(13, 4.5))

    # Accuracy plot
    plt.subplot(1, 2, 1)
    plt.plot(epochs, h[acc_key], "o-", label="Training accuracy")
    plt.plot(epochs, h[val_acc_key], "o-", label="Validation accuracy")
    plt.title(f"{title} - Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.xticks(list(epochs))
    plt.legend()
    plt.grid(alpha=0.3)

    # Loss plot
    plt.subplot(1, 2, 2)
    plt.plot(epochs, h["loss"], "o-", label="Training loss")
    plt.plot(epochs, h["val_loss"], "o-", label="Validation loss")
    plt.title(f"{title} - Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.xticks(list(epochs))
    plt.legend()
    plt.grid(alpha=0.3)

    plt.tight_layout()
    plt.show()




def show_predictions(indices, preds, title):
    """Display test images with true and predicted labels."""

    rows = int(np.ceil(len(indices) / 3))

    plt.figure(figsize=(12, 4 * rows))

    for k, i in enumerate(indices):

        plt.subplot(rows, 3, k + 1)
        plt.imshow(test_images[i])

        true_name = class_names[int(test_labels[i])]
        pred_name = class_names[int(preds[i])]

        plt.title(
            f"True: {true_name}\nPredicted: {pred_name}",
            color="green" if true_name == pred_name else "red",
            fontsize=12
        )

        plt.axis("off")

    plt.suptitle(title, fontsize=14)
    plt.tight_layout()
    plt.show()



def epoch_summary(history, name):

    h = history.history

    acc_key = next(
        (k for k in ["accuracy", "acc"] if k in h), None
    )

    val_acc_key = next(
        (k for k in ["val_accuracy", "val_acc"] if k in h), None
    )

    if acc_key is None or val_acc_key is None:
        raise ValueError("Accuracy metrics are missing.")

    best_epoch = int(np.argmax(h[val_acc_key])) + 1

    gap = (
        h[acc_key][-1] - h[val_acc_key][-1]
    ) * 100

    print(f"\n{name}:")
    print(
        f"Best validation accuracy: "
        f"{max(h[val_acc_key]):.2%} at epoch {best_epoch}"
    )

    print(
        f"Last epoch -> Training accuracy: {h[acc_key][-1]:.2%}, "
        f"Validation accuracy: {h[val_acc_key][-1]:.2%}"
    )

    print(
        f"Gap (training - validation): {gap:.1f} percentage points"
    )

    print(
        f"Lowest validation loss: epoch "
        f"{int(np.argmin(h['val_loss'])) + 1}"
    )

    print(
        f"Last validation loss: {h['val_loss'][-1]:.3f}"
    )




if len(test_labels) < 6:
    raise ValueError("The test dataset must contain at least 6 images.")

SIX = np.random.default_rng(SEED).choice(
    len(test_labels), 6, replace=False
)

print("\nSix selected test image indices:", SIX)




cnn_model = keras.Sequential([

    # Input layer
    layers.Input(shape=(*IMG_SIZE, 3)),

    # Normalize pixel values from 0-255 to 0-1
    layers.Rescaling(1./255),

    # First Convolutional Block
    layers.Conv2D(32, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),

    # Second Convolutional Block
    layers.Conv2D(64, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),

    # Third Convolutional Layer
    layers.Conv2D(64, (3, 3), activation="relu"),

    # Flatten feature maps into a one-dimensional vector
    layers.Flatten(),

    # Dropout to reduce overfitting
    layers.Dropout(0.3),

    # Fully connected layer
    layers.Dense(64, activation="relu"),

    # Output layer: one score for each class
    layers.Dense(NUM_CLASSES)

], name="cnn_from_scratch")



cnn_model.compile(
    optimizer="adam",
    loss=keras.losses.SparseCategoricalCrossentropy(
        from_logits=True
    ),
    metrics=["accuracy"]
)




cnn_model.summary()




cnn_history = cnn_model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    verbose=2
)

print("\nCNN training completed successfully!")




plot_history(cnn_history, "CNN from scratch")



epoch_summary(cnn_history, "CNN from scratch")

cnn_test_loss, cnn_test_acc = cnn_model.evaluate(test_ds, verbose=0)
print(f"CNN test loss    : {cnn_test_loss:.4f}")
print(f"CNN test accuracy: {cnn_test_acc:.2%}")

cnn_preds = np.argmax(cnn_model.predict(test_ds, verbose=0), axis=1)
show_predictions(SIX, cnn_preds, "CNN from scratch - 6 test images")
cm = confusion_matrix(test_labels, cnn_preds)
fig, ax = plt.subplots(figsize=(7, 6))
ConfusionMatrixDisplay(cm, display_labels=class_names).plot(ax=ax, cmap="Blues", colorbar=False)
plt.title("CNN from scratch - confusion matrix (test set)")
plt.xticks(rotation=30); plt.tight_layout(); plt.show()

# Top 4 most common mistakes
mistakes = [(cm[i, j], class_names[i], class_names[j])
            for i in range(NUM_CLASSES) for j in range(NUM_CLASSES) if i != j]
print("Most common CNN mistakes (true -> predicted):")
for count, t, p in sorted(mistakes, reverse=True)[:4]:
    print(f"  {t:>9} -> {p:<9}: {count} images")

# Show 6 wrong predictions
wrong = np.where(cnn_preds != test_labels)[0]
print("Wrong CNN predictions on the test set:", len(wrong), "out of", len(test_labels))
if len(wrong) > 0:
    show_predictions(np.random.default_rng(1).choice(wrong, min(6, len(wrong)), replace=False), cnn_preds,
                     "CNN from scratch - some wrong predictions")
base_model = keras.applications.MobileNetV2(
    input_shape=(*IMG_SIZE, 3), include_top=False, weights="imagenet")
base_model.trainable = False                    # freeze all pretrained layers

inputs = keras.Input(shape=(*IMG_SIZE, 3))
x = keras.applications.mobilenet_v2.preprocess_input(inputs)   # 0-255 -> -1..1 (NOT Rescaling 1/255)
x = base_model(x, training=False)               # frozen feature extractor
x = layers.GlobalAveragePooling2D()(x)          # 4x4x1280 -> 1280 numbers
x = layers.Dropout(0.2)(x)
outputs = layers.Dense(NUM_CLASSES)(x)          # new output layer: 6 classes
mobilenet_model = keras.Model(inputs, outputs, name="mobilenetv2_transfer")

mobilenet_model.compile(
    optimizer="adam",
    loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=["accuracy"])

def count_trainable(model):
    return int(sum(np.prod(w.shape) for w in model.trainable_weights))

mobilenet_model.summary()
mobilenet_history = mobilenet_model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS, verbose=2)
plot_history(mobilenet_history, "MobileNetV2 (frozen)")
epoch_summary(mobilenet_history, "MobileNetV2 (frozen)")
mob_test_loss, mob_test_acc = mobilenet_model.evaluate(test_ds, verbose=0)
mob_preds = np.argmax(mobilenet_model.predict(test_ds, verbose=0), axis=1)

print(f"MobileNetV2 test loss    : {mob_test_loss:.4f}")
print(f"MobileNetV2 test accuracy: {mob_test_acc:.2%}")
print()
print(f"MobileNetV2 total parameters    : {mobilenet_model.count_params():,}")
print(f"MobileNetV2 trainable parameters: {count_trainable(mobilenet_model):,}   (= 1280 x 6 weights + 6 biases)")
print(f"CNN trainable parameters        : {count_trainable(cnn_model):,}")
show_predictions(SIX, mob_preds, "MobileNetV2 - 6 test images")
cnn_ep1 = cnn_history.history["val_accuracy"][0]
mob_ep1 = mobilenet_history.history["val_accuracy"][0]
print(f"Validation accuracy after epoch 1 -> CNN: {cnn_ep1:.2%} | MobileNetV2: {mob_ep1:.2%}")
print(f"MobileNetV2 is {(mob_ep1 - cnn_ep1) * 100:.1f} percentage points higher after just one epoch")
results = pd.DataFrame({
    "Model": ["CNN from scratch", "MobileNetV2 (frozen)"],
    "Test accuracy (%)": [round(cnn_test_acc * 100, 2), round(mob_test_acc * 100, 2)],
    "Total parameters": [f"{cnn_model.count_params():,}", f"{mobilenet_model.count_params():,}"],
    "Trainable parameters": [f"{count_trainable(cnn_model):,}", f"{count_trainable(mobilenet_model):,}"],
    "Best val. accuracy (%)": [round(max(cnn_history.history["val_accuracy"]) * 100, 2),
                               round(max(mobilenet_history.history["val_accuracy"]) * 100, 2)],
})
results
names = ["CNN from scratch", "MobileNetV2 (frozen)"]
scores = [cnn_test_acc * 100, mob_test_acc * 100]

plt.figure(figsize=(7, 5))
bars = plt.bar(names, scores, color=["#4C72B0", "#55A868"], width=0.5)
for bar, s in zip(bars, scores):
    plt.text(bar.get_x() + bar.get_width() / 2, s + 1, f"{s:.2f}%", ha="center", fontsize=12, fontweight="bold")
plt.ylim(0, 105)
plt.ylabel("Test accuracy (%)")
plt.title("Test accuracy: CNN vs MobileNetV2")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout(); plt.show()
ep = range(1, EPOCHS + 1)
plt.figure(figsize=(9, 5))
plt.plot(ep, cnn_history.history["val_accuracy"], "o-", label="CNN from scratch")
plt.plot(ep, mobilenet_history.history["val_accuracy"], "s-", label="MobileNetV2 (frozen)")
plt.xlabel("Epoch"); plt.ylabel("Validation accuracy"); plt.xticks(ep)
plt.title("Validation accuracy per epoch")
plt.legend(); plt.grid(alpha=0.3)
plt.tight_layout(); plt.show()
both_wrong = np.where((cnn_preds != test_labels) & (mob_preds != test_labels))[0]
print("Test images that both models got wrong:", len(both_wrong), "out of", len(test_labels))

pick = np.random.default_rng(SEED).choice(both_wrong, min(3, len(both_wrong)), replace=False) if len(both_wrong) else []
plt.figure(figsize=(13, 5))
for k, i in enumerate(pick):  # (empty only if there are no shared mistakes)
    plt.subplot(1, 3, k + 1)
    plt.imshow(test_images[i])
    plt.title(f"True: {class_names[test_labels[i]]}\n"
              f"CNN: {class_names[cnn_preds[i]]} | MobileNetV2: {class_names[mob_preds[i]]}",
              color="red", fontsize=11)
    plt.axis("off")
plt.suptitle("Images both models predicted wrongly", fontsize=14)
plt.tight_layout(); plt.show()
