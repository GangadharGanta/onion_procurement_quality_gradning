from pathlib import Path
import json
import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

BASE_DIR = Path(__file__).resolve().parent
DATA = BASE_DIR / "data" / "split"
MODEL_DIR = BASE_DIR / "models"
OUT_DIR = BASE_DIR / "outputs"
IMG_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS = int(os.getenv("EPOCHS", "8"))
SEED = 42
MODEL_DIR.mkdir(exist_ok=True)
OUT_DIR.mkdir(exist_ok=True)

tf.keras.utils.set_random_seed(SEED)

def load_data():
    train = tf.keras.utils.image_dataset_from_directory(
        DATA / "train", image_size=IMG_SIZE, batch_size=BATCH_SIZE,
        label_mode="int", shuffle=True, seed=SEED)
    val = tf.keras.utils.image_dataset_from_directory(
        DATA / "val", image_size=IMG_SIZE, batch_size=BATCH_SIZE,
        label_mode="int", shuffle=False)
    test = tf.keras.utils.image_dataset_from_directory(
        DATA / "test", image_size=IMG_SIZE, batch_size=BATCH_SIZE,
        label_mode="int", shuffle=False)
    classes = train.class_names
    if len(classes) != 3:
        raise ValueError(f"Expected exactly 3 class folders, found {classes}")
    if val.class_names != classes or test.class_names != classes:
        raise ValueError("Train/val/test class folder names must match exactly.")
    autotune = tf.data.AUTOTUNE
    return (train.prefetch(autotune), val.prefetch(autotune),
            test.prefetch(autotune), classes)

def augmentation():
    return tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.08),
        tf.keras.layers.RandomZoom(0.10),
        tf.keras.layers.RandomContrast(0.10),
    ], name="augmentation")

def build_small_cnn(num_classes):
    inputs = tf.keras.Input(shape=(*IMG_SIZE, 3))
    x = augmentation()(inputs)
    x = tf.keras.layers.Rescaling(1./255)(x)
    for filters in (32, 64, 128):
        x = tf.keras.layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
        x = tf.keras.layers.MaxPooling2D()(x)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.30)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs, name="small_cnn")
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model

def build_mobilenet(num_classes):
    inputs = tf.keras.Input(shape=(*IMG_SIZE, 3))
    x = augmentation()(inputs)
    # Equivalent to mobilenet_v2.preprocess_input ([0, 255] -> [-1, 1]) using a pure Keras layer.
    x = tf.keras.layers.Rescaling(1.0 / 127.5, offset=-1.0, name="mobilenet_rescale")(x)
    try:
        backbone = tf.keras.applications.MobileNetV2(
            input_shape=(*IMG_SIZE, 3), include_top=False, weights="imagenet")
        weights_source = "imagenet"
    except Exception as exc:
        print(f"WARNING: Could not load ImageNet weights ({exc}); falling back to random initialization.")
        backbone = tf.keras.applications.MobileNetV2(
            input_shape=(*IMG_SIZE, 3), include_top=False, weights=None)
        weights_source = "random_init"
    backbone.trainable = weights_source != "imagenet"
    x = backbone(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.30)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs, name=f"mobilenetv2_{weights_source}")
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model

def plot_history(history, name):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(history.history.get("accuracy", []), label="train accuracy")
    axes[0].plot(history.history.get("val_accuracy", []), label="validation accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].set_title(f"{name}: accuracy")
    axes[0].legend()

    axes[1].plot(history.history.get("loss", []), label="train loss")
    axes[1].plot(history.history.get("val_loss", []), label="validation loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].set_title(f"{name}: loss")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(OUT_DIR / f"{name}_training_curve.png", dpi=150)
    plt.close(fig)

def evaluate_model(model, test_ds, classes, name):
    y_true, y_prob, images = [], [], []
    for batch_images, batch_labels in test_ds:
        probs = model.predict(batch_images, verbose=0)
        y_prob.extend(probs)
        y_true.extend(batch_labels.numpy().tolist())
        images.extend(batch_images.numpy())
    y_true = np.array(y_true, dtype=int)
    y_prob = np.array(y_prob)
    y_pred = y_prob.argmax(axis=1)
    report = classification_report(y_true, y_pred, labels=list(range(len(classes))),
                                   target_names=classes, output_dict=True, zero_division=0)
    with open(OUT_DIR / f"{name}_classification_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(classes))))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=classes)
    fig, ax = plt.subplots(figsize=(7, 6))
    disp.plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
    ax.set_title(f"{name} — test confusion matrix")
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"{name}_confusion_matrix.png", dpi=150)
    plt.close(fig)

    # Gallery of errors, capped at 20 images.
    mistakes = np.where(y_true != y_pred)[0][:20]
    if len(mistakes):
        cols = 4
        rows = int(np.ceil(len(mistakes) / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(12, 3 * rows))
        axes = np.array(axes).reshape(-1)
        for ax in axes:
            ax.axis("off")
        for ax, idx in zip(axes, mistakes):
            ax.imshow(np.clip(images[idx] / 255.0, 0, 1))
            ax.set_title(f"True: {classes[y_true[idx]]}\nPred: {classes[y_pred[idx]]}")
            ax.axis("off")
        fig.suptitle(f"{name} — misclassified test images")
        fig.tight_layout()
        fig.savefig(OUT_DIR / f"{name}_misclassified.png", dpi=150)
        plt.close(fig)
    else:
        (OUT_DIR / f"{name}_misclassified.txt").write_text(
            "No misclassified test images in this run.\n", encoding="utf-8")
    return {
        "model": name,
        "test_accuracy": float(np.mean(y_true == y_pred)),
        "macro_f1": float(report["macro avg"]["f1-score"]),
        "test_images": int(len(y_true)),
    }

def collect_split_counts(classes):
    summary = {}
    for split in ("train", "val", "test"):
        split_dir = DATA / split
        summary[split] = {
            cls: sum(1 for p in (split_dir / cls).iterdir() if p.is_file())
            for cls in classes
        }
    return summary


def main():
    for split in ("train", "val", "test"):
        if not (DATA / split).exists():
            raise SystemExit(f"Missing {DATA / split}. Run: python split_dataset.py")
    train_ds, val_ds, test_ds, classes = load_data()
    (MODEL_DIR / "class_names.json").write_text(json.dumps(classes, indent=2), encoding="utf-8")
    split_counts = collect_split_counts(classes)
    (OUT_DIR / "dataset_summary.json").write_text(json.dumps(split_counts, indent=2), encoding="utf-8")
    summaries = []

    experiments = [
        ("small_cnn", build_small_cnn),
        ("mobilenetv2", build_mobilenet),
    ]
    for name, builder in experiments:
        print(f"\n===== Training {name} =====")
        model = builder(len(classes))
        callbacks = [
            tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3,
                                             restore_best_weights=True),
            tf.keras.callbacks.ModelCheckpoint(
                MODEL_DIR / f"{name}.keras", monitor="val_loss",
                save_best_only=True, verbose=1),
        ]
        history = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS,
                            callbacks=callbacks)
        plot_history(history, name)
        best_model = tf.keras.models.load_model(MODEL_DIR / f"{name}.keras")
        summary = evaluate_model(best_model, test_ds, classes, name)
        summary["epochs_trained"] = len(history.history.get("loss", []))
        summary["architecture_name"] = best_model.name
        summaries.append(summary)
        print(f"{name} test accuracy: {summary['test_accuracy']:.4f}; "
              f"macro F1: {summary['macro_f1']:.4f}")

    summaries.sort(key=lambda x: x["macro_f1"], reverse=True)
    (OUT_DIR / "model_comparison.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    print("\n===== Comparison (ranked by test macro-F1) =====")
    for row in summaries:
        print(f"{row['model']}: accuracy={row['test_accuracy']:.4f}, "
              f"macro-F1={row['macro_f1']:.4f}, n={row['test_images']}")
    print("\nSaved metrics/plots in outputs/. Choose a model based on test metrics and error analysis.")
    print("Do not treat this test score as proof of real-world procurement performance.")

if __name__ == "__main__":
    main()
