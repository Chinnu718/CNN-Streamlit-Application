"""
CNN Image Classification (MNIST) and Streamlit Student Marks Calculator
Author: Chinmaya SD

Part A (train the CNN):  python Chinmaya_SD_CNN_Streamlit_Project.py
Part B (open the app):   streamlit run Chinmaya_SD_CNN_Streamlit_Project.py
Needs: tensorflow, streamlit, matplotlib, numpy

Reference for learning: Keras and Streamlit official documentation.
"""
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from streamlit import runtime

SUBJECTS = ["Maths", "Science", "English", "Programming", "AI and ML"]


# =====================================================
# PART A - CNN IMAGE CLASSIFICATION
# =====================================================
def show_images(images, titles, filename):
    """Plot up to 10 images in two rows and save the figure."""
    plt.figure(figsize=(10, 4.4))
    for i, (image, title) in enumerate(zip(images, titles)):
        plt.subplot(2, 5, i + 1)
        plt.imshow(image.squeeze(), cmap="gray")
        plt.title(title)
        plt.axis("off")
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.close()


def plot_history(history, metric, filename):
    """Plot training and validation values for each epoch."""
    epochs = range(1, len(history[metric]) + 1)
    plt.figure(figsize=(7, 3.5))
    plt.plot(epochs, history[metric], marker="o", label="Training")
    plt.plot(epochs, history["val_" + metric], marker="o", label="Validation")
    plt.title("Training and validation " + metric)
    plt.xlabel("Epoch")
    plt.ylabel(metric.title())
    plt.xticks(epochs)
    plt.legend()
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.close()


def run_cnn():
    from tensorflow import keras
    from tensorflow.keras import layers

    keras.utils.set_random_seed(42)

    # 1. Load and understand the data
    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
    print("Train:", x_train.shape, " Test:", x_test.shape)
    print("Classes:", np.unique(y_train))
    show_images(x_train[:10], [f"Label: {y}" for y in y_train[:10]], "samples.png")

    # 2. Preprocess: scale pixels to 0-1 and add a channel dimension.
    #    Labels stay as integers, so we use the "sparse" loss.
    x_train = x_train.astype("float32")[..., np.newaxis] / 255.0
    x_test = x_test.astype("float32")[..., np.newaxis] / 255.0

    # 3. Build and train the CNN
    model = keras.Sequential([
        keras.Input(shape=(28, 28, 1)),
        layers.Conv2D(32, 3, activation="relu"),
        layers.MaxPooling2D(),
        layers.Conv2D(64, 3, activation="relu"),
        layers.MaxPooling2D(),
        layers.Flatten(),
        layers.Dropout(0.5),
        layers.Dense(10, activation="softmax"),
    ])
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    model.summary()
    history = model.fit(x_train, y_train, epochs=8, batch_size=128,
                        validation_split=0.1, verbose=2).history
    plot_history(history, "accuracy", "accuracy.png")
    plot_history(history, "loss", "loss.png")

    # 4. Evaluate on test data
    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"Test accuracy: {test_acc:.4f}  Test loss: {test_loss:.4f}")

    # 5. Actual vs predicted labels
    predicted = model.predict(x_test, verbose=0).argmax(axis=1)
    print("Actual:   ", y_test[:10])
    print("Predicted:", predicted[:10])
    for name, mask in [("correct", predicted == y_test),
                       ("incorrect", predicted != y_test)]:
        idx = np.where(mask)[0][:10]
        titles = [f"Actual {y_test[i]} / Pred {predicted[i]}" for i in idx]
        show_images(x_test[idx], titles, name + ".png")
    print("Wrong predictions:", int((predicted != y_test).sum()))


# =====================================================
# PART B - STREAMLIT APP: STUDENT MARKS CALCULATOR
# =====================================================
def get_grade(percentage):
    for limit, grade in [(90, "A+"), (80, "A"), (70, "B"), (60, "C"), (40, "D")]:
        if percentage >= limit:
            return grade
    return "F"


def parse_marks(text):
    """Return marks as a number from 0 to 100, or None if invalid."""
    try:
        value = float(text)
    except ValueError:
        return None
    return value if 0 <= value <= 100 else None


def run_app():
    st.title("Student Marks Calculator")
    st.write("Enter your name and marks (0 to 100) for each subject, "
             "then click Calculate. The pass mark is 40 in every subject.")

    name = st.text_input("Student name")
    inputs = {subject: st.text_input(f"{subject} marks") for subject in SUBJECTS}

    if not st.button("Calculate"):
        return
    marks = {subject: parse_marks(text) for subject, text in inputs.items()}
    invalid = [subject for subject, value in marks.items() if value is None]
    if not name.strip():
        st.error("Please enter the student name.")
    elif invalid:
        st.error("Enter a number from 0 to 100 for: " + ", ".join(invalid))
    else:
        total = sum(marks.values())
        percentage = total / len(SUBJECTS)
        failed = [s for s, v in marks.items() if v < 40]

        st.subheader(f"Result for {name.strip()}")
        col1, col2, col3 = st.columns(3)
        col1.metric("Total", f"{total:g} / {len(SUBJECTS) * 100}")
        col2.metric("Percentage", f"{percentage:.1f}%")
        col3.metric("Grade", "F" if failed else get_grade(percentage))
        if failed:
            st.warning("Failed in: " + ", ".join(failed))
        else:
            st.success("Passed in all subjects.")
        st.bar_chart(marks)


if __name__ == "__main__":
    if runtime.exists():
        run_app()
    else:
        run_cnn()
