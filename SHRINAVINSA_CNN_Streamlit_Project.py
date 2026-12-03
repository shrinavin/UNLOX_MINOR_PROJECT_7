"""
Unlox Academy — Minor Project Assignment
File 1: Combined Part A (CNN Image Classification) & Part B (Streamlit Application)
"""

import sys
import numpy as np

# PART A: CNN IMAGE CLASSIFICATION (MNIST HANDWRITTEN DIGITS)


def load_and_inspect_mnist():
    """Step 1: Load MNIST dataset """
    from tensorflow.keras.datasets import mnist

    (x_train, y_train), (x_test, y_test) = mnist.load_data()
    class_names = [str(digit) for digit in range(10)]

    print("=" * 65)
    print("PART A — STEP 1: DATASET DESCRIPTION & INSPECTION (MNIST)")
    print("=" * 65)
    print(f"Classes ({len(class_names)}): {class_names}")
    print(f"Training samples : {x_train.shape[0]} | Raw image shape: {x_train.shape[1:]}")
    print(f"Test samples     : {x_test.shape[0]} | Raw image shape: {x_test.shape[1:]}")
    print(f"Pixel value range: min={x_train.min()}, max={x_train.max()}, dtype={x_train.dtype}")
    return (x_train, y_train), (x_test, y_test), class_names


def preprocess_mnist(x_train, y_train, x_test, y_test):
    """Step 2: Normalize pixel values to [0, 1] """
    x_train_norm = x_train.astype("float32") / 255.0
    x_test_norm = x_test.astype("float32") / 255.0

    x_train_ready = np.expand_dims(x_train_norm, axis=-1)
    x_test_ready = np.expand_dims(x_test_norm, axis=-1)

    print("\n" + "=" * 65)
    print("PART A — STEP 2: PREPROCESSING")
    print("=" * 65)
    print(f"Processed train shape: {x_train_ready.shape}, dtype={x_train_ready.dtype}")
    print(f"Processed test shape : {x_test_ready.shape}, dtype={x_test_ready.dtype}")
    print(f"Normalized range     : [{x_train_ready.min():.1f}, {x_train_ready.max():.1f}]")
    print(f"Label format         : Integer class indices (0-9), shape={y_train.shape}")
    return x_train_ready, y_train, x_test_ready, y_test


def build_cnn_model(input_shape=(28, 28, 1), num_classes=10):
    """Step 3a: Build and compile a Convolutional Neural Network for MNIST."""
    from tensorflow.keras import layers, models

    model = models.Sequential(
        [
            layers.Input(shape=input_shape),
            layers.Conv2D(32, kernel_size=(3, 3), activation="relu", name="conv2d_1"),
            layers.MaxPooling2D(pool_size=(2, 2), name="maxpool_1"),
            layers.Conv2D(64, kernel_size=(3, 3), activation="relu", name="conv2d_2"),
            layers.MaxPooling2D(pool_size=(2, 2), name="maxpool_2"),
            layers.Flatten(name="flatten"),
            layers.Dense(64, activation="relu", name="dense_1"),
            layers.Dense(num_classes, activation="softmax", name="output_softmax"),
        ],
        name="MNIST_CNN_Classifier",
    )

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    print("\n" + "=" * 65)
    print("PART A — STEP 3: CNN MODEL ARCHITECTURE SUMMARY")
    print("=" * 65)
    model.summary()
    return model


def train_cnn_model(model, x_train, y_train, epochs=5, batch_size=64):
    """Step 3b: Train the CNN model with a 10% validation split."""
    print("\n" + "=" * 65)
    print("PART A — STEP 3B: MODEL TRAINING & VALIDATION")
    print("=" * 65)
    history = model.fit(
        x_train,
        y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=0.1,
        verbose=1,
    )
    return history


def evaluate_and_explain(model, x_test, y_test, class_names):
    """Last Steps : Evaluate on test set, show sample predictions, and explain results."""
    print("\n" + "=" * 65)
    print("PART A — STEP 4: TEST SET EVALUATION")
    print("=" * 65)
    test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)
    print(f"Test Loss     : {test_loss:.4f}")
    print(f"Test Accuracy : {test_accuracy * 100:.2f}%")

    # Predict classes on test data
    probabilities = model.predict(x_test, verbose=0)
    predicted_labels = np.argmax(probabilities, axis=1)

    correct_indices = np.where(predicted_labels == y_test)[0]
    incorrect_indices = np.where(predicted_labels != y_test)[0]

    print("\n" + "=" * 65)
    print("PART A — STEP 5: SAMPLE ACTUAL VS. PREDICTED LABELS")
    print("=" * 65)
    print(f"Total Correct Predictions  : {len(correct_indices)} / {len(y_test)}")
    print(f"Total Incorrect Predictions: {len(incorrect_indices)} / {len(y_test)}")

    print("\nSample Correct Predictions (First 5):")
    for idx in correct_indices[:5]:
        conf = probabilities[idx][predicted_labels[idx]] * 100
        print(
            f"  Test Index #{idx:<5d} | Actual: {class_names[y_test[idx]]} "
            f"| Predicted: {class_names[predicted_labels[idx]]} (Confidence: {conf:.2f}%)"
        )

    print("\nSample Incorrect Predictions (First 5):")
    for idx in incorrect_indices[:5]:
        conf = probabilities[idx][predicted_labels[idx]] * 100
        print(
            f"  Test Index #{idx:<5d} | Actual: {class_names[y_test[idx]]} "
            f"| Predicted: {class_names[predicted_labels[idx]]} (Confidence: {conf:.2f}%)"
        )

    print("\n" + "=" * 65)
    print("PART A — STEP 6: PLAIN-ENGLISH EXPLANATION OF RESULTS")
    print("=" * 65)
    print(
        f"The Convolutional Neural Network learned visual stroke patterns (edges, loops, "
        f"and curves) from 54,000 training images and validated on 6,000 images. On the "
        f"unseen 10,000-image test set, it achieved {test_accuracy * 100:.2f}% accuracy "
        f"(loss: {test_loss:.4f}). Almost all digits are classified accurately, while the "
        f"small number of errors occur on ambiguous or sloppily written digits (such as "
        f"a 4 resembling a 9, or a 5 resembling a 3)."
    )
    return test_loss, test_accuracy, predicted_labels


def run_part_a_pipeline():
    """Execute the complete Part A CNN workflow."""
    (x_train, y_train), (x_test, y_test), class_names = load_and_inspect_mnist()
    x_train_p, y_train_p, x_test_p, y_test_p = preprocess_mnist(
        x_train, y_train, x_test, y_test
    )
    model = build_cnn_model(input_shape=(28, 28, 1), num_classes=len(class_names))
    train_cnn_model(model, x_train_p, y_train_p, epochs=5, batch_size=64)
    evaluate_and_explain(model, x_test_p, y_test_p, class_names)


# PART B: STREAMLIT APPLICATION (STUDENT MARKS CALCULATOR)

def calculate_student_performance(subject_marks):
    """Compute total, percentage, grade, pass/fail status, and subject extremes."""
    total_obtained = sum(subject_marks.values())
    max_total = len(subject_marks) * 100
    percentage = (total_obtained / max_total) * 100.0

    # Pass condition: every subject must be >= 35 marks
    failed_subjects = [subj for subj, mark in subject_marks.items() if mark < 35]
    passed = len(failed_subjects) == 0

    if not passed:
        grade = "F (Fail)"
    elif percentage >= 90:
        grade = "A+ (Outstanding)"
    elif percentage >= 80:
        grade = "A (Excellent)"
    elif percentage >= 70:
        grade = "B (Very Good)"
    elif percentage >= 60:
        grade = "C (Good)"
    elif percentage >= 50:
        grade = "D (Satisfactory)"
    else:
        grade = "F (Fail)"

    highest_subject = max(subject_marks.items(), key=lambda item: item[1])
    lowest_subject = min(subject_marks.items(), key=lambda item: item[1])

    return {
        "total_obtained": total_obtained,
        "max_total": max_total,
        "percentage": percentage,
        "grade": grade,
        "passed": passed,
        "failed_subjects": failed_subjects,
        "highest_subject": highest_subject,
        "lowest_subject": lowest_subject,
    }


def run_part_b_streamlit_app():
    """Render the Streamlit Student Marks Calculator with input validation."""
    import streamlit as st

    st.set_page_config(page_title="Student Marks Calculator", layout="centered")

    # 1. Clear Title
    st.title("Student Marks & Grade Calculator")
    st.markdown(
        "**Instructions:** Enter the student's name and marks obtained (out of 100) "
        "for each subject below, then click **Calculate Result** to view the total score, "
        "percentage, grade, and subject-wise summary."
    )
    st.divider()

    # 2. User Inputs
    st.subheader("1. Enter Student Details & Subject Marks")
    student_name = st.text_input("Student Full Name", placeholder="e.g., Ananya Sharma")

    subjects = ["Mathematics", "Physics", "Chemistry", "Computer Science", "English"]
    subject_marks = {}

    col1, col2 = st.columns(2)
    for idx, subject in enumerate(subjects):
        target_col = col1 if idx % 2 == 0 else col2
        with target_col:
            subject_marks[subject] = st.number_input(
                f"{subject} (0 - 100)",
                min_value=-10.0,
                max_value=150.0,
                value=75.0,
                step=1.0,
                key=f"mark_{subject}",
            )

    # 3.Basic Invalid-Input Handling
    if st.button("Calculate Result", type="primary"):
        cleaned_name = student_name.strip()

        # Validate student name
        if not cleaned_name:
            st.error("Invalid Input: Please enter the student's name before calculating.")
            return

        # Validate marks range [0, 100]
        invalid_entries = [
            f"{subj} ({mark})" for subj, mark in subject_marks.items() if mark < 0 or mark > 100
        ]
        if invalid_entries:
            st.error(
                "Invalid Input: Marks must be between 0 and 100. Please correct: "
                + ", ".join(invalid_entries)
            )
            return

        # Perform calculation
        results = calculate_student_performance(subject_marks)

        # 4. Understandable Output
        st.divider()
        st.subheader(f"2. Academic Result Summary — {cleaned_name}")

        m1, m2, m3 = st.columns(3)
        m1.metric("Total Marks", f"{results['total_obtained']:.1f} / {results['max_total']}")
        m2.metric("Percentage", f"{results['percentage']:.2f}%")
        m3.metric("Final Grade", results["grade"])

        if results["passed"]:
            st.success(f"Result Status: PASS — {cleaned_name} cleared all subjects.")
        else:
            st.warning(
                f"Result Status: FAIL — Scored below 35 in: {', '.join(results['failed_subjects'])}."
            )

        st.write(
            f"**Highest Scoring Subject:** {results['highest_subject'][0]} "
            f"({results['highest_subject'][1]:.1f}/100)  \n"
            f"**Lowest Scoring Subject:** {results['lowest_subject'][0]} "
            f"({results['lowest_subject'][1]:.1f}/100)"
        )

        table_rows = [
            "| Subject | Marks Obtained | Max Marks | Status |",
            "| --- | ---: | ---: | --- |",
        ]
        table_rows.extend(
            f"| {subject} | {mark:.1f} | 100 | {'Pass' if mark >= 35 else 'Fail'} |"
            for subject, mark in subject_marks.items()
        )
        st.markdown("\n".join(table_rows))


# ENTRY POINT CONTROLLER

if __name__ == "__main__":
    if "--part-a" in sys.argv:
        run_part_a_pipeline()
    else:
        run_part_b_streamlit_app()