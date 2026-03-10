import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, accuracy_score
from model import build_model

def train():
    base_dir = 'dataset'
    model_dir = 'model'
    model_save_path = os.path.join(model_dir, 'defect_model.h5')
    
    if not os.path.exists(model_dir):
        os.makedirs(model_dir)
        
    if not os.path.exists(base_dir):
        print(f"Error: Dataset folder '{base_dir}' not found.")
        print("Please create it and add 'defective' and 'non_defective' subfolders with images.")
        return

    # Image Augmentation for Training
    train_datagen = ImageDataGenerator(
        rescale=1./255,           # Normalize pixel values
        rotation_range=20,        # Rotate images up to 20 degrees
        width_shift_range=0.2,    # Translate horizontally
        height_shift_range=0.2,   # Translate vertically
        horizontal_flip=True,     # Flip horizontally
        validation_split=0.2      # Use 20% of data for validation
    )

    print("Loading training data...")
    train_generator = train_datagen.flow_from_directory(
        base_dir,
        target_size=(224, 224),
        batch_size=32,
        class_mode='binary',
        subset='training'
    )

    print("Loading validation data...")
    validation_generator = train_datagen.flow_from_directory(
        base_dir,
        target_size=(224, 224),
        batch_size=32,
        class_mode='binary',
        subset='validation',
        shuffle=False # Very important to evaluate precision/recall efficiently
    )

    # Check if we have classes loaded
    if train_generator.samples == 0:
        print("No images found in the dataset folder. Make sure 'defective' and 'non_defective' folders contain images.")
        return

    # Build model
    model = build_model(input_shape=(224, 224, 3))
    model.summary()

    # Train model
    print("Starting training...")
    epochs = 10 # Adjust epochs based on your dataset availability
    history = model.fit(
        train_generator,
        epochs=epochs,
        validation_data=validation_generator
    )

    # Evaluate model performance
    print("Evaluating model...")
    val_loss, val_acc, val_precision, val_recall = model.evaluate(validation_generator)
    print(f"\nFinal Validation Accuracy: {val_acc:.4f}")
    print(f"Final Validation Precision: {val_precision:.4f}")
    print(f"Final Validation Recall: {val_recall:.4f}")

    # Generate complete classification report
    print("\nDetailed Classification Report:")
    true_labels = validation_generator.classes
    class_labels = list(validation_generator.class_indices.keys())
    
    # Predict on validation data
    predictions = model.predict(validation_generator)
    # Convert probabilities to binary class labels (0 or 1)
    predicted_labels = np.where(predictions > 0.5, 1, 0).flatten()
    
    print(classification_report(true_labels, predicted_labels, target_names=class_labels))

    # Save the trained model
    model.save(model_save_path)
    print(f"\nModel successfully trained and saved to '{model_save_path}'")
    print(f"Class indices mapping: {validation_generator.class_indices}")

if __name__ == '__main__':
    train()
