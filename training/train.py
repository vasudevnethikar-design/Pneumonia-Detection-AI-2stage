import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from model import build_model
import os

def train_stage(stage_num, num_classes, epochs=10):
    """
    Training pipeline for a specific stage.
    """
    base_path = f'dataset/stage{stage_num}'
    train_dir = os.path.join(base_path, 'train')
    val_dir = os.path.join(base_path, 'val')
    
    # Data Augmentation
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode='nearest'
    )
    
    val_datagen = ImageDataGenerator(rescale=1./255)
    
    # Generators
    class_mode = 'categorical' if num_classes > 2 else 'binary'
    train_generator = train_datagen.flow_from_directory(
        train_dir,
        target_size=(224, 224),
        batch_size=32,
        class_mode=class_mode
    )
    
    val_generator = val_datagen.flow_from_directory(
        val_dir,
        target_size=(224, 224),
        batch_size=32,
        class_mode=class_mode
    )
    
    # Build and Train
    model = build_model(num_classes if num_classes > 2 else 1)
    
    print(f"Starting training for Stage {stage_num}...")
    history = model.fit(
        train_generator,
        epochs=epochs,
        validation_data=val_generator
    )
    
    # Save model
    model_name = f'pneumonia_stage{stage_num}_model.h5'
    model.save(model_name)
    print(f"Model saved as {model_name}")
    
    return history

if __name__ == "__main__":
    # To run training, ensure dataset is populated
    # train_stage(1, 3)
    # train_stage(2, 2)
    print("Training script ready. Populate dataset/ and uncomment calls to train.")
