import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2

def build_model(num_classes, input_shape=(224, 224, 3)):
    """
    Builds a transfer learning model using MobileNetV2 as the base.
    MobileNetV2 is lightweight and efficient for this task.
    """
    # Load pretrained MobileNetV2 without the top classification layer
    base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=input_shape)
    
    # Freeze the base model to preserve learned features
    base_model.trainable = False
    
    model = models.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.2),
        layers.Dense(num_classes, activation='softmax' if num_classes > 2 else 'sigmoid')
    ])
    
    # Compile the model
    loss = 'categorical_crossentropy' if num_classes > 2 else 'binary_crossentropy'
    model.compile(optimizer='adam', loss=loss, metrics=['accuracy'])
    
    return model

if __name__ == "__main__":
    # Example: Stage 1 model (3 classes)
    model1 = build_model(num_classes=3)
    model1.summary()
    
    # Example: Stage 2 model (2 classes)
    model2 = build_model(num_classes=1) # Using sigmoid for binary
    model2.summary()
