import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image

class PneumoniaDetector:
    def __init__(self, stage1_path, stage2_path):
        self.stage1_model = tf.keras.models.load_model(stage1_path)
        self.stage2_model = tf.keras.models.load_model(stage2_path)
        self.stage1_classes = ['chest_xray', 'other_xray', 'non_xray']
        self.stage2_classes = ['normal', 'pneumonia']

    def preprocess_image(self, img_path):
        img = image.load_img(img_path, target_size=(224, 224))
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        return img_array / 255.0

    def predict(self, img_path):
        img_array = self.preprocess_image(img_path)
        
        # Stage 1: Classification
        s1_pred = self.stage1_model.predict(img_array)[0]
        s1_class_idx = np.argmax(s1_pred)
        s1_class = self.stage1_classes[s1_class_idx]
        s1_conf = s1_pred[s1_class_idx]
        
        if s1_class != 'chest_xray':
            return {
                "stage1": s1_class,
                "stage1_confidence": float(s1_conf),
                "valid": False,
                "message": "Invalid Image: Not a chest X-ray."
            }
        
        # Stage 2: Detection
        s2_pred = self.stage2_model.predict(img_array)[0][0]
        # Assuming binary sigmoid output: > 0.5 is pneumonia
        s2_class = 'pneumonia' if s2_pred > 0.5 else 'normal'
        s2_conf = s2_pred if s2_class == 'pneumonia' else 1 - s2_pred
        
        return {
            "stage1": s1_class,
            "stage1_confidence": float(s1_conf),
            "stage2": s2_class,
            "stage2_confidence": float(s2_conf),
            "valid": True
        }

if __name__ == "__main__":
    # Example usage
    # detector = PneumoniaDetector('stage1.h5', 'stage2.h5')
    # result = detector.predict('test_image.jpg')
    # print(result)
    print("Prediction class ready.")
