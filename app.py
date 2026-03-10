import os
import numpy as np
from flask import Flask, request, render_template, jsonify
from werkzeug.utils import secure_filename
import tensorflow as tf
from image_preprocessing import preprocess_image

app = Flask(__name__)

# Configurations
UPLOAD_FOLDER = 'uploads'
MODEL_PATH = os.path.join('model', 'defect_model.h5')
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Load model globally if it exists so we don't load it per request
model = None
if os.path.exists(MODEL_PATH):
    model = tf.keras.models.load_model(MODEL_PATH)
    print(f"Model loaded successfully from {MODEL_PATH}")
else:
    print(f"Warning: Model not found at {MODEL_PATH}. Please train the model first.")

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/', methods=['GET'])
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    global model
    
    # Ensure model is active (in case it was trained after the flask app started)
    if model is None:
        if os.path.exists(MODEL_PATH):
            model = tf.keras.models.load_model(MODEL_PATH)
        else:
            return jsonify({'error': 'Model not trained yet. Please run python train_model.py first.'})

    if 'file' not in request.files:
        return jsonify({'error': 'No file part attached.'})
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file.'})
    
    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        try:
            # Preprocess the uploaded image
            processed_img = preprocess_image(filepath, target_size=(224, 224))
            
            # Predict expects a batch of images, so we expand dimensions
            # (224, 224, 3) -> (1, 224, 224, 3)
            processed_img_batch = np.expand_dims(processed_img, axis=0)
            
            # Make prediction
            prediction_prob = model.predict(processed_img_batch)[0][0]
            
            # In our training set (using flow_from_directory), classes are sorted alphanumerically.
            # folder 'defective' -> 0, 'non_defective' -> 1
            if prediction_prob >= 0.5:
                result_class = 'Non-Defective'
                confidence = float(prediction_prob) * 100
            else:
                result_class = 'Defective'
                confidence = float(1.0 - prediction_prob) * 100
                
            return jsonify({
                'prediction': result_class,
                'confidence': f"{confidence:.2f}%"
            })
            
        except Exception as e:
            return jsonify({'error': f'Error during prediction: {str(e)}'})
        finally:
            # Clean up the uploaded file to save space
            if os.path.exists(filepath):
                os.remove(filepath)
                
    return jsonify({'error': 'Invalid file format. Please upload a PNG, JPG, or JPEG image.'})

if __name__ == '__main__':
    print("Starting Visual Defect Detection System...")
    app.run(debug=True, port=5000)
