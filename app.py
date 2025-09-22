import os
from flask import Flask, request, render_template
from werkzeug.utils import secure_filename
from utils import preprocess_image_path, CLASS_NAMES
from tensorflow.keras.models import load_model
import numpy as np

UPLOAD_FOLDER = 'static/uploads'
ALLOWED_EXT = {'png','jpg','jpeg','bmp'}
MODEL_PATH = 'vn_food.h5'

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Load model
print("Loading model...")
model = load_model(MODEL_PATH)
print("Model loaded.")

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXT

@app.route('/', methods=['GET','POST'])
def index():
    filename = None
    result = None
    probs = None

    if request.method == 'POST':
        if 'file' in request.files:
            file = request.files['file']
            if file and allowed_file(file.filename):
                filename = secure_filename(file.filename)
                path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                file.save(path)

                # preprocess -> PCA vector -> predict
                x = preprocess_image_path(path)   # shape (1, n_components)
                preds = model.predict(x, verbose=0)[0]
                idx = int(np.argmax(preds))
                prob = float(np.max(preds))
                result = {"label": CLASS_NAMES[idx], "prob": round(prob*100,2)}
                probs = {CLASS_NAMES[i]: round(float(preds[i])*100,2) for i in range(len(CLASS_NAMES))}

    return render_template('index.html', filename=filename, result=result, probs=probs)

if __name__ == '__main__':
    app.run(debug=True)
