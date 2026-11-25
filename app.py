import os, json
import numpy as np
from flask import Flask, render_template, request
from werkzeug.utils import secure_filename
from PIL import Image

try:
    from ai_edge_litert.interpreter import Interpreter
except ImportError:
    import tensorflow as tf
    Interpreter = tf.lite.Interpreter

app = Flask(__name__)
UPLOAD_FOLDER = os.path.join("static", "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

interpreter = Interpreter(model_path="models/best_crop_model.tflite")
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

with open("remedies.json", "r", encoding="utf-8") as f:
    REMEDIES = json.load(f)

CLASS_NAMES = [
    "Banana_Healthy", "Banana_Sigatoka",
    "Coconut_Bud_Rot", "Coconut_Healthy",
    "Paddy_Blast", "Paddy_Healthy"
]

def predict_leaf(img_path):
    img = Image.open(img_path).convert("RGB").resize((224, 224))
    arr = np.expand_dims(np.array(img, dtype=np.float32) / 255.0, axis=0)
    interpreter.set_tensor(input_details[0]["index"], arr)
    interpreter.invoke()
    preds = interpreter.get_tensor(output_details[0]["index"])[0]
    idx = int(np.argmax(preds))
    return CLASS_NAMES[idx], round(float(preds[idx]) * 100, 2)

@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    image_url = None
    if request.method == "POST":
        file = request.files.get("file") or request.files.get("leaf_image")
        if file and file.filename:
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
            file.save(filepath)
            class_key, confidence = predict_leaf(filepath)
            info = REMEDIES.get(class_key, {})
            result = {
                "class_name": class_key,
                "confidence": confidence,
                **info
            }
            image_url = f"/static/uploads/{filename}"
    return render_template("index.html", result=result, image_url=image_url)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)