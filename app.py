from flask import Flask, render_template, request
from werkzeug.utils import secure_filename
import tensorflow as tf
import numpy as np
import os
import cv2
from sklearn.cluster import KMeans
from tensorflow.keras.layers import DepthwiseConv2D
import json
from uuid import uuid4


class FixedDepthwiseConv2D(DepthwiseConv2D):
    @classmethod
    def from_config(cls, config):
        config.pop("groups", None)
        return super().from_config(config)


disease_info = {
    "Sehat": {
        "deskripsi": "Daun cabai dalam kondisi sehat tanpa gejala penyakit.",
        "rekomendasi": "Pertahankan perawatan rutin, penyiraman cukup, dan pemupukan seimbang NPK 16-16-16."
    },
    "Keriting Daun": {
        "deskripsi": "Penyakit keriting daun disebabkan oleh serangan virus yang dibawa kutu kebul.",
        "rekomendasi": "Gunakan insektisida imidakloprid (misal: Confidor) untuk mengendalikan kutu kebul. Hancurkan daun yang terinfeksi berat."
    },
    "Bercak Daun": {
        "deskripsi": "Bercak daun biasanya disebabkan oleh jamur *Cercospora capsici*.",
        "rekomendasi": "Gunakan fungisida berbahan aktif mankozeb atau klorotalonil. Hindari kelembapan berlebih di sekitar tanaman."
    },
    "Kutu Putih": {
        "deskripsi": "Daun menguning dan terdapat kutu putih di permukaan bawah daun.",
        "rekomendasi": "Gunakan insektisida berbahan aktif buprofezin atau minyak nimba untuk mengendalikan hama."
    },
    "Kuning Daun": {
        "deskripsi": "Daun menguning akibat kekurangan unsur hara atau infeksi virus.",
        "rekomendasi": "Berikan pupuk daun tinggi nitrogen dan perbaiki drainase tanah."
    }
}

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")
UPLOAD_DIR = os.path.join(STATIC_DIR, "uploads")
OUTPUT_DIR = os.path.join(STATIC_DIR, "outputs")

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

MODEL_PATH_CANDIDATES = [
    os.path.join(BASE_DIR, "final_chili_disease_classifier.keras")
]

MODEL_INFO_PATH_CANDIDATES = [
    os.path.join(BASE_DIR, "final_model_info.json"),
    os.path.join(BASE_DIR, "model_info.json"),
]


def load_model_info():
    for p in MODEL_INFO_PATH_CANDIDATES:
        if os.path.exists(p):
            try:
                with open(p, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                return None
    return None


def load_classifier_model():
    for p in MODEL_PATH_CANDIDATES:
        if os.path.exists(p):
            if p.lower().endswith(".h5"):
                return tf.keras.models.load_model(
                    p,
                    custom_objects={"DepthwiseConv2D": FixedDepthwiseConv2D},
                )
            return tf.keras.models.load_model(p)
    raise FileNotFoundError("Model tidak ditemukan. Latih model dulu.")


model_info = load_model_info()
model = load_classifier_model()

if isinstance(model_info, dict) and "class_names_id" in model_info:
    class_names = list(model_info["class_names_id"])
else:
    class_names = ['Sehat', 'Keriting Daun', 'Bercak Daun', 'Kutu Putih', 'Kuning Daun']

if len(class_names) != model.output_shape[-1]:
    class_names = ['Sehat', 'Keriting Daun', 'Bercak Daun', 'Kutu Putih', 'Kuning Daun']

@app.route('/', methods=['GET'])
def home():
    return render_template('index.html', prediction=None, model_info=model_info)

@app.route('/', methods=['POST'])
def predict():
    file = request.files['file']
    if not file:
        return render_template('index.html', prediction="Tidak ada file yang diunggah.", model_info=model_info)

    safe_name = secure_filename(file.filename or "")
    if not safe_name:
        return render_template('index.html', prediction="Nama file tidak valid.", model_info=model_info)

    uid = uuid4().hex[:10]
    upload_name = f"{uid}_{safe_name}"
    upload_path = os.path.join(UPLOAD_DIR, upload_name)
    file.save(upload_path)

    image_path = os.path.join("static", "uploads", upload_name)

    #  Tahap Segmentasi 
    img_bgr = cv2.imread(upload_path)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    pixel_values = img_rgb.reshape((-1, 3))
    pixel_values = np.float32(pixel_values)

    k = 3  # Jumlah cluster warna
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(pixel_values)
    centers = np.uint8(kmeans.cluster_centers_)
    
    # 1. Gambar Gabungan (Semua Cluster)
    segmented_img = centers[labels.flatten()]
    segmented_img = segmented_img.reshape(img_rgb.shape)

    # 2. Pisahkan setiap cluster (untuk UI)
    cluster_paths = []
    for i in range(k):
        mask = labels.reshape(img_rgb.shape[:2]) == i
        cluster_img = np.zeros_like(img_rgb)
        cluster_img[mask] = img_rgb[mask]
        
        c_name = f"{uid}_cluster_{i}_{safe_name}"
        c_out_path = os.path.join(OUTPUT_DIR, c_name)
        cv2.imwrite(c_out_path, cv2.cvtColor(cluster_img, cv2.COLOR_RGB2BGR))
        cluster_paths.append(os.path.join("static", "outputs", c_name))

    # Simpan hasil gabungan
    seg_name = f"{uid}_seg_{safe_name}"
    seg_out_path = os.path.join(OUTPUT_DIR, seg_name)
    cv2.imwrite(seg_out_path, cv2.cvtColor(segmented_img, cv2.COLOR_RGB2BGR))
    seg_path = os.path.join("static", "outputs", seg_name)

    #Preprocessing untuk Model 
    img_resized = cv2.resize(segmented_img, (224, 224))
    img_array = np.expand_dims(img_resized / 255.0, axis=0)

    # Prediksi 
    raw = model.predict(img_array, verbose=0)[0]
    predicted_index = int(np.argmax(raw))
    predicted_class = class_names[predicted_index]
    confidence = float(np.max(raw) * 100)
    top = sorted(
        [{"label": class_names[i], "confidence": float(raw[i] * 100)} for i in range(len(class_names))],
        key=lambda x: x["confidence"],
        reverse=True,
    )[:5]


    info = disease_info.get(predicted_class, {"deskripsi": "-", "rekomendasi": "-"})

    # Tentukan status sehat/sakit
    is_healthy = predicted_class == "Sehat"
    result = f"{predicted_class} ({confidence:.2f}% kepastian)"

    # Kirim ke Template 
    return render_template('index.html',
                           prediction=result,
                           image_path=image_path,
                           seg_path=seg_path,
                           cluster_paths=cluster_paths,
                           predicted_class=predicted_class,
                           confidence=confidence,
                           top_predictions=top,
                           model_info=model_info,
                           is_healthy=is_healthy,
                           deskripsi=info["deskripsi"],
                           rekomendasi=info["rekomendasi"])

if __name__ == '__main__':
    app.run(debug=True)
