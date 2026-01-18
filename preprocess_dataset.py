import cv2
import numpy as np
import os
from sklearn.cluster import KMeans
import shutil

# directory
base_dir = os.path.dirname(os.path.abspath(__file__))
input_dataset = os.path.join(base_dir, "dataset daun")
output_dataset = os.path.join(base_dir, "final_dataset")


def segment_image(img_path):
    img = cv2.imread(img_path)
    if img is None:
        return None

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    pixel_values = img_rgb.reshape((-1, 3))
    pixel_values = np.float32(pixel_values)

    k = 3
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(pixel_values)
    centers = np.uint8(kmeans.cluster_centers_)

    segmented_img = centers[labels.flatten()]
    segmented_img = segmented_img.reshape(img_rgb.shape)

    return cv2.cvtColor(segmented_img, cv2.COLOR_RGB2BGR)


def normalize_class_name(raw_name: str) -> str:
    name = raw_name.replace(" ", "").replace("_", "").lower()

    if "healthy" in name:
        return "healthy"
    if "whitefly" in name:
        return "whitefly"
    if "yellowish" in name:
        return "yellowish"
    if "leafspot" in name:
        return "leaf spot"
    if "leafcurl" in name or "curlvirus" in name:
        return "leaf curl"

    return raw_name


def process_all():
    if not os.path.exists(input_dataset):
        raise FileNotFoundError(f"Folder sumber dataset tidak ditemukan: {input_dataset}")

    if os.path.exists(output_dataset):
        shutil.rmtree(output_dataset)
    os.makedirs(output_dataset, exist_ok=True)

    for split in ["train", "test"]:
        split_input = os.path.join(input_dataset, split)
        split_output = os.path.join(output_dataset, split)

        if not os.path.exists(split_input):
            print(f"Folder {split_input} tidak ditemukan, melewati...")
            continue

        os.makedirs(split_output, exist_ok=True)

        for class_name in os.listdir(split_input):
            class_input = os.path.join(split_input, class_name)
            if not os.path.isdir(class_input):
                continue

            norm_name = normalize_class_name(class_name)
            class_output = os.path.join(split_output, norm_name)
            os.makedirs(class_output, exist_ok=True)

            print(f"🔄 Memproses kelas: {split}/{class_name} -> {norm_name} ...")

            for img_name in os.listdir(class_input):
                img_path = os.path.join(class_input, img_name)
                if not os.path.isfile(img_path):
                    continue

                save_path = os.path.join(class_output, img_name)
                res = segment_image(img_path)
                if res is not None:
                    cv2.imwrite(save_path, res)

    print("\n SELESAI! Dataset tersegmentasi telah dibuat di folder 'final_dataset'.")
    print(" Langkah selanjutnya: Jalankan 'final_model.ipynb' untuk melatih model dengan final_dataset.")


if __name__ == "__main__":
    process_all()
