# prepare_msand_dataset.py
import cv2
import os
import numpy as np
import pandas as pd
from skimage.feature import graycomatrix, graycoprops
from tqdm import tqdm
from sklearn.cluster import KMeans

DATASET_ROOT = "dataset/train"
OUTPUT_CSV   = "dataset/metadata.csv"
IMAGE_SIZE   = (224, 224)
K_CLUSTERS   = 3

def extract_features(img_path):
    img = cv2.imread(img_path)
    if img is None:
        return None
    img = cv2.resize(img, IMAGE_SIZE)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 80, 180)
    edge_density = np.sum(edges > 0) / edges.size
    glcm = graycomatrix(gray, distances=[1], angles=[0], levels=256, symmetric=True, normed=True)
    contrast = graycoprops(glcm, 'contrast')[0, 0]
    energy   = graycoprops(glcm, 'energy')[0, 0]
    brightness = np.mean(gray)
    return edge_density, contrast, energy, brightness

def collect_dataset():
    records = []
    for root, dirs, files in os.walk(DATASET_ROOT):
        for f in files:
            if not f.lower().endswith(('.jpg','.jpeg','.png')):
                continue
            path = os.path.join(root, f)
            label = os.path.basename(root).lower()
            feats = extract_features(path)
            if feats:
                records.append({
                    "image_name": os.path.relpath(path, "dataset"),
                    "label": label,
                    "edge_density": feats[0],
                    "texture_contrast": feats[1],
                    "texture_energy": feats[2],
                    "brightness": feats[3]
                })
    return pd.DataFrame(records)

def assign_synthetic_fm(df):
    X = df[["edge_density","texture_contrast","texture_energy","brightness"]].values
    km = KMeans(n_clusters=K_CLUSTERS, random_state=42)
    df["cluster"] = km.fit_predict(X)
    cluster_means = df.groupby("cluster")["edge_density"].mean().sort_values().index.tolist()
    fm_values = [2.2, 2.6, 3.0]
    mapping = {c: fm_values[i] for i, c in enumerate(cluster_means)}
    df["fm_est"] = df["cluster"].map(mapping)
    def zone(fm):
        if fm >= 3.1: return "Zone I"
        elif fm >= 2.6: return "Zone II"
        elif fm >= 2.2: return "Zone III"
        else: return "Zone IV"
    df["zone"] = df["fm_est"].apply(zone)
    return df

def main():
    print("Collecting images & extracting features…")
    df = collect_dataset()
    print(f"Extracted features for {len(df)} images.")
    if len(df)==0:
        print("No images found under dataset/images. Place your images in dataset/images/<dry|moist|wet>/")
        return
    print("Assigning synthetic FM labels…")
    df = assign_synthetic_fm(df)
    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"Saved → {OUTPUT_CSV}")
    print(df.head())

if __name__=='__main__':
    main()
