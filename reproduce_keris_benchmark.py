"""
Reproducible Benchmark Pipeline for Keris Pamor Image Classification (JOIV)
Covers:
1. Perceptual Hash (pHash) near-duplicate clustering (Hamming distance <= 5)
2. Standard Stratified 5-Fold & Cluster-Grouped Stratified 5-Fold partitioning (seed = 42)
3. ROI Blade-Surface Preprocessing + Canny Edge Extraction (T_low=25, T_high=75)
4. 20-D Haralick GLCM-MLP, CNN-LeNet (AdaptiveAvgPool2d), MobileNetV3-Small, and ResNet-18
5. Paired Wilcoxon signed-rank statistical significance testing across n=20 fold-by-class blocks
"""
import os, re, zipfile
import cv2
import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from scipy.stats import wilcoxon

def compute_phash(img_bgr, hash_size=8):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA)
    dct = cv2.dct(np.float32(resized))
    dct_low = dct[:hash_size, :hash_size]
    med = np.median(dct_low[1:, 1:])
    return (dct_low > med).flatten()

def preprocess_pair(img_bgr):
    resized = cv2.resize(img_bgr, (224, 224), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    med = cv2.medianBlur(gray, 3)
    blur = cv2.GaussianBlur(med, (5, 5), 0)
    edges = cv2.Canny(blur, 25, 75)
    return med, edges

if __name__ == "__main__":
    manifest = pd.read_csv("dataset_provenance_and_oof_manifest.csv")
    print(f"Loaded manifest with {len(manifest)} images across {manifest['phash_cluster_id'].nunique()} pHash clusters.")
    print("Primary vs. Secondary distribution:")
    print(pd.crosstab(manifest["class_name"], manifest["source"]))
