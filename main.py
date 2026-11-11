import os
import sys

import cv2
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt

BANANA_YELLOW_BGR = np.array([53, 225, 255], dtype=np.uint8)

K = 18
SAMPLES = 30000
SEED = 42
MIN_AREA = 40

def find_data(base=None):
    dir = os.path.dirname(os.path.abspath(__file__))

    bases = []
    if base:
        bases.append(base)
    bases += [".", dir]

    paths = [
            ("data/count.csv", "data/images"),
            ("count.csv", "images"),
            ("data/data/count.csv", "data/data/images"),
    ]
    
    for b in bases:
        for csv_rel, image_rel in paths:
            csv_path = os.path.join(b, csv_rel)
            image_dir = os.path.join(b, image_rel)

        if os.path.isfile(csv_path) and os.path.isdir(image_dir):
            return csv_path, image_dir

    raise FileNotFoundError("Couldnt find anything")

def load_results(path = "data/data/count.csv"):
    df_results = pd.read_csv(path)

    name_col = 'image_name' if 'image_name' in df_results.columns else df_results.columns[0]
    value_col = 'bananas_value' if 'bananas_value' in df_results.columns else df_results.columns[-1]

    return {os.path.splitext(str(n))[0]: v for n, v in zip(df_results[name_col], df_results[value_col])}

def load_images(dir = "data/data/images"):
    images = {}

    for name in sorted(os.listdir(dir)):
        if not name.lower().endswith(('.png', '.jpg', '.jpeg')):
            continue

        image = cv2.imread(os.path.join(dir, name))
        if image is None:
            continue

        images[os.path.splitext(name)[0]] = image

    return images


def image_to_feature_space(image):
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float32)
    
    lab[..., 0] *= 100.0 / 255.0
    lab[..., 1] -= 128.0
    lab[..., 2] -= 128.0

    return lab


def yellow_reference():
    ref_bgr = BANANA_YELLOW_BGR.reshape(1, 1,3)
    return image_to_feature_space(ref_bgr).reshape(3)


def fit_centers(pixels, k, samples, seed):
    if 0 < samples < len(pixels):
        rand = np.random.default_rng(seed)
        sample_index = rand.choice(len(pixels), size=samples, replace=False)
        fit_pixels = pixels[sample_index]

    else:
        fit_pixels = pixels

    cv2.setRNGSeed(seed)

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _, _, centers = cv2.kmeans( np.ascontiguousarray(fit_pixels, dtype=np.float32), k, None,criteria, 3, cv2.KMEANS_PP_CENTERS)

    return centers.astype(np.float32)


def assign_to_centers(pixels, centers):
    best_distance = np.full(len(pixels), np.inf, dtype=np.float32)
    labels = np.zeros(len(pixels),dtype=np.int32)

    for index, center in enumerate(centers):
        diff = pixels - center
        distance = np.einsum("ij,ij->i", diff, diff)

        closer = distance < best_distance

        best_distance[closer] = distance[closer]
        labels[closer] = index

    return labels

def apply_hud_to_mask(mask):
    mask[0:115, 0:115] = 0
    mask[0:115] = mask[0:115]
    mask[190:275, 0:165] = 0

def apply_morphology_to_mask(mask, close=True):
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    if close:
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3,3), np.uint8))

    return mask


def build_maks(image, k, samples, seed):
    feats = image_to_feature_space(image)
    height, width = feats.shape[:2]
    pixels = feats.reshape(-1, 3)

    centers = fit_centers(pixels, k, samples, seed)
    labels = assign_to_centers(pixels, centers)

    ref = yellow_reference()
    distances = np.linalg.norm(centers - ref, axis = 1)
    yellow_index = int(np.argmin(distances))

    mask = (labels.reshape(height, width) == yellow_index).astype(np.uint8)
    
    apply_hud_to_mask(mask)
    mask = apply_morphology_to_mask(mask)

    return mask

def convert_to_hsv(image):
    iamge_hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    return iamge_hsv

def compute_component_features(mask, image_hsv):
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)

    feats = []
    for i in range(1, n):
        x, y, width, height, area = stats[i]

        if area < MIN_AREA:
            continue

        component_mask = (labels == i).astype(np.uint8)
        contours, _ = cv2.findContours(component_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE )
        contour =  max(contours, key = cv2.contourArea)
        contour_area = cv2.contourArea(contour)
        perimiter = cv2.arcLength(contour,  True)
        hull = cv2.convexHull(contour)
        hull_area = cv2.contourArea(hull)

        pix = image_hsv[component_mask > 0]
        num_defects, max_defects = 0, 0.0
        try:
            hull_i = cv2.convexHull(contour, returnPoints=False)
            convexity_defects = cv2.convexityDefects(contour, hull_i)

            if convexity_defects is not None:
                for d in convexity_defects[:, 0]:
                    depth = d[3] / 256.0

                    if depth <  2.0: continue

                    num_defects += 1
                    max_defects = max(max_defects, depth)

        except cv2.error:
            print("Error while with contour")

        feats.append(dict(
            area= int(area), 
            x= int(x), 
            y= int(y), 
            width= int(width), 
            height= int(height),
            circularity = 4 *  np.pi * contour_area /(perimiter * perimiter + 1e-6),
            solidity = contour_area / (hull_area + 1e-6),
            extent = contour_area / (width * height +1e-6),
            aspect_ratio =  max(width, height) / (min(width, height) + 1e-6),
            number_defects = num_defects,
            max_defects = max_defects,
            mean_hue=float(np.mean(pix[:, 0])), 
            mean_saturation= float(np.mean(pix[:,1])), 
            mean_value=float(np.mean(pix[:, 2])),
            mask =  component_mask
        ))

    return feats

def is_coin(component):
    return component['circularity'] >= 0.75 and  component['solidity'] >= 0.9 and component['area'] >= 500


def is_single_banana(component):
    return (
        component['area'] >= 60 and 
        component['circularity'] >= 0.3 and 
        0.6 <= component['solidity'] <= 0.75 and 
        component['extent'] <= 0.35 and 
        component['aspect_ratio'] <= 1.35
    )

def is_banana_cluster(component):
    return (
        component['area'] >= 180 and 
        component['aspect_ratio'] <= 1.5 and
        component['number_defects'] <= 4 and
        component['solidity'] >= 0.4 and 
        (component['extent'] >= 0.375 or component['number_defects'] >= 2 )
    )


def classify_component(component):
    if is_coin(component):
        return 10

    if component['mean_hue'] < 21.0:
        if is_single_banana(component): 
            return 1

        return 0

    if component['mean_value'] < 180:
        return 0
    if component['mean_saturation'] < 210:
        return 0
    if component['width'] > 2.2 * component['height']:
        return 0
    if component['width'] > 1.45 * component['height']:
        return 0
    if component['area'] > 400 and component['mean_value'] < 195:
            return 0
    if is_banana_cluster(component):
        return 5
    if component['width'] >= 8 and component['circularity'] >= 0.5:
        return 0
    if component['solidity'] < 0.5:
        return 0

    return 1

def show_image_hsv_phase(image, mask):
    plt.figure(figsize=(12, 4))

    plt.subplot(1, 3, 1)
    plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)); plt.title("original")

    plt.subplot(1, 3, 2)
    plt.imshow(mask, cmap="gray"); plt.title("mask")

    plt.show()

if __name__ == "__main__":
    data_dir = sys.argv[1]
    csv_dir, image_dir = find_data(data_dir)

    results = load_results(csv_dir)
    images = load_images(image_dir)
    preds = {}

    for id, image in images.items():
        image_hsv = convert_to_hsv(image)
        mask = build_maks(image, K, SAMPLES, SEED)

        #show_image_hsv_phase(image, mask)

        features = compute_component_features(mask, image_hsv)
        component_values = [classify_component(component) for component in features]

        total = sum(component_values)
        preds[id] = total

    mae = float(np.mean([abs(preds[name] - results[name]) for name in results]))
    print(mae)