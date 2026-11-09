from data_loader import load_results, load_images
from hsv_extraction import convert_to_hsv, create_mask
from computation import compute_component_features
from classification import classify_component, could_be_bananas

import matplotlib
import matplotlib.pyplot as plt
import cv2
import numpy as np
import os

def show_image_hsv_phase(image, mask):
    plt.figure(figsize=(12, 4))

    plt.subplot(1, 3, 1)
    plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)); plt.title("original")

    plt.subplot(1, 3, 2)
    plt.imshow(mask, cmap="gray"); plt.title("mask")

    plt.show()

def print_results(preds):
    for i in preds:
        print(preds[i])

if __name__ == '__main__':
    results = load_results()
    images = load_images()
    preds = {}

    true = dict(zip(results['image_name'], results['bananas_value']))

    for id, image in images.items():
        image_hsv = convert_to_hsv(image)
        mask = create_mask(image_hsv)

        #show_image_hsv_phase(image, mask)

        features = compute_component_features(mask, image_hsv)
        component_values = [classify_component(component) for component in features]
        could_be = could_be_bananas(image_hsv, features)

        total = sum(component_values) #+ len(could_be)
        preds[id] = total

    mae = np.mean([abs(preds[n] - true[n]) for n in true])
    print('MAE:', mae)
