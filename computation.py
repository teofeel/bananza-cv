import cv2
import numpy as np

from constants import MIN_AREA

def compute_component_features(mask, image_hsv):
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)

    feats = []
    for i in range(1, n):
        x, y, width, height, area = stats[i]

        if area < MIN_AREA:
            continue

        component_mask = (labels == i).astype(np.uint8)
        contours, _ = cv2.findContours(component_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contour = max(contours, key = cv2.contourArea)
        contour_area = cv2.contourArea(contour)
        perimiter = cv2.arcLength(contour, True)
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

                    if depth < 2.0: continue

                    num_defects += 1
                    max_defects = max(max_defects, depth)

        except cv2.error:
            print("Error while with contour")

        feats.append(dict(
            area= int(area), 
            x=int(x), 
            y=int(y), 
            width=int(width), 
            height=int(height),
            circularity = 4 * np.pi * contour_area / (perimiter * perimiter + 1e-6),
            solidity = contour_area / (hull_area + 1e-6),
            extent = contour_area / (width * height + 1e-6),
            aspect_ratio = max(width, height) / (min(width, height) + 1e-6),
            number_defects = num_defects,
            max_defects = max_defects,
            mean_hue=float(np.mean(pix[:, 0])), 
            mean_saturation=float(np.mean(pix[:, 1])), 
            mean_value=float(np.mean(pix[:, 2])),
            mask = component_mask
        ))

    return feats












