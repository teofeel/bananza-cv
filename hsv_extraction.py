import cv2
import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from constants import STRICT_LOWER_YELLOW, STRICT_UPPER_YELLOW

def convert_to_hsv(image):
    iamge_hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    return iamge_hsv

def apply_hud_to_mask(mask):
    mask[0:115, 0:115] = 0
    mask[0:115] = mask[0:115]
    mask[190:275, 0:165] = 0

def apply_morphology_to_mask(mask, close=True):
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    if close:
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3,3), np.uint8))

    return mask

def create_mask(image_hsv, lower_value=STRICT_LOWER_YELLOW, upper_value=STRICT_UPPER_YELLOW, close=True):
    mask = cv2.inRange(image_hsv, lower_value, upper_value)

    apply_hud_to_mask(mask)

    return apply_morphology_to_mask(mask, close)
