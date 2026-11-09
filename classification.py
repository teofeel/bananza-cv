import numpy as np

from constants import LOOSE_LOWER_YELLOW, LOOSE_UPPER_YELLOW
from hsv_extraction import create_mask
from computation import compute_component_features 

def is_coin(component):
    return component['circularity'] >= 0.75 and component['solidity'] >= 0.9 and component['area'] >= 500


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
        (component['extent'] >= 0.4 or component['number_defects'] >= 2 )
    )

def is_duplicate(component, strict_boxes):
    if strict_boxes is None:
        return False
    
    cx, cy, cw, ch = component['x'], component['y'], component['width'], component['height']

    for(bx, by, bw, bh) in strict_boxes:
        if not (cx + cw < bx - 2 or cx > bx + bw + 2 or cy + ch < by - 2 or cy > by + bh + 2):
            return True

    return False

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
    if component['width'] >= 8 and component['circularity'] >= 0.65:
        return 0
    if component['solidity'] < 0.5:
        return 0

    return 1

def could_be_bananas(image_hsv, strict_components):
    loose_mask = create_mask(image_hsv, lower_value = LOOSE_LOWER_YELLOW, upper_value = LOOSE_UPPER_YELLOW, close = False)
    loose_components = compute_component_features(loose_mask, image_hsv)

    if not loose_components:
        return []
    
    strict_boxes = [(c['x'], c['y'], c['width'], c['height']) for c in strict_components]
    results = []

    for components in loose_components:
        if not (10 <= components['height'] <= 30 and components['width'] <= 13 and components['height'] >= 1.4 * components['width']):
            continue
        if not (35 <= components['area'] <= 180):
            continue
        if not (21.0 <= components['mean_hue'] <= 36 and components['mean_saturation'] >= 195 and components['mean_value'] >= 160):
            continue
        if is_duplicate(components, strict_boxes):
            continue

        results.append(components)

    return results