import pandas as pd
import os
import cv2

def load_results(path = "data/data/count.csv"):
    df_results = pd.read_csv(path)
    print(df_results)

    return df_results

def load_images(dir = "data/data/images"):
    images = {}
    image_names = sorted(os.listdir(dir), key=lambda s: int(s.split('_')[1].split('.')[0]))

    for image_name in image_names:
        image_path = os.path.join(dir, image_name)
        image = cv2.imread(image_path)

        if image is None:
            continue

        images[image_name] = image

    return images