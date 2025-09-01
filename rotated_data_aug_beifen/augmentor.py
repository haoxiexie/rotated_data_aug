import random
import cv2
import numpy as np
from transforms import rotate_img_box, flip_img_box, translate_img_box, \
                      scale_img_box, brightness_img, affine_img_box, crop_img_box

class RotatedAugmentor:
    def augment(self, image, boxes):
        mode = random.choice([
            "rotate", "flip", "translate", "scale", "affine","affine", "crop"#想 affine 的概率更高，就可以在这个列表里多放几次 "affine"
        ])
        # mode = random.choice([
        #     "rotate", "flip", "translate", "scale",
        #     "brightness", "affine", "crop"
        # ])

        if mode == "rotate":
            angle = random.uniform(-90, 90)
            return rotate_img_box(image, boxes, angle)
        elif mode == "flip":
            return flip_img_box(image, boxes, flipCode=random.choice([-1, 0, 1]))
        elif mode == "translate":
            dx = random.randint(-100, 100)
            dy = random.randint(-100, 100)
            return translate_img_box(image, boxes, dx, dy)
        elif mode == "scale":
            scale = random.uniform(0.6, 1.6)
            return scale_img_box(image, boxes, scale)
        elif mode == "brightness":
            factor = random.uniform(0.5, 2)
            return brightness_img(image, boxes, factor)
        elif mode == "affine":
            return affine_img_box(image, boxes)
        elif mode == "crop":
            return crop_img_box(image, boxes)

