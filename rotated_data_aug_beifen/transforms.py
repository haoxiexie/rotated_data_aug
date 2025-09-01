import cv2
import numpy as np

# def rotate_img_box(image, boxes, angle):
#     h, w = image.shape[:2]
#     center = (w // 2, h // 2)
#     M = cv2.getRotationMatrix2D(center, angle, 1.0)
#     rotated_img = cv2.warpAffine(image, M, (w, h))
#     rotated_boxes = []
#     for box in boxes:
#         cx, cy, bw, bh, theta = box
#         point = np.array([cx, cy, 1])
#         new_point = M @ point
#         new_theta = theta + np.deg2rad(angle)
#         rotated_boxes.append([new_point[0], new_point[1], bw, bh, new_theta])
#     return rotated_img, rotated_boxes

# def rotate_img_box(image, boxes, angle, theta_unit='rad', clockwise=False):
#     """
#     旋转图像和旋转框
#     :param image: 输入图像 (H,W,C)
#     :param boxes: list of [cx, cy, w, h, theta]
#     :param angle: 旋转角度 (单位为度)
#     :param theta_unit: 'rad' 或 'deg'，boxes 中 theta 的单位
#     :param clockwise: True 表示顺时针旋转，False 表示逆时针旋转
#     :return: rotated_img, rotated_boxes
#     """
#     h, w = image.shape[:2]
#     center = (w / 2, h / 2)

#     # OpenCV warpAffine 的角度是逆时针为正
#     if clockwise:
#         M = cv2.getRotationMatrix2D(center, -angle, 1.0)
#         angle_sign = -1
#     else:
#         M = cv2.getRotationMatrix2D(center, angle, 1.0)
#         angle_sign = 1

#     rotated_img = cv2.warpAffine(image, M, (w, h))

#     rotated_boxes = []
#     for box in boxes:
#         cx, cy, bw, bh, theta = box
#         # 点坐标旋转
#         point = np.array([cx, cy, 1])
#         new_point = M @ point

#         # 角度旋转
#         if theta_unit == 'rad':
#             new_theta = theta + np.deg2rad(angle_sign * angle)
#         elif theta_unit == 'deg':
#             new_theta = theta + angle_sign * angle
#         else:
#             raise ValueError("theta_unit must be 'rad' or 'deg'")

#         rotated_boxes.append([new_point[0], new_point[1], bw, bh, new_theta])

#     return rotated_img, rotated_boxes
def rotate_img_box(image, boxes, angle_deg, clockwise=False):
    """
    旋转图像和旋转框，返回框的角度仍为弧度
    :param image: 输入图像 (H,W,C)
    :param boxes: list of [cx, cy, w, h, theta(rad)]
    :param angle_deg: 旋转角度，单位度
    :param clockwise: 顺时针旋转
    :return: rotated_img, rotated_boxes (theta 单位为弧度)
    """
    h, w = image.shape[:2]
    center = (w/2, h/2)
    M = cv2.getRotationMatrix2D(center, -angle_deg if clockwise else angle_deg, 1.0)
    rotated_img = cv2.warpAffine(image, M, (w, h))

    rotated_boxes = []
    for box in boxes:
        cx, cy, bw, bh, theta_rad = box
        # 转为度，构造 OpenCV 矩形
        theta_deg = np.rad2deg(theta_rad)
        rect = ((cx, cy), (bw, bh), theta_deg)
        pts = cv2.boxPoints(rect)
        pts_h = np.hstack([pts, np.ones((4,1))])
        # 仿射变换顶点
        new_pts = (M @ pts_h.T).T
        new_rect = cv2.minAreaRect(new_pts.astype(np.float32))
        (new_cx, new_cy), (new_bw, new_bh), new_theta_deg = new_rect
        # 转回弧度
        new_theta_rad = np.deg2rad(new_theta_deg)
        rotated_boxes.append([new_cx, new_cy, new_bw, new_bh, new_theta_rad])

    return rotated_img, rotated_boxes



def flip_img_box(image, boxes, flipCode):
    h, w = image.shape[:2]
    flipped_img = cv2.flip(image, flipCode)
    flipped_boxes = []
    for cx, cy, bw, bh, theta in boxes:
        if flipCode == 1 or flipCode == -1:
            cx = w - cx
            theta = -theta
        if flipCode == 0 or flipCode == -1:
            cy = h - cy
            theta = -theta
        flipped_boxes.append([cx, cy, bw, bh, theta])
    return flipped_img, flipped_boxes

def translate_img_box(image, boxes, dx, dy):
    h, w = image.shape[:2]
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    translated_img = cv2.warpAffine(image, M, (w, h))
    translated_boxes = [[cx + dx, cy + dy, bw, bh, theta] for cx, cy, bw, bh, theta in boxes]
    return translated_img, translated_boxes

def scale_img_box(image, boxes, scale):
    h, w = image.shape[:2]
    new_w, new_h = int(w * scale), int(h * scale)
    scaled_img = cv2.resize(image, (new_w, new_h))
    scaled_boxes = [[cx * scale, cy * scale, bw * scale, bh * scale, theta] for cx, cy, bw, bh, theta in boxes]
    return scaled_img, scaled_boxes

def brightness_img(image, boxes, factor):
    image = np.clip(image * factor, 0, 255).astype(np.uint8)
    return image, boxes

def affine_img_box(image, boxes):
    """
    仿射平移图像 + 旋转框处理
    boxes 中 theta 单位为弧度，返回的 theta 也为弧度
    """
    h, w = image.shape[:2]
    pts1 = np.float32([[0, 0], [w - 1, 0], [0, h - 1]])
    dx, dy = np.random.randint(-30, 30, 2)
    pts2 = np.float32([[dx, dy], [w - 1 + dx, dy], [dx, h - 1 + dy]])
    M = cv2.getAffineTransform(pts1, pts2)
    affine_img = cv2.warpAffine(image, M, (w, h))

    affine_boxes = []
    for box in boxes:
        cx, cy, bw, bh, theta_rad = box
        theta_deg = np.rad2deg(theta_rad)  # 弧度 → 度
        rect = ((cx, cy), (bw, bh), theta_deg)
        pts = cv2.boxPoints(rect)
        pts_h = np.hstack([pts, np.ones((4,1))])  # 齐次坐标
        new_pts = (M @ pts_h.T).T
        new_rect = cv2.minAreaRect(new_pts.astype(np.float32))
        (new_cx, new_cy), (new_bw, new_bh), new_theta_deg = new_rect
        new_theta_rad = np.deg2rad(new_theta_deg)  # 度 → 弧度
        affine_boxes.append([new_cx, new_cy, new_bw, new_bh, new_theta_rad])

    return affine_img, affine_boxes


def crop_img_box(image, boxes):
    h, w = image.shape[:2]
    x1, y1 = int(w * 0.1), int(h * 0.1)
    x2, y2 = int(w * 0.9), int(h * 0.9)
    cropped_img = image[y1:y2, x1:x2]
    cropped_boxes = []
    for box in boxes:
        cx, cy, bw, bh, theta = box
        cx -= x1
        cy -= y1
        cropped_boxes.append([cx, cy, bw, bh, theta])
    return cropped_img, cropped_boxes

