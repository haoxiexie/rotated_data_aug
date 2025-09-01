import os
import cv2
import numpy as np
import argparse
from augmentor import RotatedAugmentor
from helper_xml import RotatedXMLHelper


def filter_out_of_bounds(rotboxes, labels, img_shape):
    """
    严格过滤掉越界的旋转框
    :param rotboxes: [(cx, cy, w, h, theta_rad), ...]
    :param labels:   [label1, label2, ...]
    :param img_shape: 图像形状 (h, w, C)
    :return: new_boxes, new_labels
    """
    h, w = img_shape[:2]
    new_boxes, new_labels = [], []

    for box, label in zip(rotboxes, labels):
        cx, cy, bw, bh, theta_rad = box
        theta_deg = np.rad2deg(theta_rad)  # cv2.boxPoints 要求角度为度
        rect = ((cx, cy), (bw, bh), theta_deg)
        pts = cv2.boxPoints(rect)  # 4个顶点，shape (4,2)

        # 如果有任意顶点越界，直接删除
        if (pts[:, 0] < 0).any() or (pts[:, 0] >= w).any() or \
           (pts[:, 1] < 0).any() or (pts[:, 1] >= h).any():
            print(f"[WARNING] 框 {box} 越界，已删除")
            continue

        # 保留合法框
        new_boxes.append(box)
        new_labels.append(label)

    return new_boxes, new_labels





if __name__ == '__main__':
    need_aug_num = 10
    augmenter = RotatedAugmentor()
    helper = RotatedXMLHelper()

    parser = argparse.ArgumentParser()
    parser.add_argument('--source_img_path', type=str, default='img')
    parser.add_argument('--source_xml_path', type=str, default='xml')
    parser.add_argument('--save_img_path', type=str, default='img_aug')
    parser.add_argument('--save_xml_path', type=str, default='xml_aug')
    args = parser.parse_args()

    source_img_path = args.source_img_path
    source_xml_path = args.source_xml_path
    save_img_path = args.save_img_path
    save_xml_path = args.save_xml_path

    os.makedirs(save_img_path, exist_ok=True)
    os.makedirs(save_xml_path, exist_ok=True)

    for parent, _, files in os.walk(source_img_path):
        files.sort()
        for file in files:
            cnt = 0
            pic_path = os.path.join(parent, file)
            xml_path = os.path.join(source_xml_path, file.rsplit('.', 1)[0] + '.xml')

            image = cv2.imread(pic_path)
            if image is None:
                continue
            rotboxes, labels = helper.parse_rotated_xml(xml_path)

            dot_index = file.rfind('.')
            _file_prefix = file[:dot_index]
            _file_suffix = file[dot_index:]

            while cnt < need_aug_num:
                aug_img, aug_boxes = augmenter.augment(image, rotboxes)

                # ✅ 过滤掉越界框（删除 or 裁剪）
                aug_boxes, aug_labels = filter_out_of_bounds(
                    aug_boxes, labels, aug_img.shape)

                if len(aug_boxes) == 0:
                    print(f"[INFO] {file} 第 {cnt+1} 次增强后没有框，跳过保存")
                    cnt += 1
                    continue

                # ✅ 如果有框才保存
                img_name = f'{_file_prefix}_{cnt + 1}{_file_suffix}'
                xml_name = f'{_file_prefix}_{cnt + 1}.xml'

                cv2.imwrite(os.path.join(save_img_path, img_name), aug_img)
                h, w = aug_img.shape[:2]
                helper.save_rotated_xml(
                    xml_name, save_xml_path,
                    os.path.join(save_img_path, img_name),
                    h, w, aug_labels, aug_boxes
                )
                print(f"[{cnt+1}/{need_aug_num}] Augmented: {img_name} (剩余 {len(aug_boxes)} 框)")

                cnt += 1 
















# import os
# import cv2
# import numpy as np
# import argparse
# from augmentor import RotatedAugmentor
# from helper_xml import RotatedXMLHelper

# if __name__ == '__main__':
#     need_aug_num = 10
#     is_endwidth_dot = True

#     augmenter = RotatedAugmentor()
#     helper = RotatedXMLHelper()

#     parser = argparse.ArgumentParser()
#     parser.add_argument('--source_img_path', type=str, default='img')
#     parser.add_argument('--source_xml_path', type=str, default='xml')
#     parser.add_argument('--save_img_path', type=str, default='img_aug')
#     parser.add_argument('--save_xml_path', type=str, default='xml_aug')
#     args = parser.parse_args()

#     source_img_path = args.source_img_path
#     source_xml_path = args.source_xml_path
#     save_img_path = args.save_img_path
#     save_xml_path = args.save_xml_path

#     os.makedirs(save_img_path, exist_ok=True)
#     os.makedirs(save_xml_path, exist_ok=True)

#     for parent, _, files in os.walk(source_img_path):
#         files.sort()
#         for file in files:
#             cnt = 0
#             pic_path = os.path.join(parent, file)
#             xml_path = os.path.join(source_xml_path, file.rsplit('.', 1)[0] + '.xml')

#             image = cv2.imread(pic_path)
#             if image is None:
#                 continue
#             rotboxes, labels = helper.parse_rotated_xml(xml_path)

#             dot_index = file.rfind('.')
#             _file_prefix = file[:dot_index]
#             _file_suffix = file[dot_index:]

#             while cnt < need_aug_num:
#                 aug_img, aug_boxes = augmenter.augment(image, rotboxes)
#                 img_name = f'{_file_prefix}_{cnt + 1}{_file_suffix}'
#                 xml_name = f'{_file_prefix}_{cnt + 1}.xml'

#                 cv2.imwrite(os.path.join(save_img_path, img_name), aug_img)
#                 h, w = aug_img.shape[:2]
#                 helper.save_rotated_xml(xml_name, save_xml_path, os.path.join(save_img_path, img_name),
#                                         h, w, labels, aug_boxes)
#                 print(f"[{cnt+1}/7] Augmented: {img_name}")
#                 cnt += 1
