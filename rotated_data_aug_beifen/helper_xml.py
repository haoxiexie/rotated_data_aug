import xml.etree.ElementTree as ET
import os

class RotatedXMLHelper:
    def parse_rotated_xml(self, xml_path):
        tree = ET.parse(xml_path)
        root = tree.getroot()
        objects = root.findall('object')
        boxes = []
        labels = []
        for obj in objects:
            name = obj.find('name').text
            robndbox = obj.find('robndbox')
            cx = float(robndbox.find('cx').text)
            cy = float(robndbox.find('cy').text)
            w = float(robndbox.find('w').text)
            h = float(robndbox.find('h').text)
            angle = float(robndbox.find('angle').text)
            boxes.append([cx, cy, w, h, angle])
            labels.append(name)
        return boxes, labels

    def save_rotated_xml(self, filename, save_path, img_path, height, width, labels, boxes):
        annotation = ET.Element("annotation")
        ET.SubElement(annotation, "folder").text = os.path.basename(save_path)
        ET.SubElement(annotation, "filename").text = os.path.basename(img_path)
        size = ET.SubElement(annotation, "size")
        ET.SubElement(size, "width").text = str(width)
        ET.SubElement(size, "height").text = str(height)
        ET.SubElement(size, "depth").text = "3"
        for label, box in zip(labels, boxes):
            obj = ET.SubElement(annotation, "object")
            ET.SubElement(obj, "type").text = "robndbox"
            ET.SubElement(obj, "name").text = label
            robndbox = ET.SubElement(obj, "robndbox")
            ET.SubElement(robndbox, "cx").text = str(box[0])
            ET.SubElement(robndbox, "cy").text = str(box[1])
            ET.SubElement(robndbox, "w").text = str(box[2])
            ET.SubElement(robndbox, "h").text = str(box[3])
            ET.SubElement(robndbox, "angle").text = str(box[4])
        tree = ET.ElementTree(annotation)
        tree.write(os.path.join(save_path, filename))

