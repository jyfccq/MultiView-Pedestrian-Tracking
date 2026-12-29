"""Annotation engine: drawing, midline, saving."""

import os
import numpy as np
from datetime import datetime
from dataclasses import dataclass, field
from lxml import etree


@dataclass
class Annotation:
    frame: int = 0
    camera: int = 0
    type: str = "detection"   # "detection" | "drawn_box" | "drawn_line"
    box: tuple = None          # (y1, x1, y2, x2)
    drawn_box: tuple = None    # user-drawn: (x1, y1, x2, y2)
    drawn_line: tuple = None   # user-drawn: (x1, y1, x2, y2)
    midline_slope: float = 0.0
    midline_intercept: float = 0.0
    head_point: tuple = (0, 0)
    foot_point: tuple = (0, 0)
    top_xy: tuple = (0, 0)


class AnnotationSaver:
    """Save annotations in XML (Pascal VOC) and TXT formats."""

    @staticmethod
    def save_xml(annotations: list[Annotation], path: str):
        """Save annotations as Pascal VOC XML."""
        root = etree.Element("annotation")
        for ann in annotations:
            obj = etree.SubElement(root, "object")
            etree.SubElement(obj, "frame").text = str(ann.frame)
            etree.SubElement(obj, "camera").text = str(ann.camera)
            atype = getattr(ann, 'type', 'detection')
            etree.SubElement(obj, "type").text = atype

            if atype == "drawn_box" and ann.drawn_box:
                bnd = etree.SubElement(obj, "drawn_box")
                etree.SubElement(bnd, "x1").text = f"{ann.drawn_box[0]:.2f}"
                etree.SubElement(bnd, "y1").text = f"{ann.drawn_box[1]:.2f}"
                etree.SubElement(bnd, "x2").text = f"{ann.drawn_box[2]:.2f}"
                etree.SubElement(bnd, "y2").text = f"{ann.drawn_box[3]:.2f}"
            elif atype == "drawn_line" and ann.drawn_line:
                ln = etree.SubElement(obj, "drawn_line")
                etree.SubElement(ln, "x1").text = f"{ann.drawn_line[0]:.2f}"
                etree.SubElement(ln, "y1").text = f"{ann.drawn_line[1]:.2f}"
                etree.SubElement(ln, "x2").text = f"{ann.drawn_line[2]:.2f}"
                etree.SubElement(ln, "y2").text = f"{ann.drawn_line[3]:.2f}"
            else:
                if ann.box:
                    bnd = etree.SubElement(obj, "bndbox")
                    etree.SubElement(bnd, "ymin").text = str(int(ann.box[0]))
                    etree.SubElement(bnd, "xmin").text = str(int(ann.box[1]))
                    etree.SubElement(bnd, "ymax").text = str(int(ann.box[2]))
                    etree.SubElement(bnd, "xmax").text = str(int(ann.box[3]))
                mid = etree.SubElement(obj, "midline")
                etree.SubElement(mid, "slope").text = f"{ann.midline_slope:.6f}"
                etree.SubElement(mid, "intercept").text = f"{ann.midline_intercept:.6f}"
                head = etree.SubElement(obj, "head")
                etree.SubElement(head, "x").text = f"{ann.head_point[0]:.4f}"
                etree.SubElement(head, "y").text = f"{ann.head_point[1]:.4f}"
                foot = etree.SubElement(obj, "foot")
                etree.SubElement(foot, "x").text = f"{ann.foot_point[0]:.4f}"
                etree.SubElement(foot, "y").text = f"{ann.foot_point[1]:.4f}"

            top = etree.SubElement(obj, "topview")
            etree.SubElement(top, "x").text = f"{ann.top_xy[0]:.4f}"
            etree.SubElement(top, "y").text = f"{ann.top_xy[1]:.4f}"
        tree = etree.ElementTree(root)
        tree.write(path, pretty_print=True, encoding="utf-8", xml_declaration=True)

    @staticmethod
    def save_txt(annotations: list[Annotation], path: str):
        """Save annotations as space-separated TXT."""
        with open(path, "w", encoding="utf-8") as f:
            for ann in annotations:
                atype = getattr(ann, 'type', 'detection')
                if atype == "drawn_box" and ann.drawn_box:
                    x1, y1, x2, y2 = ann.drawn_box
                    f.write(f"{ann.frame} {ann.camera} {atype} "
                            f"{x1:.2f} {y1:.2f} {x2:.2f} {y2:.2f} "
                            f"{ann.top_xy[0]:.2f} {ann.top_xy[1]:.2f}\n")
                elif atype == "drawn_line" and ann.drawn_line:
                    x1, y1, x2, y2 = ann.drawn_line
                    f.write(f"{ann.frame} {ann.camera} {atype} "
                            f"{x1:.2f} {y1:.2f} {x2:.2f} {y2:.2f} "
                            f"{ann.top_xy[0]:.2f} {ann.top_xy[1]:.2f}\n")
                else:
                    box = ann.box or (0, 0, 0, 0)
                    f.write(
                        f"{ann.frame} {ann.camera} "
                        f"{box[0]} {box[1]} {box[2]} {box[3]} "
                        f"{ann.midline_slope:.6f} {ann.midline_intercept:.6f} "
                        f"{ann.head_point[0]:.2f} {ann.head_point[1]:.2f}\n")
