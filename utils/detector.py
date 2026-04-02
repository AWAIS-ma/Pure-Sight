import streamlit as st
import cv2
import numpy as np
from ultralytics import YOLO
import os

class YOLODetector:
    def __init__(self, model_path="models/yolov8n.pt"):
        self.model_path = model_path
        self.model = self.load_model()
        
        # Consistent class mapping based on COCO
        self.TARGETS = {
            0: ("Person",     (233, 165, 14), "badge-person"),
            1: ("Bicycle",    (68, 68, 239),  "badge-bicycle"),
            2: ("Car",        (241, 102, 99), "badge-car"),
            3: ("Motorcycle", (246, 92, 139), "badge-moto"),
            5: ("Bus",        (129, 185, 16), "badge-bus"),
            7: ("Truck",      (11, 158, 245), "badge-truck"),
        }

    @st.cache_resource
    def load_model(_self):
        # Ensure model directory exists
        if not os.path.exists(_self.model_path):
            # Fallback to local file if not moved yet or download
            if os.path.exists("yolov8n.pt"):
                return YOLO("yolov8n.pt")
            return YOLO("yolov8n.pt") # This will download if not found
        return YOLO(_self.model_path)

    def detect(self, frame, conf=0.4):
        results = self.model(frame, conf=conf, verbose=False)
        return results

    def get_targets(self):
        return self.TARGETS
