import cv2
import os
import time
from datetime import datetime
import json

class StorageUtils:
    def __init__(self, results_dir="data/results"):
        self.results_dir = results_dir
        if not os.path.exists(self.results_dir):
            os.makedirs(self.results_dir)
            
        self.metadata_file = os.path.join(self.results_dir, "metadata.json")
        self.metadata = self.load_metadata()

    def load_metadata(self):
        if os.path.exists(self.metadata_file):
            try:
                with open(self.metadata_file, "r") as f:
                    return json.load(f)
            except:
                return []
        return []

    def save_metadata(self):
        with open(self.metadata_file, "w") as f:
            json.dump(self.metadata, f, indent=4)

    def save_result(self, frame, counts, inf_ms):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"detection_{timestamp}.jpg"
        filepath = os.path.join(self.results_dir, filename)
        
        cv2.imwrite(filepath, frame)
        
        entry = {
            "filename": filename,
            "path": filepath,
            "timestamp": timestamp,
            "counts": counts,
            "total": sum(counts.values()),
            "inference_ms": round(inf_ms, 2)
        }
        
        self.metadata.insert(0, entry) # Newest first
        if len(self.metadata) > 50: # Limit history
            old_entry = self.metadata.pop()
            # Optionally delete file
            # if os.path.exists(old_entry["path"]): os.remove(old_entry["path"])
            
        self.save_metadata()
        return filename

    def get_history(self):
        return self.metadata
