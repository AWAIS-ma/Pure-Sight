import cv2
import numpy as np
import time
from datetime import datetime

class DrawingUtils:
    def __init__(self, targets):
        self.targets = {
            0: ("Person",     (233, 165, 14), "badge-person"),  # Azure
            1: ("Bicycle",    (68, 68, 239),  "badge-bicycle"), # Alert Red
            2: ("Car",        (241, 102, 99), "badge-car"),     # Indigo
            3: ("Motorcycle", (246, 92, 139), "badge-moto"),    # Amethyst
            5: ("Bus",        (129, 185, 16), "badge-bus"),     # Emerald
            7: ("Truck",      (11, 158, 245), "badge-truck"),   # Amber
        }

    def draw_detections(self, frame, results, cfg, trail_points):
        h, w = frame.shape[:2]
        counts = {}
        new_trails = {}
        
        for result in results:
            boxes = result.boxes
            for i, box in enumerate(boxes):
                cls_id = int(box.cls[0])
                conf   = float(box.conf[0])
                if cls_id not in self.targets:
                    continue

                name, color, _ = self.targets[cls_id]
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)
                cx, cy = (x1+x2)//2, (y1+y2)//2

                counts[name] = counts.get(name, 0) + 1

                # Trails
                tk = (cls_id, i)
                hist = trail_points.get(tk, [])
                hist.append((cx, cy))
                if len(hist) > 40: hist.pop(0)
                new_trails[tk] = hist

                if cfg["trails"] and len(hist) > 1:
                    for j in range(1, len(hist)):
                        alpha = j / len(hist)
                        c = tuple(int(ch * alpha) for ch in color)
                        cv2.line(frame, hist[j-1], hist[j], c, 2)

                # Privacy Blur
                if cfg["blur"] and cls_id == 0:
                    roi = frame[y1:y2, x1:x2]
                    if roi.size > 0:
                        frame[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (51,51), 0)

                # Box fill
                overlay = frame.copy()
                cv2.rectangle(overlay, (x1,y1), (x2,y2), color, -1)
                cv2.addWeighted(overlay, 0.1, frame, 0.9, 0, frame)
                cv2.rectangle(frame, (x1,y1), (x2,y2), color, 1)

                # Corner accents (Premium aesthetic)
                cl = 14
                for px,py,dx,dy in [(x1,y1,1,1),(x2,y1,-1,1),(x1,y2,1,-1),(x2,y2,-1,-1)]:
                    cv2.line(frame,(px,py),(px+dx*cl,py),color,2)
                    cv2.line(frame,(px,py),(px,py+dy*cl),color,2)

                cv2.circle(frame, (cx,cy), 4, color, -1)

                # Label (Simplified: Only Name)
                lbl = name
                (tw,th),_ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
                cv2.rectangle(frame,(x1,y1-th-10),(x1+tw+8,y1),color,-1)
                cv2.putText(frame, lbl, (x1+4, y1-5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0,0,0), 1)

        return frame, counts, new_trails

    def draw_hud(self, frame, fps, inf_ms, counts, cfg, recording):
        h, w = frame.shape[:2]
        # Top bar
        cv2.rectangle(frame, (0,0), (w,48), (8,10,18), -1)
        fps_col = (0,255,136) if fps>=20 else (255,165,0) if fps>=10 else (0,80,255)
        cv2.putText(frame, f"FPS {fps:.1f}", (12,32), cv2.FONT_HERSHEY_SIMPLEX, 0.68, fps_col, 2)
        cv2.putText(frame, f"{inf_ms:.0f}ms", (120,32), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0,207,255), 1)
        cv2.putText(frame, "YOLO VISION PRO", (w//2-90,32), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0,255,136), 2)
        ts = datetime.now().strftime("%H:%M:%S")
        cv2.putText(frame, ts, (w-90,32), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180,180,180), 1)
        if recording:
            cv2.circle(frame, (w-110, 28), 7, (0,50,255), -1)
            cv2.putText(frame, "REC", (w-100,33), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0,80,255), 1)

        # Count panel
        if cfg["show_count"] and counts:
            px, py, lh = w-175, 58, 26
            n = len(counts)
            cv2.rectangle(frame,(px-8,py-8),(w-4,py+(n+2)*lh),(8,10,18),-1)
            cv2.rectangle(frame,(px-8,py-8),(w-4,py+(n+2)*lh),(0,255,136,60),1)
            cv2.putText(frame,"DETECTIONS",(px,py+14),cv2.FONT_HERSHEY_SIMPLEX,0.44,(255,255,255),1)
            for idx,(nm,cnt) in enumerate(counts.items(),1):
                col = next((v[1] for k,v in self.targets.items() if v[0]==nm),(200,200,200))
                cv2.putText(frame,f"  {nm}: {cnt}",(px,py+(idx+1)*lh-6),
                            cv2.FONT_HERSHEY_SIMPLEX,0.46,col,1)
            cv2.putText(frame,f"  TOTAL: {sum(counts.values())}",(px,py+(n+1)*lh+8),
                        cv2.FONT_HERSHEY_SIMPLEX,0.5,(0,255,136),2)
        return frame
