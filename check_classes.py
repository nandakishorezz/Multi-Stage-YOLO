import os
import json
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
from ultralytics import YOLO

spot = YOLO(r"C:\Users\nanda\runs\segment\rice_seg_model\weights\best.pt")
med = YOLO(r"C:\Users\nanda\runs\detect\rice_mediator_v2_final\weights\best.pt")

with open("yolo_names.json", "w") as f:
    json.dump({"spot": spot.names, "med": med.names}, f)
