from ultralytics import YOLO

model = YOLO(r"C:\Zoo_Without_Walls\runs\detect\zoo_training4\weights\best.pt")

results = model("rhino.jpg", show=True)
