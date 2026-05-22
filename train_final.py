from ultralytics import YOLO

def main():
    model = YOLO("yolov8n.pt")

    model.train(
        data="dataset_final/data.yaml",
        epochs=30,
        imgsz=640,
        batch=16,
        device=0,   # RTX GPU
        name="zoo_boundary_model"
    )

if __name__ == "__main__":
    main()