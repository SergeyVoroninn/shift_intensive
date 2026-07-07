from ultralytics import YOLO
import cv2
import numpy as np
import torch
from pathlib import Path


INPUT_SIZE = 512
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
ROOT = Path(r"E:\shift_intensive\shift-intensive-detector")
DATA_DIR = ROOT / "data"
YOLO_DATA_YAML = ROOT / "yolo_cs.yaml"
EPOCHS = 15
IMGSZ = 512
SEED = 42
YOLO_RUNS = ROOT / "yolo_runs"

search_space ={

}
def _preprocess_like_training(image_bgr: np.ndarray) -> torch.Tensor:
    img_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    img_rgb = cv2.resize(img_rgb, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_LINEAR)
    return torch.from_numpy(img_rgb).permute(2, 0, 1).contiguous().float() / 255.0

def training():
    # Загрузка модели YOLOv26
    model = YOLO("yolo26s.pt")
    try:
        model.train(
            data=str(YOLO_DATA_YAML),

            epochs=EPOCHS,
            imgsz=IMGSZ,
            batch=-1,
            device=DEVICE,

            seed=SEED,
            deterministic=True,

            workers=2,
            amp=True,

            project=str(YOLO_RUNS),
            name='experiment_1',
            exist_ok=True,

            val=True,
            plots=True,
            save=True,

            # Пока без аугментации, мне лень
            hsv_h=0.0,
            hsv_s=0.0,
            hsv_v=0.0,
            degrees=0.0,
            translate=0.0,
            scale=0.0,
            shear=0.0,
            perspective=0.0,
            flipud=0.0,
            fliplr=0.0,
            bgr=0.0,
            mosaic=0.0,
            mixup=0.0,
            cutmix=0.0,
            close_mosaic=0,
        )
    except Exception as e:
        print(e)
    return 

if __name__ =='__main__':
    training()