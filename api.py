import os
import gdown
import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile
from ultralytics import YOLO
import uvicorn

app = FastAPI()

# --- 1. إعدادات الموديل والتحميل من Drive ---
FILE_ID = "1a5rF6BOA_ZwuA3ETSNuQIH4XFiwQ_E-k"
drive_url = f"https://drive.google.com/uc?export=download&id={FILE_ID}"
model_path = "best.pt"

# كود بيتحقق لو الموديل مش موجود يحمله فوراً
if not os.path.exists(model_path):
    print("جاري تحميل موديل اكتشاف الحفر من Google Drive...")
    try:
        gdown.download(drive_url, model_path, quiet=False)
    except Exception as e:
        print(f"حدث خطأ أثناء التحميل: {e}")

# تحميل الموديل باستخدام Ultralytics
model = YOLO(model_path)


# --- 2. الـ Endpoints ---

@app.get("/")
def home():
    return {
        "status": "Online",
        "project": "Pothole Detection System",
        "model": "YOLOv8 Loaded"
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    # قراءة الصورة المرفوعة
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    # عمل التنبؤ (Inference)
    results = model(img)

    # تجهيز النتائج لإرسالها لـ Flutter
    detections = []
    for r in results:
        for box in r.boxes:
            detections.append({
                "class": model.names[int(box.cls)],
                "confidence": float(box.conf),
                "bbox": box.xyxy.tolist()  # الإحداثيات (x1, y1, x2, y2)
            })

    return {
        "count": len(detections),
        "detections": detections
    }


# --- 3. تشغيل السيرفر (متوافق مع Render) ---
if __name__ == "__main__":
    # Render بيدي بورت ديناميكي من عنده
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)