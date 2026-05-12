import cv2
import numpy as np
import tensorflow as tf

# تحميل الموديل
model = tf.saved_model.load("saved_model")

# استخراج inference function
infer = model.signatures["serving_default"]

# تحميل Face Detector
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# فتح الكاميرا
cap = cv2.VideoCapture(0)

# أسماء الكلاسات
classes = ["Mask", "No Mask"]

while True:

    ret, frame = cap.read()

    if not ret:
        break

    # تحويل الصورة لـ Gray
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # اكتشاف الوجوه
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(60, 60)
    )

    for (x, y, w, h) in faces:

        # قص الوجه
        face = frame[y:y+h, x:x+w]

        # Resize
        face = cv2.resize(face, (128, 128))

        # Normalize
        face = face / 255.0

        # تحويل الشكل المناسب للموديل
        face = np.expand_dims(face, axis=0).astype(np.float32)

        # Prediction
        prediction = infer(tf.constant(face))

        # استخراج النتيجة
        prediction = list(prediction.values())[0].numpy()

        class_id = np.argmax(prediction)
        confidence = np.max(prediction)

        # النص
        label = f"{classes[class_id]} : {confidence:.2f}"

        # اللون
        color = (0, 255, 0) if class_id == 0 else (0, 0, 255)

        # رسم مستطيل
        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)

        # كتابة النتيجة
        cv2.putText(
            frame,
            label,
            (x, y-10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2
        )

    # عرض الكاميرا
    cv2.imshow("Face Mask Detection", frame)

    # للخروج اضغط q
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# قفل الكاميرا
cap.release()
cv2.destroyAllWindows()