import numpy as np
import cv2 

min_confidence = 0.5  # Minimum confidence untuk deteksi wajah

# Load model
net = cv2.dnn.readNetFromCaffe(
    "meeting6/face_detection/models/deploy.prototxt.txt",
    "meeting6/face_detection/models/res10_300x300_ssd_iter_140000.caffemodel"
)

# Akses webcam
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

while True:
    ret, frame = cap.read()
    if not ret:
        print("Gagal mengambil frame dari webcam")
        break

    height, width = frame.shape[:2]

    # Siapkan input blob
    blob = cv2.dnn.blobFromImage(
        cv2.resize(frame, (300, 300)), 
        1.0, 
        (300, 300), 
        (104.0, 117.0, 123.0)
    )
    net.setInput(blob)
    detections = net.forward()

    # Deteksi wajah
    for i in range(0, detections.shape[2]):
        confidence = detections[0, 0, i, 2]
        if confidence > min_confidence:
            box = detections[0, 0, i, 3:7] * np.array([width, height, width, height])
            (startX, startY, endX, endY) = box.astype("int")
            text = "{:.2f}%".format(confidence * 100)
            y = startY - 10 if startY - 10 > 10 else startY + 10

            # Gambar kotak & label
            cv2.rectangle(frame, (startX, startY), (endX, endY), (0, 0, 255), 2)
            cv2.putText(frame, text, (startX, y), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 2)

    # Tampilkan hasil
    cv2.imshow("Frame", frame)

    # Tekan 'q' untuk keluar
    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break

# Bersihkan
cap.release()
cv2.destroyAllWindows()