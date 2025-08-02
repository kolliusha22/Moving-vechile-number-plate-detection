import os
import cv2
import numpy as np
import pytesseract
import easyocr


plat_detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_russian_plate_number.xml")


video_path = os.path.join("Data", "try1.mp4")
cap = cv2.VideoCapture(video_path)
if not os.path.exists(video_path):
    print(f"[ERROR] Video file not found at: {video_path}")
    exit()



if not cap.isOpened():
    print('[ERROR] Could not open video file.')
    exit()
ret, frame = cap.read()
print("[DEBUG] ret:", ret)
if ret:
    print("[DEBUG] Frame shape:", frame.shape)
def get_vehicle_type(plate_img):

    plate_img = cv2.resize(plate_img, (100, 30))
    avg_color = cv2.mean(plate_img)[:3]
   
    hsv = cv2.cvtColor(plate_img, cv2.COLOR_BGR2HSV)
    avg_hsv = np.mean(hsv.reshape(-1, 3), axis=0)
    h, s, v = avg_hsv

    if 35 < h < 85 and s > 50 and v > 50:
        return "Public Vehicle"
  
    else:
        return "Private Vehicle"
def get_state(plate_text):
    state_codes = {
        "AP": "Andhra Pradesh",
        "TS": "Telangana",
        "TN": "Tamil Nadu",
        "KL": "Kerala",
        "DL": "Delhi",



    }
    plate_text = plate_text.upper().strip()
    plate_text = plate_text.replace(" ", "") 
    for code in state_codes:
        if plate_text.startswith(code):
            return state_codes[code]
    return "Unknown State"

def correct_plate_text(text):
    corrections = {
        "AO": "D",
        "1": "I",
        "B": "8",
        "I": "T",
        "8": "6",
        "L": "4",
        "G": "9",
        "2": "Z",
        "T": "1"
    }
    for wrong, right in sorted(corrections.items(), key=lambda x: -len(x[0])):
        text = text.replace(wrong, right)
    return text

while True:
    ret, frame = cap.read()

    if not ret:
        print('[INFO] End of video or cannot fetch the frame.')
        break

    gray_video = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    plates = plat_detector.detectMultiScale(
        gray_video, scaleFactor=1.2, minNeighbors=5, minSize=(25, 25)
    )
    
    for i, (x, y, w, h) in enumerate(plates):
        cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)

        pad_x = int(0.15 * w) 
        pad_y = int(0.20 * h) 
        x1 = max(x - pad_x, 0)
        y1 = max(y - pad_y, 0)
        x2 = min(x + w + pad_x, frame.shape[1])
        y2 = min(y + h + pad_y, frame.shape[0])

        plate_img = frame[y1:y2, x1:x2]

        filename = f'plate_{i}.jpg'
        cv2.imwrite(filename, plate_img)


        plate_gray = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)
        plate_gray = cv2.resize(plate_gray, (400, 120))
        plate_gray = cv2.bilateralFilter(plate_gray, 11, 17, 17)
        kernel = np.array([[0, -1, 0], [-1, 5,-1], [0, -1, 0]])
        plate_sharp = cv2.filter2D(plate_gray, -1, kernel)
        alpha = 1.5
        beta = 20
        plate_enhanced = cv2.convertScaleAbs(plate_sharp, alpha=alpha, beta=beta)
        plate_thresh = cv2.adaptiveThreshold(
            plate_enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 2
        )
        cv2.imwrite(f'plate_preprocessed_{i}.jpg', plate_thresh)

    
        plate_text_tess = pytesseract.image_to_string(
            plate_thresh,
            config='--oem 3 --psm 7 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'
        )
        plate_text_tess = plate_text_tess.strip().replace(" ", "").replace("\n", "")
        plate_text_tess = correct_plate_text(plate_text_tess)
        print(f"[OCR] Tesseract: '{plate_text_tess}'")
       
        reader = easyocr.Reader(['en'])
        result = reader.readtext(plate_img)
        if result:
            plate_text_easy = result[0][1].upper().replace(" ", "")
            plate_text_easy = correct_plate_text(plate_text_easy)
            print(f"[EasyOCR] Extracted text: '{plate_text_easy}'")
            plate_text = plate_text_easy
        else:
            plate_text = plate_text_tess

        state = get_state(plate_text)
        vehicle_type = get_vehicle_type(plate_img)
        info_text = f"{plate_text} | {state}, {vehicle_type}"
        cv2.putText(
            frame,
            info_text,
            org=(x, y + h + 20),
            fontFace=cv2.FONT_HERSHEY_COMPLEX,
            fontScale=0.7,
            color=(0, 255, 0),
            thickness=2
        )

    
    cv2.imshow('Video', frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


cap.release()
cv2.destroyAllWindows()