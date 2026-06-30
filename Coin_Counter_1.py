import cv2 as cv2
import numpy as np
import math


#Configs
index = 1
cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
ret = cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
ret = cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
scale = 2
#Coin diameters
COIN_DIAM_MM = {
    0.05: 17.15*scale,
    0.10: 19.15*scale,
    0.20: 21.05*scale,
    0.50: 18.20*scale,
    1.00: 23.20*scale,
    2.00: 27.40*scale,
    5.00: 31.45*scale,
    }

#Functions

def gray_scale(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    kernel = np.ones((5,5), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=1)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)
    return thresh

def find_paper_corners(gray_image):
    contours, _ = cv2.findContours(gray_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    c = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(c)
    if area < 0.1 * (gray_image.shape[0] * gray_image.shape[1]):
        return None

    peri = cv2.arcLength(c, True)
    approx = cv2.approxPolyDP(c, 0.02 * peri, True)

    if len(approx) == 4:
        return approx.reshape(4, 2)

    rect = cv2.minAreaRect(c)
    box = cv2.boxPoints(rect)
    return box.astype(int)

def order_points(pts):
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1)

    rect[0] = pts[np.argmin(s)]      # oben links
    rect[1] = pts[np.argmin(diff)]   # oben rechts
    rect[2] = pts[np.argmax(s)]      # unten rechts
    rect[3] = pts[np.argmax(diff)]   # unten links

    return rect

def detect_coins(warped):
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)

    # coins white on black paper
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    k = np.ones((3, 3), np.uint8)
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, k, iterations=1)
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, k, iterations=2)

    cnts, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    coins = []
     
    for c in cnts:
        area = cv2.contourArea(c)
        if area < 200:   # ign noise
            continue

        (x, y), r = cv2.minEnclosingCircle(c)
        diam_mm = 2 * r 

        coins.append((x, y, r, diam_mm, c))
    
    return coins

def classify_by_diameter(d, table, tol=3.0):
    best_val, best_err = None, 1e9
    for val, ref in table.items():
        err = abs(d - ref)
        if err < best_err:
            best_err, best_val = err, val
    return (best_val if best_err <= tol else None)


def count_coins(warped):
    coins = detect_coins(warped)

    total = 0.0
    out = warped.copy()

    for (x, y, r, dmm, _) in coins:
        value = classify_by_diameter(dmm, COIN_DIAM_MM)

        if value is not None:
            total += value
            

        cx, cy = int(x), int(y)
        rr = int(r)

        value = value or 0

        if value > 0:
            cv2.circle(out, (cx, cy), rr, (0, 0, 255), 1)
            cv2.circle(out, (cx, cy), rr, (0, 255, 0), 1)
            cv2.putText(out, f"{value:.2f}",
                    (cx - 30, cy - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (0, 0, 255), 1)

    cv2.putText(out, f"TOTAL: {total:.2f} CHF",
                (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (255, 255, 255), 2)

    return out, total

#Main
if not cap.isOpened():
    raise IOError("Cannot open camera")

while True: 
    success, frame = cap.read()
    if not success:
        print("fail")
        break

    binary = gray_scale(frame)

    paper_corners = find_paper_corners(binary)

    warped = np.zeros((210*scale, 297*scale, 3), dtype=np.uint8)

    
    if paper_corners is not None:
        src_points = order_points(paper_corners)
        dst_points = np.array([[0, 0], [297*scale, 0], [297*scale, 210*scale], [0, 210*scale]], dtype="float32")
        H = cv2.getPerspectiveTransform(src_points, dst_points)
        warped = cv2.warpPerspective(frame, H, (297*scale, 210*scale))

    coins_view, total = count_coins(warped)

    cv2.imshow("Original", frame)
    cv2.imshow("Warped + Coins + Total", coins_view)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()