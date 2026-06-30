# Imports
import cv2
import numpy as np
import easyocr
from collections import Counter
import time

# CONFIGURATION
# 00000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000

# ROI Size
ROI_WIDTH = 0.5
ROI_HEIGHT = 0.5

# Blue Color Tolerance (HSV)
BLUE_LOWER = np.array([85, 25, 40], np.uint8)
BLUE_UPPER = np.array([135, 255, 255], np.uint8)

# Detection Settings
MIN_CONFIDENCE = 0.3  # Minimum OCR confidence
SKIP_FRAMES = 20  # Process every x frame (0 = all frames, 4th, 8th, 12th, ...)

# PRE-PROCESSING FUNCTIONS
# 11111111111111111111111111111111111111111111111111111111111111111111111111111111111111111111

# 1.1. Crop Frame to ROI
# Bottom-right ROI
def crop_roi(img):
    h, w = img.shape[:2]
    x1 = int((1.0 - ROI_WIDTH) * w)
    y1 = int((1.0 - ROI_HEIGHT) * h)
    return img[y1:h, x1:w].copy()

"""
# Bottom-left ROI
def crop_roi(img):
    h, w = img.shape[:2]
    x2 = int(ROI_WIDTH * w)
    y1 = int((1.0 - ROI_HEIGHT) * h)
    return img[y1:h, 0:x2].copy()

# Bottom-right ROI
def crop_roi(img):
    h, w = img.shape[:2]
    x1 = int((1.0 - ROI_WIDTH) * w)
    y1 = int((1.0 - ROI_HEIGHT) * h)
    return img[y1:h, x1:w].copy()

# Top-left ROI
def crop_roi(img):
    h, w = img.shape[:2]
    x2 = int(ROI_WIDTH * w)
    y2 = int(ROI_HEIGHT * h)
    return img[0:y2, 0:x2].copy()
    
# Top-right ROI
def crop_roi(img):
    h, w = img.shape[:2]
    x1 = int((1.0 - ROI_WIDTH) * w)
    y2 = int(ROI_HEIGHT * h)
    return img[0:y2, x1:w].copy()
"""

# 1.2. Detect Blue Panel/Bus in ROI and return bounding box
def find_blue_rect(roi_bgr):
    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, BLUE_LOWER, BLUE_UPPER)
    
    # Clean mask
    k = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=2)
    
    # Find contours
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if not cnts:
        return None
    
    # Keep the largest blob
    c = max(cnts, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(c)
    return (x, y, w, h)

# 1.3. Binarize bluepanel for OCR (Black txt on white)
def binarize_for_chars(panel_bgr):
    gray = cv2.cvtColor(panel_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.bilateralFilter(gray, d=7, sigmaColor=30, sigmaSpace=30)
    _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # Invert if necessary
    if np.mean(th) < 127:
        th = cv2.bitwise_not(th)
    
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, np.ones((2, 2), np.uint8), iterations=1)
    return th

# VIDEO PROCESSING CLASS
# 22222222222222222222222222222222222222222222222222222222222222222222222222222222222222222222

class BusVideoDetector:
    
    # Int EasyOCR
    def __init__(self, use_gpu=False):
        print("Initializing EasyOCR...")
        self.reader = easyocr.Reader(['en'], gpu=False, verbose=False) #disable GPU!
        print("Ready!\n")
        
    # Process frames from video
    def detect_from_frame(self, frame):
        # Step 1: Crop ROI
        roi = crop_roi(frame)
        
        # Step 2: Find blue panel
        blue_rect = find_blue_rect(roi)
        if blue_rect is None:
            return None, 0.0
        # Extract panel
        x, y, w, h = blue_rect
        panel = roi[y:y+h, x:x+w]
        
        # Step 3: Binarize
        binary_img = binarize_for_chars(panel)
        # Resize if needed
        h, w = binary_img.shape[:2]
        if h < 40:
            scale = 50 / h
            new_w = int(w * scale)
            new_h = int(h * scale)
            binary_img = cv2.resize(binary_img, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
        
        # Step 4: Feed into EasyOCR
        results = self.reader.readtext(binary_img, allowlist='0123456789', detail=1, paragraph=False)
        
        # Extract best result
        best_number = None
        best_conf = 0.0
        
        for (bbox, text, conf) in results:
            number = ''.join(filter(str.isdigit, text))
            if 2 <= len(number) <= 4 and conf > MIN_CONFIDENCE:
                if conf > best_conf:
                    best_number = number
                    best_conf = conf
        
        return best_number, best_conf
    
    def process_video(self, video_path):        
        # Open video
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print("ERROR: Could not open video file")
            return set()
        
        # Get and print video infos
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        duration = total_frames / fps if fps > 0 else 0
        frames_to_process = total_frames // SKIP_FRAMES
        
        print(f"Video Info:")
        print(f"  Path: {video_path}")
        print(f"  Total frames: {total_frames}")
        print(f"  FPS: {fps:.1f}")
        print(f"  Duration: {duration:.1f}s")
        print(f"  Processing every {SKIP_FRAMES}th frame")
        print(f"  Frames to process: ~{frames_to_process}\n")
        
        # Storage for detections
        all_detections = []  # List of (number, confidence, frame_idx)
        frame_idx = 0
        processed_count = 0
        start_time = time.time()
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Process every x frames
            if frame_idx % SKIP_FRAMES == 0:
                number, confidence = self.detect_from_frame(frame)
                processed_count += 1
                
                if number:
                    all_detections.append((number, confidence, frame_idx))
                    print(f"Frame {frame_idx:4d}: {number} (confidence: {confidence:.1%})")
                else:
                    print(f"Frame {frame_idx:4d}: No detection")
            
            frame_idx += 1
        
        cap.release()
        processing_time = time.time() - start_time
        
        # Benchmark
        print(f"\nProcessed {processed_count} frames in {processing_time:.2f}s")
        print(f"Average: {processing_time/processed_count:.2f}s per frame\n")
        
        if not all_detections:
            print("No bus numbers detected\n")
            return set()
        
        number_votes = Counter([num for num, _, _ in all_detections])
        
        unique_numbers = set()

        for number in number_votes.most_common():
            # Get all confidences for this number           
            unique_numbers.add(number)
        
        return unique_numbers
    
    # MAIN RUN
# 333333333333333333333333333333333333333333333333333333333333333333333333333333333333333333

if __name__ == "__main__":
    # Int detector
    detector = BusVideoDetector(use_gpu=False)

    # Process video
    video_path = r"xxx" # add Path to Video
    

    unique_numbers = detector.process_video(video_path)
    if unique_numbers:
        print(f"✅ Found {len(unique_numbers)} unique bus number(s):")
        for number in sorted(unique_numbers):
            print(f"   🚌 {number}")
    else:
        print("❌ No bus numbers detected in video")