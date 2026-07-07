import numpy as np
import cv2

def extract_character_images(original_img, binary_img):
    contours, _ = cv2.findContours(binary_img.copy(), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    img_h, img_w = binary_img.shape
    
    rough_boxes = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if (0.1 * img_h) < h < (0.9 * img_h) and (0.1 < (w / float(h)) < 1.5):
            rough_boxes.append((x, y, w, h, cnt))
            
    rough_boxes.sort(key=lambda b: b[2] * b[3], reverse=True)
    no_overlap_boxes = []
    
    for b in rough_boxes:
        x, y, w, h, cnt = b
        cx, cy = x + w/2, y + h/2
        if not any(kx < cx < kx + kw and ky < cy < ky + kh for kx, ky, kw, kh, _ in no_overlap_boxes):
            no_overlap_boxes.append(b)

    if not no_overlap_boxes:
        return [], []

    # some more filtering after trials
    median_y = np.median([b[1] for b in no_overlap_boxes])
    median_h = np.median([b[3] for b in no_overlap_boxes])
    baseline_boxes = [b for b in no_overlap_boxes if abs(b[1] - median_y) < (0.5 * median_h)]

    if not baseline_boxes:
        return [], []
    areas = [b[2] * b[3] for b in baseline_boxes]
    median_area = np.median(areas)
    
    consistent_boxes = [b for b in baseline_boxes if (0.3 * median_area) < (b[2] * b[3]) < (3.0 * median_area)]
    
    if len(consistent_boxes) > 10:
        consistent_boxes.sort(key=lambda b: abs((b[2] * b[3]) - median_area))
        consistent_boxes = consistent_boxes[:10]

    processed_characters = []
    for x, y, w, h, cnt in consistent_boxes:
        raw_crop = binary_img[y:y+h, x:x+w]
        max_dim = max(h, w)
        
        square_canvas = np.zeros((max_dim, max_dim), dtype=np.uint8)
        off_y, off_x = (max_dim - h) // 2, (max_dim - w) // 2
        square_canvas[off_y:off_y+h, off_x:off_x+w] = raw_crop
        
        pad = int(max_dim * 0.15)
        padded = cv2.copyMakeBorder(square_canvas, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
        
        cnn_ready_image = cv2.flip(cv2.rotate(cv2.resize(padded, (28, 28), interpolation=cv2.INTER_AREA), cv2.ROTATE_90_CLOCKWISE), 1)
        
        processed_characters.append((x + (w // 2), cnn_ready_image, (x, y, w, h)))

    processed_characters.sort(key=lambda item: item[0])
    
    return [item[1] for item in processed_characters], [item[2] for item in processed_characters]