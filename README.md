# Automatic License Plate Recognition (ALPR) Engine

A modular, end-to-end Computer Vision and Deep Learning pipeline designed to locate, segment, and recognize Indian vehicle license plates (Standard and BH series) from cropped plate images. The system couples a custom-trained Convolutional Neural Network (CNN) with dynamic geometric heuristics and structural post-processing to achieve high-accuracy alphanumeric extraction without relying on brute-force trail-and-error adjustments.

---

## Project Evolution: From Standard OCR to Context-Aware ALPR

### 1. The Baseline OCR Phase
The project initiated as a standard Optical Character Recognition (OCR) task utilizing the EMNIST (ByClass) dataset. Initial implementations focused purely on basic binary thresholding, contour extraction (`cv2.RETR_EXTERNAL`), and feeding raw matrices into a 36-class CNN (10 digits + 26 uppercase letters) optimized via Optuna hyperparameter tuning.

### 2. Real-World Failure Modes & Engineering Solutions
Transitioning from isolated character datasets to real-world license plate images exposed several systemic computer vision failure modes. The pipeline evolved through targeted structural constraints:

* **The EMNIST Transposition Trap:** Initial inference passes on perfect contours yielded structural mismatches (e.g., predicting `RUU8ZDNMUR` for `22BH6517A`). This was traced back to EMNIST's underlying matrix formatting (images are natively stored rotated 90° clockwise and horizontally flipped).
    * *Solution:* Integrated explicit spatial transformations (`cv2.rotate` and `cv2.flip`) immediately prior to inference normalization.
* **The Enclosure Contouring Trap (0002 Character Drop):** Utilizing `cv2.RETR_EXTERNAL` failed when license plate outer borders formed fully enclosed continuous white contours, masking inner text. Switching to `cv2.RETR_LIST` solved the missing character issue but introduced duplicate internal loops (e.g., capturing the inside hole of a `0` or `A`).
    * *Solution:* Implemented an internal-suppression algorithm sorting bounding boxes by area and discarding any contour whose center point fell inside an already registered larger bounding box.
* **Statistical Profiling for Noise Suppression:** Artifacts like bumper shadows, rivets, and the Google Lens watermark generated rogue high-altitude contours. Fixed pixel-height gating failed when image resolution or camera distance scaled.
    * *Solution:* Engineered a dynamic Y-axis baseline filter using the median coordinate and median height of all valid text boxes ($|Y_{cnt} - Y_{median}| < 0.5 \times H_{median}$).
* **Accommodating Heterogeneous Aspect Ratios:** Narrow characters (like `1` or `J`) skewed the statistical median area, causing wide characters (like `C` or `0`) to drop out under tight boundaries.
    * *Solution:* Expanded the compliant area profile dynamically to a flexible variance band ($0.3 \times \text{Area}_{median} < \text{Area}_{cnt} < 3.0 \times \text{Area}_{median}$).

---

## Pipeline Architecture

The complete system pipeline is split into three clean, uncoupled scripts:
\[ Raw Image Input ]
│
▼

Preprocessing (preprocess.py)  ──► Grayscale, Bilateral Noise Filtering, Adaptive Gaussian Inversion
│
▼

Segmentation (segment.py)      ──► Contour filtering, Overlap removal, Padding to 28x28 Square, EMNIST Flipping
│
▼

Inference (cv2_test.py)        ──► CNN Layer Array Pass ──► Lexical Grammar Post-Processor (Standard vs BH)
│
▼
[ Database Lookup ]                  ──► Queries vehicle_database.csv ──► Returns Owner/Vehicle Intelligence


### Lexical Grammar Post-Processing
To fix typical character ambiguities inherent to handwritten dataset weights (such as `0` vs `O`, `1` vs `I`, or `8` vs `B`), a positional syntax engine automatically forces character correction based on Indian registration formats:
* **Standard Plates (`LL DD LL DDDD`):** Enforces letters at positions [0,1], digits at [2,3], and digits at the final four trailing spaces.
* **BH Series (`DD LL DDDD LL`):** Dynamically triggers if the string leads with a digit, altering the validation mask to enforce digits at [0,1] and [4,5,6,7] while processing the intervening indices as letters.

---

## Performance Matrix

* **CNN Validation Accuracy:** 92.3% (Trained on filtered EMNIST ByClass subset, bounded to 36 classes).
* **Target Classes:** 0-9, A-Z (Lowercase characters deliberately omitted to minimize feature maps confusion).

---

## Getting Started

### Installation
```bash
pip install -r requirements.txt
Execution
Ensure your trained model binary is placed inside models/ and execute the core verification script:

Bash
python src/cv2_test.py

### Why this is a good portfolio structure:
* **It uses structural terms:** Instead of using casual language, it explains things like `Lexical Grammar Post-Processing` and `Internal-suppression algorithm`, which are standard industry descriptions of what your code is executing.
* **It highlights the challenges:** Showing how you systematically discovered the EMNIST rotation quirk or fixed the wide-character drop issue proves your problem-solving depth.

Now you have a complete, professional repository footprint online! Whenever you pull logs from your other AI sessions, you can easily paste them right into the `Project Evolution` section of this file.
