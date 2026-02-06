# plant_analysis.py

import cv2
import numpy as np
import matplotlib.pyplot as plt


# --- CONFIG ---
IMG_PATH = 'test_image2.jpg'  # Replace with your image path

# --- Load Image ---
def load_image(path):
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Image not found at {path}")
    return img

# --- Preprocess Image ---
def preprocess_image(img):
    blurred = cv2.GaussianBlur(img, (5, 5), 0)
    gray = cv2.cvtColor(blurred, cv2.COLOR_BGR2GRAY)

    # --- NEW: Green mask ---
    hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
    #temporary for green testing:::
    lower_green = np.array([25, 30, 30])   # Hue, Saturation, Value
    upper_green = np.array([95, 255, 255])
    green_mask = cv2.inRange(hsv, lower_green, upper_green)
    
    #isolated plant in color: 
    result = cv2.bitwise_and(blurred, blurred, mask=green_mask)
    #show_resized('result', result)

    return gray, blurred, green_mask, result

def show_resized(name, img, scale=0.3):
    resized = cv2.resize(img, (0, 0), fx=scale, fy=scale)
    cv2.imshow(name, resized)


# --- Edge Detection ---
def detect_edges(img_gray):
    edges = cv2.Canny(img_gray, 40, 120)
    return edges

# --- Contour Detection ---
def find_contours(edges):
    contours, _ = cv2.findContours(edges.copy(), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    return contours

# --- Analyze Plant ---
def analyze_plant(original_img, green_mask, result): # not in use
    kernel = np.ones((5, 5), np.uint8)
    cleaned_mask = cv2.morphologyEx(green_mask, cv2.MORPH_OPEN, kernel)

    gray = cv2.cvtColor(result, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    #edges = cv2.Canny(blurred, threshold1=30, threshold2=100)

    #contours, _ = cv2.findContours(edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    contours, _ = cv2.findContours(cleaned_mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE) #retr_tree -> retr_external
    #cv2.drawContours(cleaned_mask, contours, -1, (255, 0, 0), lineType=cv2.LINE_AA)
    #show_resized("WITH CONTOURS", cleaned_mask)

    annotated = cv2.cvtColor(green_mask, cv2.COLOR_GRAY2BGR)

    leaf_count = 0
    stem_count = 0

    #annotated = original_img.copy()

    for i, cnt in enumerate(contours):
        area = cv2.contourArea(cnt)
        if area < 1000:
            continue

        x, y, w, h = cv2.boundingRect(cnt)

        # Draw bounding rectangle
        cv2.rectangle(annotated, (x, y), (x + w, y + h), (255, 255, 0), 1)

        # Optional: draw the contour itself in blue
        cv2.drawContours(annotated, [cnt], -1, (255, 0, 0), 1)

        # Draw index number at the center
        cx = x + w // 2
        cy = y + h // 2
        cv2.putText(annotated, f"{i}", (cx, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

        # Print for debugging
        print(f"Contour {i}: x={x}, y={y}, w={w}, h={h}, area={area}")

        roi = cleaned_mask[y:y+h, x:x+w]
        
        perimeter = cv2.arcLength(cnt, True)
        circularity = 4 * np.pi * area / (perimeter ** 2) if perimeter > 0 else 0
        aspect_ratio = float(w) / h if h != 0 else 0
        
        # check if mostly black contour::::::
        # Count number of green (white/255) pixels vs total
        green_pixels = np.sum(roi == 255)
        total_pixels = w * h
        green_ratio = green_pixels / total_pixels

        # Skip if mostly black
        if green_ratio < 0.5:  # You can adjust this threshold
            continue

        if circularity > 0.3 or 0.8 > aspect_ratio > 1.1:
            label = "Leaf"
            color = (0, 255, 0)
            leaf_count += 1
        else:
            label = "Stem"
            color = (128, 0, 255)
            stem_count += 1

        cv2.rectangle(annotated, (x, y), (x + w, y + h), color, 2)
        cv2.putText(annotated, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    #show_resized("Green Mask", green_mask)
    show_resized("Cleaned Mask", cleaned_mask)
    show_resized("Annotated", annotated)

    print(f"[INFO] Leaves Detected: {leaf_count}")
    print(f"[INFO] Stems Detected: {stem_count}")

    return leaf_count, stem_count, annotated


def detect_leaves(result_image, green_mask):
    # Step 1: Convert to grayscale and blur
    gray = cv2.cvtColor(result_image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # Step 2: Adaptive threshold to find bright edges
    thresh = cv2.adaptiveThreshold(
        blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, 11, 3
    )

    # Step 3: Mask with green_mask to ignore background
    masked = cv2.bitwise_and(thresh, thresh, mask=green_mask)

    # Step 4: Morph to remove noise and fill gaps
    kernel = np.ones((3, 3), np.uint8)
    cleaned = cv2.morphologyEx(masked, cv2.MORPH_OPEN, kernel, iterations=1)
    cleaned = cv2.dilate(cleaned, kernel, iterations=1)

    # Step 5: Find contours
    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    annotated = result_image.copy()
    leaf_count = 0

    for i, cnt in enumerate(contours):
        area = cv2.contourArea(cnt)
        if area < 500 or area > 20000:
            continue

        x, y, w, h = cv2.boundingRect(cnt)
        roi = cleaned[y:y+h, x:x+w]
        black_ratio = np.sum(roi == 0) / (w * h)
        if black_ratio > 0.4:
            continue  # Mostly black? Probably not a real leaf

        # Optional shape filter: extent (ratio of area to bounding box area)
        extent = area / (w * h)
        if extent < 0.2:
            continue

        # Draw and label
        cv2.rectangle(annotated, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(annotated, f"Leaf {leaf_count+1}", (x, y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        leaf_count += 1

    # Show debug views
    show_resized("Thresholded", thresh)
    show_resized("Masked + Cleaned", cleaned)
    show_resized("Detected Leaves", annotated)

    print(f"[INFO] Leaves Detected: {leaf_count}")
    return annotated, leaf_count



# --- Suggest Care (Placeholder) ---
def suggest_care(leaf_count, stem_count):
    print("\n--- Plant Care Suggestions ---")
    print(f"Detected leaves: {leaf_count}, stems: {stem_count}")
    
    if leaf_count < 3:
        print("Suggest: Add more light, monitor watering.")
    if stem_count > leaf_count:
        print("Suggest: Possible legginess, move plant to brighter spot.")
    if leaf_count > 10:
        print("Suggest: Looks healthy! Maintain current care.")

def old_edge_detect(img): # not in use
    edges = cv2.Canny(img, 20, 700)
    
    image_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    edges = cv2.Canny(image_rgb, 100, 700)

    fig, axs = plt.subplots(1, 2, figsize=(7, 4))
    #axs[0].imshow(image_rgb), axs[0].set_title('Original Image')
    #axs[1].imshow(edges), axs[1].set_title('Image Edges')

    for ax in axs:
        ax.set_xticks([]), ax.set_yticks([])

    plt.tight_layout()
    plt.show()
    # Optionally show with matplotlib
    plt.figure(figsize=(7, 4))
    plt.subplot(1, 2, 1)
    plt.imshow(img)
    plt.title("Original Image")
    plt.axis('off')

    plt.subplot(1, 2, 2)
    plt.imshow(edges, cmap='gray')  # Use cmap to show grayscale
    plt.title("Image Edges")
    plt.axis('off')

    plt.tight_layout()
    plt.show()

    return edges

# --- Main ---
def main():
    img = load_image(IMG_PATH)
    gray, blurred, green_mask, result = preprocess_image(img)
    edges = detect_edges(result)
    #contours = find_contours(edges)
    #leaf_count, stem_count, annotated_img = analyze_plant(colored.copy(), green_mask, result)
    #suggest_care(leaf_count, stem_count)

    #testing::
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)

    
    #show_resized("Green Mask", green_mask)
    #show_resized("Processed", colored)
    #show_resized("OG image?", annotated_img)

    #show_resized("Hue", h)
    #show_resized("Saturation", s)
    #show_resized("Value", v)

    annotated_img, leaf_count = detect_leaves(result, green_mask)
    print(f"Detected {leaf_count} leaves.")

    show_resized("Edges", edges)
    show_resized("Annot", annotated_img)


    # Show results with OpenCV    
    #cv2.imshow("Green Mask", green_mask)
    #cv2.imshow("Original", colored)
    #cv2.imshow("Edges", edges)
    #cv2.imshow("Analysis", annotated_img)
    # cv2.imshow("Hue", h)
    # cv2.imshow("Saturation", s)
    # cv2.imshow("Value", v)



    # Wait for 'q' or Esc key to close
    while True:
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:
            break
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()





'''import cv2
import numpy as np

img = cv2.imread("test_image1.jpg")
class PlantAnalyzer():
    def __init__(self):c
        self.image = None
    


def main():
    analyzer = PlantAnalyzer()

    image = "test_image1.jpg"
'''
