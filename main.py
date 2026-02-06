from ultralytics import YOLO
import cv2
#import model_get

def show_resized(name, img, scale=0.3):
    resized = cv2.resize(img, (0, 0), fx=scale, fy=scale)
    cv2.imshow(name, resized)


model = YOLO("runs/detect/train/weights/best.pt")
results = model.predict("test_image5.jpg", conf=0.4)
#results[0].show()  # or results[0].plot() with cv2.imshow

num_leaves = len(results[0].boxes)
print(f"Leaf count 40% conf: {num_leaves}")

annotated_img = results[0].plot()
show_resized("High confidence Leaf detection", annotated_img)
cv2.waitKey(0)
cv2.destroyAllWindows()