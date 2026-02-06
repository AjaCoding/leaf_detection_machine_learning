import os
import csv
import tensorflow as tf
import keras as keras
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import random
import shutil
#import squarify
import cv2
import matplotlib.image as mpimg
import seaborn as sns
import sklearn
import ultralytics
from sklearn.model_selection import train_test_split
from ultralytics import YOLO

sns.set_style('darkgrid')

# ***********FUNCTIONS***************


def csv_to_dataframe(filepath, columns):
    annotations = []
    with open(filepath, newline='') as csvfile:
        reader = csv.reader(csvfile)
        next(reader)  # skip header
        for row in reader:
            image_id, width, height, bbox_str = row
            bbox = [float(x) for x in bbox_str.strip('[]').split(',')]
            annotations.append({
                'image_id': image_id,
                'width': int(width),
                'height': int(height),
                'bbox': bbox
            })
    return annotations

def calc_percentage(df_full, df_subset, col_name):
    total = len(df_full[col_name].unique())
    subset = len(df_subset[col_name].unique())
    return round((subset / total) * 100, 2)

import yaml

def create_yaml_data(file_name, path, data):
    os.makedirs(path, exist_ok=True)
    full_path = os.path.join(path, file_name + '.yaml')
    with open(full_path, 'w') as outfile:
        yaml.dump(data, outfile, default_flow_style=False)
    print(f"YAML saved to: {full_path}")

import shutil

def move_images_to_directory(df, src_dir, dst_dir):
    os.makedirs(dst_dir, exist_ok=True)
    for filename in df['image_id'].unique():
        src_path = os.path.join(src_dir, filename)
        dst_path = os.path.join(dst_dir, filename)
        shutil.copy(src_path, dst_path)

def dataframe_yolofiles(df, label_dir):
    os.makedirs(label_dir, exist_ok=True)
    for image_id, group in df.groupby('image_id'):
        txt_filename = os.path.splitext(image_id)[0] + '.txt'
        txt_path = os.path.join(label_dir, txt_filename)
        with open(txt_path, 'w') as f:
            for _, row in group.iterrows():
                x, y, w, h = row['bbox']
                img_w, img_h = row['width'], row['height']
                # Normalize bbox coordinates
                x_center = (x + w / 2) / img_w
                y_center = (y + h / 2) / img_h
                w /= img_w
                h /= img_h
                f.write(f"0 {x_center} {y_center} {w} {h}\n")



# YOLO expects: class x_center y_center width height (all normalized)
def annotate_full_image_bboxes(image_paths, label_dir, class_idx=0):
    import os
    from PIL import Image
    os.makedirs(label_dir, exist_ok=True)
    for img_path in image_paths:
        img = Image.open(img_path)
        w, h = img.size
        # One box covering entire image
        x_c, y_c, bw, bh = 0.5, 0.5, 1.0, 1.0
        txt_path = os.path.join(label_dir, os.path.splitext(os.path.basename(img_path))[0] + '.txt')
        with open(txt_path, 'w') as f:
            f.write(f"{class_idx} {x_c} {y_c} {bw} {bh}\n")



# Reproducibility
random_seed = 42
random.seed(random_seed)

# Show versions of the imported libraries
pd.DataFrame({
    'Library': ['ultralytics','tensorflow','keras','csv','cv2','pandas','matplotlib','sklearn','sns'], 
    'Version': [ultralytics.__version__,tf.__version__,keras.__version__,csv.__version__,cv2.__version__,pd.__version__,matplotlib.__version__,sklearn.__version__,sns.__version__]
})

# continue
columns_name = ['image_id', 'width', 'height', 'bbox']
csv_filepath = 'C:/Users/ajabr/OneDrive/Desktop/Python/Plant_analysis/input/leaf-detection/train.csv'
annotations = csv_to_dataframe(csv_filepath,columns_name)  
df = pd.DataFrame(annotations)

# Split the DataFrame into training(80%) and validation with test(20%) based on the unique file names
unique_filenames = df['image_id'].unique()
train_filenames, val_test_filenames = train_test_split(unique_filenames, test_size=0.2, random_state=random_seed)
train_df = df[df['image_id'].isin(train_filenames)]

# 10% for validation and 10% for test
val_filenames, test_filenames = train_test_split(val_test_filenames, test_size=0.5, random_state=random_seed)
val_df = df[df['image_id'].isin(val_filenames)]
test_df = df[df['image_id'].isin(test_filenames)]

test_percentage = calc_percentage(df,test_df,'image_id')  # function issue too
print(f'Elements in test_df({test_percentage}%):',len(test_df['image_id'].unique()))
test_df.head()

# 

#get bboxes for plantvillage
#village_path = 'C:/Users/ajabr/OneDrive/Desktop/Python/Plant_analysis/working/plantvillage_augmented/plantvillage'
#annotate_full_image_bboxes(village_path, '{village_path}/train')

#Creation of yaml file:   # IS NOT CURRENT YET !!!! NEED TO CONFIGURE FOLDERS/PATH CORRECTLY
output_dir = 'C:/Users/ajabr/OneDrive/Desktop/Python/Plant_analysis/working'
datapath_one = '{output_dir}/yolo_dataset_leafdetection'  # edited for new plantvillage stuff
#village_path = '{output_dir}/plantVillage' # edited 8/11  for plantvillage
yaml_file_name = 'data'


# 1. Annotate all PlantVillage images

village_path = r"C:/Users/ajabr/OneDrive/Desktop/Python/Plant_analysis/working/plantVillage"

# This will recursively grab all .jpg and .png files in all subfolders
pv_images = []
for root, dirs, files in os.walk(village_path):
    for file in files:
        if file.lower().endswith(('.jpg', '.png')):
            pv_images.append(os.path.join(root, file))

print(f"Found {len(pv_images)} PlantVillage images.")
annotate_full_image_bboxes(
    pv_images,
    r"C:/Users/ajabr/OneDrive/Desktop/Python/Plant_analysis/working/plantvillage/train/labels"
)

# 2. Copy images to the images folder
for img_path in pv_images:
    shutil.copy(img_path, r"C:/Users/ajabr/OneDrive/Desktop/Python/Plant_analysis/working/plantvillage/train/images")


# 3. Update YAML to include both datasets
yaml_data = {
    'train': [
        f'{datapath_one}/train/images',
        f'{village_path}/train/images'
    ],
    'val': f'{output_dir}/yolo_dataset_leafdetection/valid/images',
    'test': f'{output_dir}/yolo_dataset_leafdetection/test/images',
    'nc': 1,
    'names': ['leaf']
}
create_yaml_data('data', output_dir, yaml_data)




#create_yaml_data(yaml_file_name,output_dir,yaml_data)   #   function issue


paths_all_images = 'C:/Users/ajabr/OneDrive/Desktop/Python/Plant_analysis/input/leaf-detection/train/'

# Data for train
txt_files_train = f'{output_dir}/train/labels'
img_files_train = f'{output_dir}/train/images'
move_images_to_directory(train_df, paths_all_images, img_files_train)  # function issue
dataframe_yolofiles(train_df, txt_files_train)    # function issue

# Data for validation
txt_files_val = f'{output_dir}/valid/labels'
img_files_val = f'{output_dir}/valid/images'
move_images_to_directory(val_df, paths_all_images, img_files_val)
dataframe_yolofiles(val_df, txt_files_val)

# Data for test
txt_files_test = f'{output_dir}/test/labels'
img_files_test = f'{output_dir}/test/images'
move_images_to_directory(test_df, paths_all_images, img_files_test)
dataframe_yolofiles(test_df, txt_files_test)


height = 640
# Loading a pretrained model
model = YOLO('yolov8n.pt')

# Training the model
model.train(data = 'C:/Users/ajabr/OneDrive/Desktop/Python/Plant_analysis/working/yolo_dataset_leafdetection/data.yaml',
            epochs = 2,
            imgsz = height,
            seed = random_seed,
            batch = 8,
            workers = 4)

'''  yaml_data = {
    'train': f'{datapath_one}/train/images' + f'{datapath_single_leaves}/train/images',
    'val': f'{output_dir}/valid/images',
    'test': f'{output_dir}/test/images',
    'format':'line_break',
    'nc': 1,
    'names': ['leaf']
}'''