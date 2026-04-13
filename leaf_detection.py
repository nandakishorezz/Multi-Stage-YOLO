#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import os
import shutil

# 1. DEFINE YOUR PATHS
# Update this path to where your 'RiceLeafDisease' folder actually is
base_dataset_path = r'C:\Users\nanda\Downloads\seg-dataset\RiceLeafDisease'

# These are the disease folders containing the Severity sub-folders
disease_folders = ['b150', 'bb150', 'bs150']

def consolidate_folders(base_path, diseases):
    for disease in diseases:
        disease_path = os.path.join(base_path, disease)

        # 2. CREATE THE MASTER DESTINATION FOLDERS
        # This is where all images will end up
        master_jpeg_dir = os.path.join(disease_path, "JPEGImages")
        master_seg_dir = os.path.join(disease_path, "SegmentationClass")

        os.makedirs(master_jpeg_dir, exist_ok=True)
        os.makedirs(master_seg_dir, exist_ok=True)

        print(f"Processing Disease: {disease}...")

        # 3. WALK THROUGH THE FOLDERS
        for root, dirs, files in os.walk(disease_path):
            folder_name = os.path.basename(root)       # e.g., "JPEGImages"
            parent_name = os.path.basename(os.path.dirname(root)) # e.g., "Severity_1"

            # We only want to move files if they are inside a "Severity" folder
            if "Severity" in parent_name:

                # Determine where the file should go
                target_dir = None
                if folder_name == "JPEGImages":
                    target_dir = master_jpeg_dir
                elif folder_name == "SegmentationClass":
                    target_dir = master_seg_dir

                # If we found a valid target folder, move the files
                if target_dir:
                    for file in files:
                        source_file = os.path.join(root, file)
                        destination_file = os.path.join(target_dir, file)

                        # SAFETY CHECK: If file already exists, rename it
                        if os.path.exists(destination_file):
                            name, ext = os.path.splitext(file)
                            # New name: image_Severity_1.jpg
                            new_name = f"{name}_{parent_name}{ext}"
                            destination_file = os.path.join(target_dir, new_name)

                        # Move the file
                        shutil.move(source_file, destination_file)

    print("Done! All images and masks have been consolidated.")

# Run the function
if os.path.exists(base_dataset_path):
    consolidate_folders(base_dataset_path, disease_folders)
else:
    print(f"Error: Could not find path {base_dataset_path}")


# In[18]:


pip install opencv-python scikit-learn


# In[19]:


import os
import shutil
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from tqdm import tqdm  # specific library for progress bars (optional, but good)

# ================= CONFIGURATION =================
# 1. INPUT PATHS (Where your downloaded files are right now)
# UPDATE THESE TO YOUR ACTUAL PATHS!
raw_seg_path = r'C:\Users\nanda\Downloads\seg-dataset\RiceLeafDisease'  # Has b150, bb150...
raw_class_path = r'C:\Users\nanda\Downloads\class-dataset'              # Has Bacterial Leaf Blight, etc.

# 2. OUTPUT PATH (Where you want the final ready-to-train data)
base_output_dir = './Rice_Drone_Final_Data'

# 3. CLASS SETTINGS
# For Classification (MobileNet) - Names must match folder names in raw_class_path
target_class_diseases = ['Bacterial Leaf Blight', 'Brown Spot', 'Leaf Blast', 'Healthy']

# For Segmentation (YOLO) - Mapping folder names to ID numbers
# b150=Blast, bb150=Blight, bs150=BrownSpot
seg_folder_map = {
    'b150': 0,   # Leaf Blast
    'bb150': 1,  # Bacterial Blight
    'bs150': 2   # Brown Spot
}

# ================= FUNCTION 1: PREPARE MOBILENET DATA =================
def prepare_classification_data():
    print("\n--- STARTING CLASSIFICATION DATA PREP (MobileNet) ---")

    # Create Train/Val folders
    for split in ['train', 'val']:
        for cls in target_class_diseases:
            os.makedirs(os.path.join(base_output_dir, 'MobileNet_Class_Data', split, cls), exist_ok=True)

    # Process each disease folder
    for cls in target_class_diseases:
        src_folder = os.path.join(raw_class_path, cls)
        if not os.path.exists(src_folder):
            print(f"WARNING: Could not find folder {src_folder}, skipping...")
            continue

        images = [f for f in os.listdir(src_folder) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

        # Split 80% Train, 20% Validation
        train_imgs, val_imgs = train_test_split(images, test_size=0.2, random_state=42)

        # Copy files
        for img_name in train_imgs:
            shutil.copy(os.path.join(src_folder, img_name), 
                        os.path.join(base_output_dir, 'MobileNet_Class_Data', 'train', cls, img_name))

        for img_name in val_imgs:
            shutil.copy(os.path.join(src_folder, img_name), 
                        os.path.join(base_output_dir, 'MobileNet_Class_Data', 'val', cls, img_name))

        print(f"Processed {cls}: {len(train_imgs)} train, {len(val_imgs)} val")

# ================= FUNCTION 2: PREPARE YOLO DATA =================
def convert_mask_to_yolo(mask_path, class_id):
    """ Reads a binary mask and returns YOLO polygon coordinates """
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask is None: return None

    # Normalize to binary (0 or 255)
    _, thresh = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)

    # Find contours
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    h, w = mask.shape
    yolo_lines = []

    for cnt in contours:
        if cv2.contourArea(cnt) > 50:  # Filter tiny noise
            # Normalize coordinates (0-1)
            normalized_coords = []
            for point in cnt:
                x, y = point[0]
                normalized_coords.append(f"{x/w:.6f} {y/h:.6f}")

            # Format: <class_id> <x1> <y1> <x2> <y2> ...
            yolo_lines.append(f"{class_id} {' '.join(normalized_coords)}")

    return yolo_lines

def prepare_segmentation_data():
    print("\n--- STARTING SEGMENTATION DATA PREP (YOLOv8) ---")

    # Create YOLO folder structure
    for split in ['train', 'val']:
        os.makedirs(os.path.join(base_output_dir, 'YOLO_Seg_Data', split, 'images'), exist_ok=True)
        os.makedirs(os.path.join(base_output_dir, 'YOLO_Seg_Data', split, 'labels'), exist_ok=True)

    all_data_pairs = [] # List of (image_path, mask_path, class_id)

    # Walk through the confusing Severity folders
    for folder_name, class_id in seg_folder_map.items():
        disease_path = os.path.join(raw_seg_path, folder_name)

        # Walk recursively to find all images inside Severity folders
        for root, dirs, files in os.walk(disease_path):
            if 'JPEGImages' in root: # We found an image folder
                # The corresponding mask folder is usually parallel
                mask_root = root.replace('JPEGImages', 'SegmentationClass')

                for file in files:
                    if file.lower().endswith(('.jpg', '.png')):
                        img_path = os.path.join(root, file)
                        # Mask usually has same name but .png
                        mask_name = os.path.splitext(file)[0] + '.png'
                        mask_path = os.path.join(mask_root, mask_name)

                        if os.path.exists(mask_path):
                            all_data_pairs.append((img_path, mask_path, class_id))

    # Split and Process
    train_pairs, val_pairs = train_test_split(all_data_pairs, test_size=0.2, random_state=42)

    def process_batch(pairs, split):
        for img_p, mask_p, cid in pairs:
            # 1. Copy Image
            file_name = os.path.basename(img_p)
            # Handle duplicate names by adding class prefix
            unique_name = f"{cid}_{file_name}"

            dst_img = os.path.join(base_output_dir, 'YOLO_Seg_Data', split, 'images', unique_name)
            shutil.copy(img_p, dst_img)

            # 2. Convert Mask to YOLO .txt
            yolo_coords = convert_mask_to_yolo(mask_p, cid)
            if yolo_coords:
                txt_name = os.path.splitext(unique_name)[0] + ".txt"
                dst_lbl = os.path.join(base_output_dir, 'YOLO_Seg_Data', split, 'labels', txt_name)
                with open(dst_lbl, 'w') as f:
                    f.write("\n".join(yolo_coords))

    print(f"Processing {len(train_pairs)} Training images...")
    process_batch(train_pairs, 'train')

    print(f"Processing {len(val_pairs)} Validation images...")
    process_batch(val_pairs, 'val')
    print("YOLO Data Prep Complete!")

# ================= RUN EVERYTHING =================
if __name__ == "__main__":
    # prepare_classification_data() # Uncomment if you want to run Classification prep
    prepare_segmentation_data()   # Uncomment if you want to run Segmentation prep
    print(f"\nAll Done! Data is ready at: {base_output_dir}")


# In[20]:


import yaml
import os

# Define the absolute path to your dataset so YOLO doesn't get lost
# We use os.path.abspath to get the full c:/Users/... path automatically
dataset_root = os.path.abspath('./Rice_Drone_Final_Data/YOLO_Seg_Data')

data_yaml_content = {
    'path': dataset_root,          # The root folder
    'train': 'train/images',       # Where the training photos are
    'val': 'val/images',           # Where the testing photos are

    # The Number of Classes (We have 3: Blast, Blight, Brown Spot)
    'nc': 3,

    # The Names (Must match the IDs 0, 1, 2 from the previous step)
    # 0 was b150 (Blast), 1 was bb150 (Blight), 2 was bs150 (Brown Spot)
    'names': ['Leaf Blast', 'Bacterial Blight', 'Brown Spot']
}

# Write the file
yaml_path = './Rice_Drone_Final_Data/data.yaml'
with open(yaml_path, 'w') as f:
    yaml.dump(data_yaml_content, f, default_flow_style=False)

print(f"data.yaml created successfully at: {yaml_path}")
print("Content:")
print(yaml.dump(data_yaml_content))


# In[21]:


get_ipython().system('pip install ultralytics')


# In[ ]:





# In[8]:


from ultralytics import YOLO

# 1. Load the model
# 'yolov8n-seg.pt' is the Nano Segmentation model (Smallest & Fastest)
model = YOLO('yolov8n-seg.pt')  

# 2. Train the model
results = model.train(
        data='./Rice_Drone_Final_Data/data.yaml', 
        epochs=50,                                 
        imgsz=640,                                 
        batch=16,          # Adjust to 8 if you get 'Out of Memory'
        name='rice_seg_model',                     
        device=0,          # Explicitly uses your RTX 4050
        workers=2,         # Set to 2 or 4; 0 is slow, too many causes Windows errors
        exist_ok=True      # Overwrites existing folder if you restart
    )


# In[12]:


from ultralytics import YOLO
import matplotlib.pyplot as plt
import cv2
import os
import random

# 1. Load your just-trained model
# The results are saved in 'runs/segment/rice_seg_model_gpu/weights/best.pt'
# (If you didn't use GPU, it might be 'rice_seg_model')
model_path = r'C:/Users/nanda/runs/segment/rice_seg_model/weights/best.pt' 

if not os.path.exists(model_path):
    print(f"Could not find model at {model_path}. Checking default location...")
    model_path = 'runs/segment/rice_seg_model/weights/best.pt'

model = YOLO(model_path)

# 2. Pick a random image from the Validation set
val_images_path = './Rice_Drone_Final_Data/YOLO_Seg_Data/val/images'
random_img = random.choice(os.listdir(val_images_path))
img_path = os.path.join(val_images_path, random_img)

# 3. Predict
results = model.predict(source=img_path, save=False, conf=0.01) # conf=0.25 means "25% sure"

# 4. Display the result
# YOLO saves the plotted image in an array, we can just show it
result_plot = results[0].plot() # Draws the mask on the image

plt.figure(figsize=(10, 10))
plt.imshow(cv2.cvtColor(result_plot, cv2.COLOR_BGR2RGB))
plt.title(f"YOLOv8 Segmentation: {random_img}")
plt.axis('off')
plt.show()


# In[17]:


import os
import shutil
from sklearn.model_selection import train_test_split

# ================= INPUTS =================
# ⚠ CRITICAL: Update this path to where your ACTUAL rice images are.
# It should be the folder that contains 'Bacterial Leaf Blight', 'Brown Spot', etc.
# If your images are in 'RiceLeafDisease' (from seg-dataset), use that path!
raw_class_path = './Downloads/seg-dataset/RiceLeafDisease' # <--- CHECK THIS PATH

# Output location
base_output_dir = './Rice_Drone_Final_Data'

# The classes we want for the Doctor (MobileNet)
# Note: In seg-dataset, names are 'bb150', 'bs150', 'b150'. 
# We need to map them if you are using that dataset.
class_mapping = {
    'bb150': 'Bacterial_Blight',
    'bs150': 'Brown_Spot',
    'b150':  'Leaf_Blast'
    # We don't have 'Healthy' in seg-dataset, so we might skip it or use another folder if you have it
}

def prepare_doctor_data():
    print(f"Looking for data in: {raw_class_path}")

    # 1. Create the destination folders
    for split in ['train', 'val']:
        for new_name in class_mapping.values():
            os.makedirs(os.path.join(base_output_dir, 'MobileNet_Class_Data', split, new_name), exist_ok=True)

    # 2. Process each folder
    total_images = 0
    for old_name, new_name in class_mapping.items():
        src_folder = os.path.join(raw_class_path, old_name)

        # Check if folder exists
        if not os.path.exists(src_folder):
            print(f"❌ Warning: Could not find folder '{old_name}' in {raw_class_path}")
            continue

        # Find images (Recursively search inside, just in case they are still in subfolders)
        images = []
        for root, dirs, files in os.walk(src_folder):
            for file in files:
                if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                    images.append(os.path.join(root, file))

        if len(images) == 0:
            print(f"⚠ Warning: No images found in {old_name}!")
            continue

        # Split 80% Train / 20% Val
        train_imgs, val_imgs = train_test_split(images, test_size=0.2, random_state=42)

        # Copy to the new home
        for img_path in train_imgs:
            shutil.copy(img_path, os.path.join(base_output_dir, 'MobileNet_Class_Data', 'train', new_name, os.path.basename(img_path)))

        for img_path in val_imgs:
            shutil.copy(img_path, os.path.join(base_output_dir, 'MobileNet_Class_Data', 'val', new_name, os.path.basename(img_path)))

        print(f"✅ Processed {new_name}: {len(train_imgs)} training, {len(val_imgs)} validation.")
        total_images += len(images)

    if total_images > 0:
        print(f"\n🎉 Success! {total_images} images prepared in '{base_output_dir}/MobileNet_Class_Data'")
    else:
        print("\n❌ ERROR: No images were copied. Please check 'raw_class_path' at the top of the script!")

prepare_doctor_data()


# In[42]:


import os
import shutil
from tqdm import tqdm

# ================= CONFIGURATION =================
# 1. NEW CORRECT PATHS (From your screenshot)
# These point to where your REAL rice images are now
raw_train_path = r'C:\Users\nanda\Downloads\class-dataset\RiceLeafsDisease\train'
raw_val_path =   r'C:\Users\nanda\Downloads\class-dataset\RiceLeafsDisease\validation'

# 2. DESTINATION (Your project folder)
base_output_dir = './Rice_Drone_Final_Data/MobileNet_Class_Data'

# 3. CLASSES TO KEEP
# We will train on the Top 3 Diseases + Healthy
# We ignore 'leaf_scald' and 'narrow_brown_spot' to match your YOLO model
target_classes = {
    'bacterial_leaf_blight': 'Bacterial_Blight',
    'brown_spot':            'Brown_Spot',
    'leaf_blast':            'Leaf_Blast',
    'healthy':               'Healthy'
}

def reset_and_prepare_data():
    print("🧹 Starting Factory Reset of Doctor Data...")

    # 1. Delete old bad data (if it exists)
    if os.path.exists(base_output_dir):
        shutil.rmtree(base_output_dir)
        print("   -> Deleted old folder containing MNIST digit data.")

    # Re-create empty folders
    for split in ['train', 'val']:
        for new_name in target_classes.values():
            os.makedirs(os.path.join(base_output_dir, split, new_name), exist_ok=True)

    print("📂 copying correct Rice Leaf images...")

    # 2. Copy Training Data
    copy_images(raw_train_path, 'train')

    # 3. Copy Validation Data
    copy_images(raw_val_path, 'val')

    print("\n✅ SUCCESS! Data is ready for training.")
    print(f"   Location: {base_output_dir}")

def copy_images(src_root, split_name):
    # Loop through our target list (Blight, Blast, Brown, Healthy)
    for old_name, new_name in target_classes.items():
        src_folder = os.path.join(src_root, old_name)
        dst_folder = os.path.join(base_output_dir, split_name, new_name)

        if not os.path.exists(src_folder):
            print(f"   ⚠️ WARNING: Could not find source folder: {src_folder}")
            continue

        # Copy files
        files = [f for f in os.listdir(src_folder) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        for f in files:
            shutil.copy(os.path.join(src_folder, f), os.path.join(dst_folder, f))

        print(f"   -> Copied {len(files)} images to {split_name}/{new_name}")

# Run the Reset
reset_and_prepare_data()


# In[43]:


import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras import layers, models
import os

# 1. SETUP
base_dir = './Rice_Drone_Final_Data/MobileNet_Class_Data'
train_dir = os.path.join(base_dir, 'train')
val_dir = os.path.join(base_dir, 'val')

# 2. IMAGE GENERATORS (With Augmentation)
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=30,
    width_shift_range=0.2,
    height_shift_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest'
)

val_datagen = ImageDataGenerator(rescale=1./255)

print("🚀 Loading New Datasets...")
train_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=(224, 224),
    batch_size=32,
    class_mode='categorical'
)

validation_generator = val_datagen.flow_from_directory(
    val_dir,
    target_size=(224, 224),
    batch_size=32,
    class_mode='categorical'
)

# 3. BUILD MODEL (4 CLASSES NOW)
base_model = MobileNetV2(input_shape=(224, 224, 3), include_top=False, weights='imagenet')
base_model.trainable = False 

model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.3),
    # 🔴 UPDATED: 4 Neurons (Blight, Brown, Blast, Healthy)
    layers.Dense(4, activation='softmax') 
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# 4. TRAIN
print("\n🧠 Training the NEW Doctor...")
history = model.fit(
    train_generator,
    epochs=15, 
    validation_data=validation_generator
)

# 5. SAVE
model.save('rice_doctor_final_v2.h5') # Saving as v2 to be safe
print("✅ New Model Saved: rice_doctor_final_v2.h5")
print("   (Classes: Bacterial_Blight, Brown_Spot, Healthy, Leaf_Blast)")


# In[46]:


import cv2
import numpy as np
from ultralytics import YOLO
from tensorflow.keras.models import load_model

# ================= CONFIGURATION =================
input_video_path = 'downloads/leafdemovideo.mp4'
output_video_path = 'downloads/final_drone_view_1.mp4'

# Paths
yolo_path =  r'C:/Users/nanda/runs/segment/rice_seg_model/weights/best.pt'
doctor_path = 'rice_doctor_final_v2.h5'  # <--- NEW MODEL v2

# 4 Classes (Alphabetical Order is standard for flow_from_directory)
# Check: Bacterial_Blight, Brown_Spot, Healthy, Leaf_Blast
class_names = ['Bacterial_Blight', 'Brown_Spot', 'Healthy', 'Leaf_Blast']

# ================= MAIN =================
print("🚀 Loading V2 Models...")
seg_model = YOLO(yolo_path)
doctor_model = load_model(doctor_path)

cap = cv2.VideoCapture(input_video_path)
width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps    = int(cap.get(cv2.CAP_PROP_FPS))
out = cv2.VideoWriter(output_video_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))

print("🎬 Processing...")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret: break

    # 1. YOLO (Find Spots)
    results = seg_model.predict(frame, conf=0.15, iou=0.5, agnostic_nms=True, verbose=False)

    # Find biggest leaf/spot
    best_box = None
    max_area = 0
    for box in results[0].boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        area = (x2-x1)*(y2-y1)
        if area > 400 and area > max_area:
            max_area = area
            best_box = box

    if best_box is not None:
        x1, y1, x2, y2 = map(int, best_box.xyxy[0])
        leaf_crop = frame[y1:y2, x1:x2]

        try:
            # 2. Doctor Diagnosis
            crop_resized = cv2.resize(leaf_crop, (224, 224))
            img_array = np.array(crop_resized) / 255.0
            img_array = np.expand_dims(img_array, axis=0)

            preds = doctor_model.predict(img_array, verbose=False)
            cls_idx = np.argmax(preds)
            confidence = np.max(preds)
            disease = class_names[cls_idx]

            # 3. Color Logic
            if disease == 'Healthy':
                color = (0, 255, 0) # Green
                label = f"Healthy ({int(confidence*100)}%)"
            else:
                color = (0, 0, 255) # Red for any disease
                label = f"{disease} ({int(confidence*100)}%)"

            # Draw
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
            cv2.rectangle(frame, (x1, y1-25), (x2, y1), color, -1)
            cv2.putText(frame, label, (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

        except: pass

    out.write(frame)

cap.release()
out.release()
print("✅ DONE! Corrected Video Saved.")


# In[50]:


import cv2
import numpy as np
import matplotlib.pyplot as plt
from ultralytics import YOLO
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image as keras_image

# ================= CONFIGURATION =================
# 1. Load the Models
# Update these paths if they are different on your machine!
yolo_path =  r'C:/Users/nanda/runs/segment/rice_seg_model/weights/best.pt'
doctor_path = 'rice_doctor_final_v2.h5'  # <--- NEW MODEL v2

# 2. Define Classes (Must match your MobileNet training order)
# Since you trained on 3 classes, we map them here:
class_names = ['Bacterial_Blight', 'Brown_Spot', 'Leaf_Blast']

# 3. Settings
CONFIDENCE_THRESHOLD = 0.70  # If lower than 70%, we assume Healthy
YOLO_CONFIDENCE = 0.25       # Minimum trust for YOLO to see a leaf

print("Loading Models... (This might take a moment)")
seg_model = YOLO(yolo_path)
doctor_model = load_model(doctor_path)
print("✅ Models Loaded!")

# ================= THE DRONE BRAIN =================
def analyze_rice_field(image_path):
    # 1. Read the original image
    original_img = cv2.imread(image_path)
    if original_img is None:
        print("❌ Error: Could not load image.")
        return

    # Convert BGR (OpenCV) to RGB (Matplotlib/AI)
    img_rgb = cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB)

    # 2. Step 1: YOLO Segmentation (Find the Leaf)
    print("🛸 Drone scanning for leaves...")
    yolo_results = seg_model.predict(img_rgb, conf=YOLO_CONFIDENCE, verbose=False)

    result = yolo_results[0]

    # If no leaf found
    if len(result.boxes) == 0:
        print("No leaves detected.")
        plt.imshow(img_rgb)
        plt.title("No Leaf Found")
        plt.show()
        return

    # 3. Process each leaf found
    output_image = img_rgb.copy()

    for i, box in enumerate(result.boxes):
        # Get coordinates (x1, y1, x2, y2)
        x1, y1, x2, y2 = map(int, box.xyxy[0])

        # Crop the leaf (The "Cutout")
        leaf_crop = img_rgb[y1:y2, x1:x2]

        # Safety Check: If crop is empty/tiny, skip it
        if leaf_crop.size == 0: continue

        # 4. Step 2: MobileNet Diagnosis (The Doctor)
        # Resize crop to 224x224 (What MobileNet needs)
        leaf_crop_resized = cv2.resize(leaf_crop, (224, 224))

        # Prepare for AI (Normalize to 0-1, add batch dimension)
        img_array = np.array(leaf_crop_resized) / 255.0
        img_array = np.expand_dims(img_array, axis=0)

        # Predict
        predictions = doctor_model.predict(img_array, verbose=False)
        confidence = np.max(predictions)
        predicted_index = np.argmax(predictions)
        disease_name = class_names[predicted_index]

        # 5. Step 3: The "Healthy" Logic
        if confidence < CONFIDENCE_THRESHOLD:
            final_label = f"Healthy / Unsure ({confidence:.2f})"
            color = (0, 255, 0) # Green for Healthy
        else:
            final_label = f"{disease_name} ({confidence:.2f})"
            color = (255, 0, 0) # Red for Disease

        # 6. Draw on the Image
        # Draw Box
        cv2.rectangle(output_image, (x1, y1), (x2, y2), color, 3)
        # Draw Label
        cv2.putText(output_image, final_label, (x1, y1 - 10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        print(f"Leaf {i+1}: Detected {final_label}")

    # 7. Show Final Result
    plt.figure(figsize=(10, 10))
    plt.imshow(output_image)
    plt.axis('off')
    plt.title("Drone View: Final Diagnosis")
    plt.show()

# ================= TEST IT =================
# Replace this with the path to one of your test images
test_image_path = 'downloads/healthydemo.png' # Example
analyze_rice_field(test_image_path)


# In[54]:


import cv2
import matplotlib.pyplot as plt
from ultralytics import YOLO

# 1. SETUP
# Use the image path you just uploaded
test_img_path = 'downloads/demoleafphoto.png'  # <--- CHANGE THIS to your actual filename
yolo_path = r'C:/Users/nanda/runs/segment/rice_seg_model/weights/best.pt' 

# 2. LOAD & PREDICT
print("🔍 Scanning with X-Ray Vision (0.01 Confidence)...")
model = YOLO(yolo_path)

# conf=0.01 forces it to guess even if it's unsure
# iou=0.5 helps merge duplicates
results = model.predict(test_img_path, conf=0.01, iou=0.5)
result = results[0]

# 3. SHOW RESULT
if len(result.boxes) == 0:
    print("❌ TOTAL FAILURE: The AI purely sees this as background.")
    print("   Reason: The model likely has never seen a 'Healthy' leaf in training.")
else:
    print(f"✅ FOUND {len(result.boxes)} weak detections!")

    # Plotting
    res_plotted = result.plot()
    plt.figure(figsize=(10, 10))
    plt.imshow(cv2.cvtColor(res_plotted, cv2.COLOR_BGR2RGB))
    plt.title(f"Low Confidence Detection (conf=0.01)")
    plt.axis('off')
    plt.show()


# In[123]:


import cv2
import numpy as np
import matplotlib.pyplot as plt
from ultralytics import YOLO
from tensorflow.keras.models import load_model

# 1. SETUP
img_path = 'downloads/demoleafphoto.png'
# Verify these paths are correct!
yolo_path = r'C:/Users/nanda/runs/segment/rice_seg_model/weights/best.pt' 
doctor_path = 'rice_doctor_final_v2.h5'
class_names = ['Bacterial_Blight', 'Brown_Spot', 'Healthy', 'Leaf_Blast']

# 2. LOAD MODELS
print("Loading Models...")
seg_model = YOLO(yolo_path)
doctor_model = load_model(doctor_path)

def analyze_ultra_sensitive(path):
    img = cv2.imread(path)
    if img is None:
        print(f"❌ Error: Could not read image at {path}")
        return

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # ================= THE FIX =================
    # 1. Lower Confidence to 0.05 (5%) to catch the 'weak' spots on the hand
    # 2. Keep iou=0.5 to merge the 17 overlapping boxes into 1
    print("🔍 Scanning with High Sensitivity...")
    results = seg_model.predict(img_rgb, conf=0.05, iou=0.5, agnostic_nms=True, verbose=False)

    if len(results[0].boxes) == 0:
        print("❌ Still No Detection. The AI completely missed it.")
        return

    # 3. Find the BEST box (Biggest area)
    best_box = None
    max_area = 0

    print(f"✅ Found {len(results[0].boxes)} raw detections. Filtering...")

    for box in results[0].boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        area = (x2 - x1) * (y2 - y1)

        # LOWERED Filter: Accept anything bigger than 100 pixels (Tiny spots)
        if area > 100: 
            if area > max_area:
                max_area = area
                best_box = box

    # Fallback: If all spots were tiny, just take the first one
    if best_box is None and len(results[0].boxes) > 0:
        print("⚠️ Only found tiny spots, using the most confident one.")
        best_box = results[0].boxes[0]

    # ================= DIAGNOSIS =================
    if best_box:
        x1, y1, x2, y2 = map(int, best_box.xyxy[0])
        leaf_crop = img_rgb[y1:y2, x1:x2]

        # Doctor Check
        try:
            crop_resized = cv2.resize(leaf_crop, (224, 224))
            img_array = np.array(crop_resized) / 255.0
            img_array = np.expand_dims(img_array, axis=0)

            preds = doctor_model.predict(img_array, verbose=False)
            cls_idx = np.argmax(preds)
            confidence = np.max(preds)
            disease = class_names[cls_idx]

            # Color Logic
            if disease == 'Healthy':
                color = (0, 255, 0) # Green
                label = f"Healthy ({int(confidence*100)}%)"
            else:
                color = (255, 0, 0) # Red
                label = f"{disease} ({int(confidence*100)}%)"

            # Draw
            output_img = img_rgb.copy()
            cv2.rectangle(output_img, (x1, y1), (x2, y2), color, 4)
            # Text Background
            cv2.rectangle(output_img, (x1, y1-30), (x2, y1), color, -1)
            cv2.putText(output_img, label, (x1, y1 - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            # Show
            plt.figure(figsize=(10, 10))
            plt.imshow(output_img)
            plt.axis('off')
            plt.title(f"Final Result: {disease}")
            plt.show()

        except Exception as e:
            print(f"Error in diagnosis: {e}")

# Run it
analyze_ultra_sensitive(img_path)


# In[141]:


import cv2
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model

# 1. SETUP
img_path = 'downloads/bbdemo1.png' # The photo that was failing before
model_path = 'rice_doctor_final_v2.h5'
class_names = ['Bacterial_Blight', 'Brown_Spot', 'Healthy', 'Leaf_Blast']

print(f"👨‍⚕️ Testing Doctor Model on: {img_path}")
model = load_model(model_path)

# 2. PREPARE IMAGE (No YOLO, just direct resize)
img = cv2.imread(img_path)
if img is None:
    print("❌ Error: Image not found!")
else:
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Resize whole image to 224x224
    img_resized = cv2.resize(img_rgb, (224, 224))
    img_array = np.array(img_resized) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # 3. PREDICT
    preds = model.predict(img_array, verbose=False)[0]

    # 4. SHOW RESULTS
    print("\n--- 🧠 DOCTOR'S RAW BRAIN OUTPUT ---")
    top_idx = np.argmax(preds)

    for i, name in enumerate(class_names):
        score = preds[i] * 100
        marker = "✅" if i == top_idx else "  "
        print(f"{marker} {name}: {score:.2f}%")

    # Show what the doctor actually saw
    plt.imshow(img_resized)
    plt.title(f"Prediction: {class_names[top_idx]}")
    plt.axis('off')
    plt.show()


# In[1]:


from ultralytics import YOLO
import matplotlib.pyplot as plt
import cv2

# 1. SETUP
img_path = 'downloads/bbdemo2.jpg'
yolo_path = r'C:/Users/nanda/runs/segment/rice_seg_model/weights/best.pt'

print(f"🛸 Testing YOLO Vision on: {img_path}")
model = YOLO(yolo_path)

# 2. PREDICT (Standard Settings)
# We use conf=0.10 to be fair
results = model.predict(img_path, conf=0.10, iou=0.5)

# 3. SHOW NATIVE RESULT
# This uses YOLO's internal drawing (most accurate view)
res_plotted = results[0].plot()

# Fix colors for display
res_plotted = cv2.cvtColor(res_plotted, cv2.COLOR_BGR2RGB)

print(f"\nFound {len(results[0].boxes)} detections.")
plt.figure(figsize=(10, 10))
plt.imshow(res_plotted)
plt.axis('off')
plt.title("YOLO Native View")
plt.show()


# In[ ]:





# In[82]:


get_ipython().run_line_magic('matplotlib', 'inline')
import cv2
import numpy as np
import matplotlib.pyplot as plt
from ultralytics import YOLO
from tensorflow.keras.models import load_model

# ================= CONFIGURATION =================
# 1. PATHS
img_path = 'downloads/bbdemo3.jpg'
yolo_path = r'C:/Users/nanda/runs/segment/rice_seg_model/weights/best.pt'
doctor_path = 'rice_doctor_final_v2.h5'

# 2. DOCTOR CLASS MAPPING (MobileNet is fixed, so this stays manual)
doctor_classes = ['Bacterial_Blight', 'Brown_Spot', 'Healthy', 'Leaf_Blast']

print("🚀 Loading The Council...")
yolo_model = YOLO(yolo_path)
doctor_model = load_model(doctor_path)

# ================= CRITICAL FIX: GET CORRECT NAMES FROM YOLO =================
# We don't guess the IDs anymore. We take them directly from the model.
yolo_names = yolo_model.names
print(f"✅ YOLO Internal Classes: {yolo_names}")

def get_council_decision_perfect(path):
    # ================= 1. YOLO OPINION =================
    # Passing the file path directly (matches your working script)
    print(f"🛸 YOLO Scanning: {path} (conf=0.10)...")
    yolo_results = yolo_model.predict(path, conf=0.10, iou=0.5, verbose=False)

    yolo_vote = "None"
    yolo_conf = 0.0
    box_coords = None

    if len(yolo_results[0].boxes) > 0:
        # Find best box
        best_box = max(yolo_results[0].boxes, key=lambda x: x.conf[0])
        cls_id = int(best_box.cls[0])

        # FIX: Use the dynamic name from the model
        yolo_vote = yolo_names[cls_id] 
        yolo_conf = float(best_box.conf[0])

        # Save box coords
        box_coords = map(int, best_box.xyxy[0])

    # ================= 2. DOCTOR OPINION =================
    img = cv2.imread(path)
    if img is None:
        print(f"❌ Error: Image not found at {path}")
        return
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    resized = cv2.resize(img_rgb, (224, 224))
    arr = np.array(resized) / 255.0
    arr = np.expand_dims(arr, axis=0)

    doc_preds = doctor_model.predict(arr, verbose=False)[0]
    doc_idx = np.argmax(doc_preds)
    doc_vote = doctor_classes[doc_idx]
    doc_conf = float(doc_preds[doc_idx])

    # ================= 3. FINAL VERDICT LOGIC =================
    print("\n--- ⚖️ COUNCIL DELIBERATION ---")
    print(f"1. YOLO (Spot):   {yolo_vote} ({int(yolo_conf*100)}%)")
    print(f"2. DOCTOR (Full): {doc_vote} ({int(doc_conf*100)}%)")

    final_verdict = ""
    reason = ""
    color = (255, 0, 0) # Red default

    # A. Healthy Override
    if doc_vote == 'Healthy' and doc_conf > 0.60:
        final_verdict = "Healthy"
        reason = "Doctor identified Healthy leaf."
        color = (0, 255, 0)

    # B. Agreement
    elif yolo_vote == doc_vote:
        final_verdict = yolo_vote
        reason = "Both models agree!"

    # C. YOLO saw nothing
    elif yolo_vote == "None":
        if doc_conf > 0.80:
            final_verdict = doc_vote
            reason = "YOLO missed it, trusting Doctor's confidence."
        else:
            final_verdict = "Healthy"
            reason = "YOLO saw nothing and Doctor is unsure."
            color = (0, 255, 0)

    # D. Disagreement
    else:
        # Blight Rule: Doctor is better at large stripes
        if doc_vote == 'Bacterial_Blight':
            final_verdict = "Bacterial_Blight"
            reason = "Trusting Doctor's view for Blight patterns."
        # Confidence Rule
        elif doc_conf > yolo_conf:
            final_verdict = doc_vote
            reason = f"Doctor is more confident ({int(doc_conf*100)}%)."
        else:
            final_verdict = yolo_vote
            reason = f"YOLO is more confident ({int(yolo_conf*100)}%)."

    # ================= 4. DRAW RESULT =================
    output_img = img_rgb.copy()

    # Draw YOLO Box (Cyan)
    if box_coords:
        x1, y1, x2, y2 = box_coords
        cv2.rectangle(output_img, (x1, y1), (x2, y2), (0, 255, 255), 4) 
        cv2.putText(output_img, f"YOLO: {yolo_vote}", (x1, y1-10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

    # Draw Final Verdict (Top Bar)
    cv2.rectangle(output_img, (0, 0), (600, 60), color, -1)
    cv2.putText(output_img, f"FINAL: {final_verdict} ({int(max(yolo_conf, doc_conf)*100)}%)", 
               (10, 45), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

    plt.figure(figsize=(10,10))
    plt.imshow(output_img)
    plt.axis('off')
    plt.title(f"{final_verdict} | {reason}")
    plt.show()

# Run it
get_council_decision_perfect(img_path)


# In[147]:


import cv2
import numpy as np
from ultralytics import YOLO
from tensorflow.keras.models import load_model

# ================= CONFIGURATION =================
input_video_path = 'downloads/leafdemo2.mp4'   # <--- Your Input Video
output_video_path = 'downloads/Final_Council_Output.mp4'

# PATHS
yolo_path = r'C:/Users/nanda/runs/segment/rice_seg_model/weights/best.pt'
doctor_path = 'rice_doctor_final_v2.h5'
doctor_classes = ['Bacterial_Blight', 'Brown_Spot', 'Healthy', 'Leaf_Blast']

print("🚀 Loading The Council...")
yolo_model = YOLO(yolo_path)
doctor_model = load_model(doctor_path)

# GET YOLO CLASS NAMES DYNAMICALLY
yolo_names = yolo_model.names
print(f"✅ YOLO Internal Classes: {yolo_names}")

# ================= VIDEO PROCESSING =================
cap = cv2.VideoCapture(input_video_path)
width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps    = int(cap.get(cv2.CAP_PROP_FPS))

# Create Video Writer
out = cv2.VideoWriter(output_video_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))

print(f"🎬 Processing Video ({width}x{height})...")

frame_count = 0
while cap.isOpened():
    ret, frame = cap.read()
    if not ret: break
    frame_count += 1

    # 1. PREPARE IMAGE
    # Convert BGR (OpenCV) to RGB (AI expects RGB)
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # ================= A. YOLO OPINION =================
    # We pass the RGB array directly. conf=0.10 matches your success.
    results = yolo_model.predict(img_rgb, conf=0.10, iou=0.5, verbose=False)

    yolo_vote = "None"
    yolo_conf = 0.0
    box_coords = None

    if len(results[0].boxes) > 0:
        # Find best box
        best_box = max(results[0].boxes, key=lambda x: x.conf[0])
        cls_id = int(best_box.cls[0])
        yolo_vote = yolo_names[cls_id]
        yolo_conf = float(best_box.conf[0])
        box_coords = map(int, best_box.xyxy[0])

    # ================= B. DOCTOR OPINION =================
    resized = cv2.resize(img_rgb, (224, 224))
    arr = np.array(resized) / 255.0
    arr = np.expand_dims(arr, axis=0)

    doc_preds = doctor_model.predict(arr, verbose=False)[0]
    doc_idx = np.argmax(doc_preds)
    doc_vote = doctor_classes[doc_idx]
    doc_conf = float(doc_preds[doc_idx])

    # ================= C. COUNCIL LOGIC =================
    final_verdict = ""
    color = (0, 0, 255) # Red (Disease Default)

    # 1. Healthy Override
    if doc_vote == 'Healthy' and doc_conf > 0.60:
        final_verdict = "Healthy"
        color = (0, 255, 0)

    # 2. Both Agree
    elif yolo_vote == doc_vote:
        final_verdict = yolo_vote

    # 3. YOLO Missed It
    elif yolo_vote == "None":
        if doc_conf > 0.80:
            final_verdict = doc_vote
        else:
            final_verdict = "Healthy"
            color = (0, 255, 0)

    # 4. Disagreement
    else:
        # Blight Priority
        if doc_vote == 'Bacterial_Blight':
            final_verdict = "Bacterial_Blight"
        # Confidence Check
        elif doc_conf > yolo_conf:
            final_verdict = doc_vote
        else:
            final_verdict = yolo_vote

    # ================= D. DRAWING =================
    # Draw YOLO Box (Cyan) - Helps show what YOLO saw
    if box_coords:
        x1, y1, x2, y2 = box_coords
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 0), 3)
        cv2.putText(frame, f"YOLO: {yolo_vote}", (x1, y1-10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

    # Draw Final Verdict (Top Bar)
    # Background Bar
    cv2.rectangle(frame, (0, 0), (450, 60), color, -1)

    # Text
    label = f"{final_verdict} ({int(max(yolo_conf, doc_conf)*100)}%)"
    cv2.putText(frame, label, (10, 45), 
               cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

    # Write frame to video
    out.write(frame)

    if frame_count % 30 == 0:
        print(f"   Processed {frame_count} frames...")

cap.release()
out.release()
print(f"✅ DONE! Video saved to: {output_video_path}")


# In[4]:


import zipfile
import os

# 1. SETUP
zip_path = r'C:\Users\nanda\Downloads\Rice_Leaf_Mediator.v1i.yolov8.zip'
extract_to = 'Mediator_Data_Ready'

# 2. UNZIP
print(f"📦 Extracting {zip_path}...")
with zipfile.ZipFile(zip_path, 'r') as zip_ref:
    zip_ref.extractall(extract_to)

print(f"✅ Extracted to: {os.path.abspath(extract_to)}")


# In[6]:


import os
import yaml

# 1. SETUP: Define where your data actually is
base_dir = os.path.abspath('Mediator_Data_Ready')
yaml_path = os.path.join(base_dir, 'data.yaml')

print(f"🔧 Fixing data.yaml at: {yaml_path}")

# 2. DEFINE THE CORRECT FULL PATHS
# We force the code to use the full C:/Users/... path
train_path = os.path.join(base_dir, 'train', 'images')
val_path = os.path.join(base_dir, 'valid', 'images') 

# Check if 'valid' exists, sometimes Roboflow names it 'val'
if not os.path.exists(val_path):
    val_path = os.path.join(base_dir, 'val', 'images')

print(f"   • Setting Train to: {train_path}")
print(f"   • Setting Val to:   {val_path}")

# 3. REWRITE THE FILE
with open(yaml_path, 'r') as f:
    data = yaml.safe_load(f)

# Update the keys with the new Full Paths
data['train'] = train_path
data['val'] = val_path

# Remove 'test' if it exists (prevents errors if that folder is missing)
if 'test' in data:
    del data['test']

# Save the fixed file
with open(yaml_path, 'w') as f:
    yaml.dump(data, f)

print("\n✅ SUCCESS! Paths are fixed.")
print("👉 You can now run the Training Code block again.")


# In[9]:


import os
import yaml

# 1. SETUP
base_dir = os.path.abspath('Mediator_Data_Ready')
yaml_path = os.path.join(base_dir, 'data.yaml')

print(f"🔧 DIAGNOSING FOLDER: {base_dir}")
print(f"   Contents: {os.listdir(base_dir)}")

# 2. DETECT THE ACTUAL VALIDATION FOLDER
# Roboflow usually names it 'valid', but YOLO expects 'val' sometimes.
if os.path.exists(os.path.join(base_dir, 'valid')):
    correct_val_folder = 'valid'
elif os.path.exists(os.path.join(base_dir, 'val')):
    correct_val_folder = 'val'
elif os.path.exists(os.path.join(base_dir, 'validation')):
    correct_val_folder = 'validation'
else:
    # Fallback: If no validation folder exists, use train to prevent crash
    print("⚠️ WARNING: No validation folder found. Using 'train' as fallback.")
    correct_val_folder = 'train'

print(f"✅ Detected Validation Folder: '{correct_val_folder}'")

# 3. DEFINE ABSOLUTE PATHS
train_path = os.path.join(base_dir, 'train', 'images')
val_path = os.path.join(base_dir, correct_val_folder, 'images')

print(f"   • Setting Train: {train_path}")
print(f"   • Setting Val:   {val_path}")

# 4. UPDATE YAML
with open(yaml_path, 'r') as f:
    data = yaml.safe_load(f)

data['train'] = train_path
data['val'] = val_path

# Remove 'test' to prevent errors
if 'test' in data:
    del data['test']

with open(yaml_path, 'w') as f:
    yaml.dump(data, f)

print("\n🎉 FIXED! data.yaml updated.")
print("👉 PLEASE RUN THE TRAINING CODE AGAIN NOW.")


# In[12]:


import os
import shutil
import random
import yaml

# ================= CONFIGURATION =================
base_dir = os.path.abspath('Mediator_Data_Ready')
train_img_dir = os.path.join(base_dir, 'train', 'images')
train_lbl_dir = os.path.join(base_dir, 'train', 'labels')

val_img_dir = os.path.join(base_dir, 'valid', 'images')
val_lbl_dir = os.path.join(base_dir, 'valid', 'labels')

# How much to move to validation? (0.2 = 20%)
SPLIT_RATIO = 0.2 

# ================= 1. CREATE FOLDERS =================
os.makedirs(val_img_dir, exist_ok=True)
os.makedirs(val_lbl_dir, exist_ok=True)

print(f"🔄 Splitting data at {base_dir}...")

# ================= 2. MOVE FILES =================
# Get list of all images
images = [f for f in os.listdir(train_img_dir) if f.endswith(('.jpg', '.png', '.jpeg'))]
num_to_move = int(len(images) * SPLIT_RATIO)

# Shuffle them randomly
random.shuffle(images)
images_to_move = images[:num_to_move]

print(f"   • Found {len(images)} total images.")
print(f"   • Moving {num_to_move} images to 'valid' folder...")

count = 0
for img_name in images_to_move:
    # Construct source paths
    src_img = os.path.join(train_img_dir, img_name)

    # Find corresponding label file (change extension to .txt)
    label_name = os.path.splitext(img_name)[0] + ".txt"
    src_label = os.path.join(train_lbl_dir, label_name)

    # Move Image
    shutil.move(src_img, os.path.join(val_img_dir, img_name))

    # Move Label (if it exists)
    if os.path.exists(src_label):
        shutil.move(src_label, os.path.join(val_lbl_dir, label_name))

    count += 1

print(f"✅ Successfully moved {count} pairs to Validation.")

# ================= 3. UPDATE YAML =================
yaml_path = os.path.join(base_dir, 'data.yaml')

with open(yaml_path, 'r') as f:
    data = yaml.safe_load(f)

# Update to point to the new valid folder
data['train'] = train_img_dir
data['val'] = val_img_dir

# Save
with open(yaml_path, 'w') as f:
    yaml.dump(data, f)

print("📝 data.yaml updated with correct separate paths.")
print("👉 You are ready to TRAIN now!")


# In[8]:


from ultralytics import YOLO
import os

yaml_path = os.path.abspath('Mediator_Data_Ready/data.yaml')
model = YOLO('yolov8n.pt')

print("🚀 Starting Training in Windows Safe Mode (workers=0)...")

results = model.train(
    data=yaml_path,
    epochs=25,
    imgsz=640,
    batch=16,
    name='rice_mediator_model',
    device=0,
    workers=0  # <--- THIS FIXES THE FREEZE ON WINDOWS
)


# In[2]:


get_ipython().run_line_magic('matplotlib', 'inline')
import cv2
import matplotlib.pyplot as plt
from ultralytics import YOLO

# ================= CONFIGURATION =================
img_path = 'downloads/bbdemo1.png'   # <--- Change to an image you want to test
mediator_path = r'C:\Users\nanda\runs\detect\rice_mediator_model5\weights\best.pt'

print(f"🔎 Testing Mediator on: {img_path}")
model = YOLO(mediator_path)

# Run Prediction
# conf=0.25 is standard. If it misses the leaf, try lowering to 0.15
results = model.predict(img_path, conf=0.25, verbose=False)

# Show Result
print(f"✅ Found {len(results[0].boxes)} leaves.")

# Plot
res_plotted = results[0].plot()
res_plotted = cv2.cvtColor(res_plotted, cv2.COLOR_BGR2RGB)

plt.figure(figsize=(10, 10))
plt.imshow(res_plotted)
plt.axis('off')
plt.title(f"Mediator View ({len(results[0].boxes)} detected)")
plt.show()


# In[ ]:





# In[32]:





# In[33]:


import cv2
import numpy as np
from ultralytics import YOLO

# ================= CONFIGURATION =================
input_video = 'downloads/leafdemovideo.mp4'  
output_video = 'downloads/Mediator_Tuned_Output.mp4'
mediator_path = r'C:\Users\nanda\runs\detect\rice_mediator_model5\weights\best.pt'

print("🚀 Loading Tuned Mediator...")
model = YOLO(mediator_path)

cap = cv2.VideoCapture(input_video)
width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps    = int(cap.get(cv2.CAP_PROP_FPS))
total_pixels = width * height

out = cv2.VideoWriter(output_video, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))

print(f"🎬 Processing with strict filtering...")
frame_count = 0

while cap.isOpened():
    ret, frame = cap.read()
    if not ret: break
    frame_count += 1

    # ================= THE FIX IS HERE =================
    # 1. max_det=1: Forces it to find ONLY ONE leaf (Solving Issue 1)
    # 2. conf=0.40: Ignores weak predictions (Solving Ghost Boxes)
    # 3. iou=0.50:  Merges overlaps
    results = model.predict(frame, conf=0.40, iou=0.50, max_det=1, verbose=False)

    # 4. Manual Size Filtering (Solving Issue 2 - "Too Big")
    final_box = None

    if len(results[0].boxes) > 0:
        box = results[0].boxes[0] # We only have 1 because of max_det=1
        x1, y1, x2, y2 = map(int, box.xyxy[0])

        # Calculate Area Percentage
        box_area = (x2 - x1) * (y2 - y1)
        coverage = box_area / total_pixels

        # FILTER: Only accept if box is between 1% and 90% of screen
        # This prevents "Whole Screen" glitches
        if 0.01 < coverage < 0.90:
            final_box = (x1, y1, x2, y2, float(box.conf[0]))

    # ================= DRAWING =================
    # Draw only our filtered "Final Box"
    if final_box:
        x1, y1, x2, y2, conf = final_box

        # Draw Blue Box (Mediator)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 3)

        # Label
        label = f"Target Leaf: {int(conf*100)}%"
        cv2.putText(frame, label, (x1, y1-10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
    else:
        # Optional: visual cue that we are scanning but found nothing valid
        cv2.putText(frame, "Scanning...", (20, 40), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    out.write(frame)

    if frame_count % 30 == 0:
        print(f"   Processed {frame_count} frames...")

cap.release()
out.release()
print(f"✅ DONE! Check: {output_video}")


# In[3]:


import zipfile
import os

# 1. SETUP
# Make sure this path matches exactly where your zip is
zip_path = r'C:\Users\nanda\Downloads\Rice_Leaf_Mediator.v2i.yolov8.zip'
extract_to = 'Rice_Leaf_Mediator_v2'

# 2. UNZIP
print(f"📦 Extracting {zip_path}...")
with zipfile.ZipFile(zip_path, 'r') as zip_ref:
    zip_ref.extractall(extract_to)

print(f"✅ Extracted to: {os.path.abspath(extract_to)}")


# In[4]:


import os
import yaml

# 1. SETUP
base_dir = os.path.abspath('Rice_Leaf_Mediator_v2')
yaml_path = os.path.join(base_dir, 'data.yaml')

print(f"🔧 Fixing paths in: {yaml_path}")

# 2. DEFINE ABSOLUTE PATHS
train_path = os.path.join(base_dir, 'train', 'images')
val_path = os.path.join(base_dir, 'valid', 'images')

# Fallback if 'valid' is named 'val'
if not os.path.exists(val_path):
    val_path = os.path.join(base_dir, 'val', 'images')

# 3. UPDATE YAML
with open(yaml_path, 'r') as f:
    data = yaml.safe_load(f)

data['train'] = train_path
data['val'] = val_path

# Remove 'test' if present to avoid errors
if 'test' in data:
    del data['test']

with open(yaml_path, 'w') as f:
    yaml.dump(data, f)

print(f"✅ SUCCESS! Paths set to:\n   Train: {train_path}\n   Val:   {val_path}")


# In[1]:


from ultralytics import YOLO
import os

# 1. SETUP PATHS
yaml_path = os.path.abspath('Rice_Leaf_Mediator_v2/data.yaml')

# 2. LOAD MODEL
# Start fresh with 'yolov8n.pt' so it learns the new balance from scratch
model = YOLO('yolov8n.pt')  

print("🚀 Starting Mediator Training (Version 2)...")

# 3. TRAIN
results = model.train(
    data=yaml_path,
    epochs=50,          # Increased to 50 for better convergence on hard data
    imgsz=640,
    batch=16,
    name='rice_mediator_v2_final',
    device=0,           # Use GPU
    workers=0           # Safe mode for Windows
)

print("\n🎉 TRAINING COMPLETE!")
print(f"✅ Final Model Saved: runs/detect/rice_mediator_v2_final/weights/best.pt")


# In[3]:


import cv2
import numpy as np
from ultralytics import YOLO

# ================= CONFIGURATION =================
input_video = 'downloads/plainleaf.mp4'  
output_video = 'downloads/Mediator_v2_Test_Resul.mp4'

# POINT TO YOUR NEW TRAINED MODEL
mediator_path = r'C:\Users\nanda\runs\detect\rice_mediator_v2_final\weights\best.pt'

print(f"🚀 Loading Real-World Mediator: {mediator_path}")
model = YOLO(mediator_path)

cap = cv2.VideoCapture(input_video)
width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps    = int(cap.get(cv2.CAP_PROP_FPS))
total_pixels = width * height

out = cv2.VideoWriter(output_video, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))

print(f"🎬 scanning video...")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret: break

    # PREDICT
    # We lower conf to 0.15 because the model is stricter now.
    # We trust it to reject background, so we can afford to be more sensitive.
    results = model.predict(frame, conf=0.15, iou=0.5, verbose=False)

    final_frame = frame.copy()

    for box in results[0].boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        conf = float(box.conf[0])

        # Calculate Box Size
        box_area = (x2 - x1) * (y2 - y1)
        area_perc = (box_area / total_pixels) * 100

        # VISUAL CHECK
        # Green = Good Detection
        # Red = Suspicious (Too Big > 60%)
        if area_perc > 60:
            color = (0, 0, 255)
            label = f"Too Big {int(area_perc)}%"
        else:
            color = (0, 255, 0)
            label = f"Leaf {int(area_perc)}%"

        cv2.rectangle(final_frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(final_frame, label, (x1, y1-10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    out.write(final_frame)

cap.release()
out.release()
print(f"✅ DONE! Watch {output_video}")
print("👉 Look for: Are the boxes smaller and on specific leaves? (Even if few)")


# In[19]:


get_ipython().run_line_magic('matplotlib', 'inline')
import cv2
import matplotlib.pyplot as plt
from ultralytics import YOLO
import os

# ================= CONFIGURATION =================
# 1. The Image you want to test
img_path = 'Downloads/groupdemo12.png'  # <--- REPLACE WITH YOUR IMAGE PATH

# 2. Your NEW Mediator v2 Model
# Make sure this points to the result of your latest training
model_path = r'C:\Users\nanda\runs\detect\rice_mediator_v2_final\weights\best.pt'

# ================= EXECUTION =================
print(f"🔎 Loading Mediator v2 from: {model_path}")
if not os.path.exists(model_path):
    print("❌ ERROR: Model path not found! Check the path.")
    exit()

model = YOLO(model_path)

print(f"📸 Testing on image: {img_path}")
if not os.path.exists(img_path):
    print("❌ ERROR: Image path not found! Check the path.")
    exit()

# Run Prediction
# conf=0.25: Standard threshold for detection
# iou=0.45: Merges overlapping boxes on the same leaf
results = model.predict(img_path, conf=0.40, iou=0.45, verbose=False)

# Count detections
num_leaves = len(results[0].boxes)
print(f"✅ Mediator found {num_leaves} potential 'Patients' (leaves).")

# ================= VISUALIZATION =================
# plot() draws the bounding boxes and labels automatically
res_plotted = results[0].plot()

# Convert BGR (OpenCV format) to RGB (Matplotlib format) for correct display
res_rgb = cv2.cvtColor(res_plotted, cv2.COLOR_BGR2RGB)

# Show the image
plt.figure(figsize=(12, 12))
plt.imshow(res_rgb)
plt.axis('off')
plt.title(f"Mediator v2 Test Result ({num_leaves} detected)")
plt.show()


# In[2]:


import cv2
import numpy as np
from ultralytics import YOLO
from tensorflow.keras.models import load_model
import os

# ================= CONFIGURATION =================
# INPUT/OUTPUT
input_video_path = 'downloads/demovideo1.mp4'       # <--- Your input video
output_video_path = 'downloads/Final_Autonomous_System2.mp4'

# MODEL PATHS (Double-check these!)
# 1. The Scout (Mediator v2 - Use your best trained weights)
mediator_path = r'C:\Users\nanda\runs\detect\rice_mediator_v2_final\weights\best.pt'

# 2. The Spot Specialist (YOLO Segmentation)
yolo_path = r'C:/Users/nanda/runs/segment/rice_seg_model/weights/best.pt'

# 3. The Pattern Specialist (Doctor Keras Model)
doctor_path = 'rice_doctor_final_v2.h5'
doctor_classes = ['Bacterial_Blight', 'Brown_Spot', 'Healthy', 'Leaf_Blast']

# THRESHOLDS
MEDIATOR_CONF = 0.25   # High threshold to reject snakes, grass, etc.
MEDIATOR_IOU = 0.60    # Merge overlapping boxes on the same leaf
MIN_BOX_AREA = 0.01    # Ignore boxes smaller than 1% of screen
MAX_BOX_AREA = 0.90    # Ignore giant "glitch" boxes (>90% of screen)

# ================= LOAD THE TEAM =================
print("🚀 Starting up the Autonomous Council...")
if not all(os.path.exists(p) for p in [mediator_path, yolo_path, doctor_path]):
    print("❌ ERROR: One or more model paths are incorrect. Please check configuration.")
    exit()

print("   • Loading Mediator...")
mediator_model = YOLO(mediator_path)
print("   • Loading Spot Specialist...")
spot_model = YOLO(yolo_path)
spot_names = spot_model.names
print("   • Loading Doctor...")
doctor_model = load_model(doctor_path)
print("✅ All systems online.")

# ================= THE VOTING LOGIC =================
def get_council_verdict(leaf_crop_bgr):
    """
    Takes a BGR leaf crop, asks Spot and Doctor models, and returns a final verdict.
    Returns: (Disease_Name, Confidence, List_of_Spot_Boxes_Relative)
    """
    # --- 1. Ask the Doctor (Keras) ---
    # Preprocess: Resize to 224x224, convert to RGB, normalize
    doctor_img = cv2.resize(leaf_crop_bgr, (224, 224))
    doctor_img = cv2.cvtColor(doctor_img, cv2.COLOR_BGR2RGB)
    doctor_input = np.expand_dims(doctor_img / 255.0, axis=0)

    doc_preds = doctor_model.predict(doctor_input, verbose=False)[0]
    doc_idx = np.argmax(doc_preds)
    doc_vote = doctor_classes[doc_idx]
    doc_conf = float(doc_preds[doc_idx])

    # --- 2. Ask the Spot Specialist (YOLO) ---
    # Use a low confidence threshold to catch faint spots
    spot_results = spot_model.predict(leaf_crop_bgr, conf=0.15, verbose=False)

    spot_vote = "None"
    spot_conf = 0.0
    local_spot_boxes = []

    if len(spot_results[0].boxes) > 0:
        # Find the most confident spot type
        best_box = max(spot_results[0].boxes, key=lambda x: x.conf[0])
        spot_vote = spot_names[int(best_box.cls[0])]
        spot_conf = float(best_box.conf[0])
        # Collect all spot boxes for drawing
        for box in spot_results[0].boxes:
            local_spot_boxes.append(box.xyxy[0].cpu().numpy())

    # --- 3. The Council Vote ---
    final_disease = "Unsure"

    # Rule A: Healthy Override (If Doctor is sure it's healthy, trust it)
    if doc_vote == 'Healthy' and doc_conf > 0.65:
        final_disease = "Healthy"
    # Rule B: Agreement (Strongest signal)
    elif spot_vote == doc_vote and spot_vote != "None":
        final_disease = spot_vote
    # Rule C: Spot Missed (Trust Doctor if confident)
    elif spot_vote == "None":
        final_disease = doc_vote if doc_conf > 0.75 else "Healthy"
    # Rule D: Disagreement (Prioritize Blight, then confidence)
    else:
        if doc_vote == 'Bacterial_Blight':
            final_disease = "Bacterial_Blight"
        elif spot_vote == 'Bacterial_Blight':
             final_disease = "Bacterial_Blight"
        elif doc_conf > spot_conf:
            final_disease = doc_vote
        else:
            final_disease = spot_vote

    final_conf = max(spot_conf, doc_conf)
    # Cap confidence at 1.0 for display
    final_conf = min(final_conf, 1.0)

    return final_disease, final_conf, local_spot_boxes

# ================= MAIN VIDEO LOOP =================
cap = cv2.VideoCapture(input_video_path)
width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps    = int(cap.get(cv2.CAP_PROP_FPS))
total_pixels = width * height

out = cv2.VideoWriter(output_video_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))

print(f"🎬 Starting processing on {width}x{height} video...")
frame_count = 0

while cap.isOpened():
    ret, frame = cap.read()
    if not ret: break
    frame_count += 1

    # 1. MEDIATOR SCAN
    # Use high confidence to reduce false positives (snakes, grass lines)
    results = mediator_model.predict(frame, conf=MEDIATOR_CONF, iou=MEDIATOR_IOU, verbose=False)

    final_frame = frame.copy()

    # 2. PROCESS EACH FOUND LEAF
    for box in results[0].boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])

        # --- SIZE FILTERING ---
        box_area = (x2 - x1) * (y2 - y1)
        coverage = box_area / total_pixels
        if coverage < MIN_BOX_AREA or coverage > MAX_BOX_AREA:
            continue # Skip noise or giant glitch boxes

        # Ensure coordinates are within frame bounds
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(width, x2), min(height, y2)

        # --- CROP THE PATIENT ---
        leaf_crop = frame[y1:y2, x1:x2]
        if leaf_crop.size == 0: continue

        # --- GET DIAGNOSIS ---
        disease, conf, spot_boxes = get_council_verdict(leaf_crop)

        # --- DRAW RESULTS ---
        # Pick color based on disease
        # --- DRAW RESULTS ---
        # Pick color based on disease
        if disease == "Healthy":
            color = (0, 255, 0) # Green
        elif disease == "Bacterial_Blight":
            color = (0, 165, 255) # Orange
        elif disease == "Unsure":
             color = (200, 200, 200) # Gray
        else:
            color = (0, 0, 255) # Red

        # A. Draw Mediator Box
        cv2.rectangle(final_frame, (x1, y1), (x2, y2), color, 2)

        # B. Smart Label Positioning (Fixes "Names Going Up")
        label = f"{disease} {int(conf*100)}%"

        # Calculate how big the text is
        (text_w, text_h), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)

        # LOGIC: If box is too close to the top (y1 < 30), move text DOWN inside the box
        if y1 - text_h - 10 < 0:
            text_y = y1 + text_h + 10 # Draw INSIDE/BELOW
        else:
            text_y = y1 - 5           # Draw ABOVE (Standard)

        # Draw filled background for text (So you can read it against green leaves)
        cv2.rectangle(final_frame, (x1, text_y - text_h - 5), (x1 + text_w, text_y + 5), color, -1)

        # Draw White Text on top of the colored background
        cv2.putText(final_frame, label, (x1, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # C. Draw Spot Boxes
        for sx1, sy1, sx2, sy2 in spot_boxes:
            gx1, gy1 = int(sx1) + x1, int(sy1) + y1
            gx2, gy2 = int(sx2) + x1, int(sy2) + y1
            cv2.rectangle(final_frame, (gx1, gy1), (gx2, gy2), (255, 255, 0), 1)

    out.write(final_frame)
    if frame_count % 30 == 0:
        print(f"   Processed {frame_count} frames...")

cap.release()
out.release()
print(f"✅ MISSION ACCOMPLISHED. Output saved to: {output_video_path}")


# In[2]:


get_ipython().run_line_magic('matplotlib', 'inline')
import cv2
import numpy as np
import matplotlib.pyplot as plt
from ultralytics import YOLO
from tensorflow.keras.models import load_model
import os

# ================= CONFIGURATION =================
img_path = 'Downloads/groupdemo3.png'  # <--- REPLACE WITH YOUR IMAGE

# MODEL PATHS
mediator_path = r'C:\Users\nanda\runs\detect\rice_mediator_v2_final\weights\best.pt'
yolo_path = r'C:/Users/nanda/runs/segment/rice_seg_model/weights/best.pt'
doctor_path = 'rice_doctor_final_v2.h5'
doctor_classes = ['Bacterial_Blight', 'Brown_Spot', 'Healthy', 'Leaf_Blast']

# THRESHOLDS
MEDIATOR_CONF = 0.30
MEDIATOR_IOU = 0.60
MIN_BOX_AREA = 0.01

# ================= LOAD MODELS =================
print("🚀 Loading System...")
if not all(os.path.exists(p) for p in [mediator_path, yolo_path, doctor_path]):
    print("❌ ERROR: Check model paths.")
    exit()

mediator_model = YOLO(mediator_path)
spot_model = YOLO(yolo_path)
spot_names = spot_model.names
doctor_model = load_model(doctor_path)

# ================= HELPER: RESIZE & VOTING =================
def resize_image_smart(img, target_width=800):
    """Resizes image to target_width, maintaining aspect ratio."""
    h, w = img.shape[:2]
    scale = target_width / w
    new_h = int(h * scale)
    return cv2.resize(img, (target_width, new_h))
def get_council_verdict(leaf_crop_bgr):
    # 1. Doctor
    doctor_img = cv2.resize(leaf_crop_bgr, (224, 224))
    doctor_img = cv2.cvtColor(doctor_img, cv2.COLOR_BGR2RGB)
    doctor_input = np.expand_dims(doctor_img / 255.0, axis=0)
    doc_preds = doctor_model.predict(doctor_input, verbose=False)[0]
    doc_idx = np.argmax(doc_preds)
    doc_vote = doctor_classes[doc_idx]
    doc_conf = float(doc_preds[doc_idx])

    # 2. Spot Specialist
    spot_results = spot_model.predict(leaf_crop_bgr, conf=0.15, verbose=False)
    spot_vote = "None"; spot_conf = 0.0; local_spot_boxes = []

    if len(spot_results[0].boxes) > 0:
        best_box = max(spot_results[0].boxes, key=lambda x: x.conf[0])
        spot_vote = spot_names[int(best_box.cls[0])]
        spot_conf = float(best_box.conf[0])
        for box in spot_results[0].boxes:
            local_spot_boxes.append(box.xyxy[0].cpu().numpy())

    # 3. Vote
    final_disease = "Unsure"
    if doc_vote == 'Healthy' and doc_conf > 0.65: final_disease = "Healthy"
    elif spot_vote == doc_vote and spot_vote != "None": final_disease = spot_vote
    elif spot_vote == "None": final_disease = doc_vote if doc_conf > 0.75 else "Healthy"
    else:
        if doc_vote == 'Bacterial_Blight' or spot_vote == 'Bacterial_Blight': final_disease = "Bacterial_Blight"
        elif doc_conf > spot_conf: final_disease = doc_vote
        else: final_disease = spot_vote

    return final_disease, min(max(spot_conf, doc_conf), 1.0), local_spot_boxes
# ================= PROCESS =================
print(f"📸 Diagnosing: {img_path}")
original_img = cv2.imread(img_path)

# 1. RESIZE FOR DISPLAY CLARITY
image = resize_image_smart(original_img, target_width=1000) # Standardize size
h, w, _ = image.shape
total_pixels = h * w

# 2. CALCULATE ADAPTIVE FONT SCALE
# This ensures text is always proportional to the image size
FONT_SCALE = max(w, h) / 1200  # Dynamic scaling
THICKNESS = max(int(FONT_SCALE * 2), 2)

# 3. Mediator Scan
results = mediator_model.predict(image, conf=MEDIATOR_CONF, iou=MEDIATOR_IOU, verbose=False)
final_image = image.copy()

print(f"✅ Found {len(results[0].boxes)} leaves.")

for box in results[0].boxes:
    x1, y1, x2, y2 = map(int, box.xyxy[0])

    if ((x2-x1)*(y2-y1) / total_pixels) < MIN_BOX_AREA: continue

    leaf_crop = image[y1:y2, x1:x2]
    if leaf_crop.size == 0: continue

    disease, conf, spot_boxes = get_council_verdict(leaf_crop)

    # Colors
    if disease == "Healthy": color = (0, 255, 0)
    elif disease == "Bacterial_Blight": color = (0, 165, 255) # Orange
    else: color = (0, 0, 255) # Red

    # --- ADAPTIVE DRAWING ---
    cv2.rectangle(final_image, (x1, y1), (x2, y2), color, 2)

    label = f"{disease} {int(conf*100)}%"
    (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, FONT_SCALE, THICKNESS)

    # Smart Position: Prefer top-outside, fallback to bottom-inside if cut off
    padding = 5
    if y1 - text_h - (padding*2) < 0:
        # Too close to top -> Draw INSIDE at top
        text_y = y1 + text_h + padding + 5
        bg_p1 = (x1, y1)
        bg_p2 = (x1 + text_w + padding*2, y1 + text_h + padding*2 + 5)
    else:
        # Normal -> Draw ABOVE
        text_y = y1 - padding
        bg_p1 = (x1, y1 - text_h - padding*2)
        bg_p2 = (x1 + text_w + padding*2, y1)

    # Draw Background & Text
    cv2.rectangle(final_image, bg_p1, bg_p2, color, -1)
    cv2.putText(final_image, label, (x1 + padding, text_y), 
                cv2.FONT_HERSHEY_SIMPLEX, FONT_SCALE, (255, 255, 255), THICKNESS)

    # Draw Spots
    for sx1, sy1, sx2, sy2 in spot_boxes:
        gx1, gy1 = int(sx1) + x1, int(sy1) + y1
        gx2, gy2 = int(sx2) + x1, int(sy2) + y1
        cv2.rectangle(final_image, (gx1, gy1), (gx2, gy2), (255, 255, 0), 1)

# ================= DISPLAY =================
final_rgb = cv2.cvtColor(final_image, cv2.COLOR_BGR2RGB)
plt.figure(figsize=(10, 10)) # Smaller figure size for better notebook view
plt.imshow(final_rgb)
plt.axis('off')
plt.title("Adaptive Output (Resized)", fontsize=14)
plt.show()


# In[ ]:




