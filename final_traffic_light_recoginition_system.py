from tf_keras.models import load_model
from tf_keras.models import Sequential, load_model
from tf_keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tf_keras.callbacks import ModelCheckpoint
from tf_keras.preprocessing.image import img_to_array
from tf_keras.preprocessing.image import ImageDataGenerator, img_to_array
import cv2
import numpy as np
import winsound
import time
import os



IMG_SIZE = 70
BATCH_SIZE = 32
EPOCHS = 10
LABELS = ['Red', 'Yellow', 'Green']
if not os.path.exists('model/traffic_model.h5'):
    print("Training model because 'model/traffic_model.h5' not found...")

    train_datagen = ImageDataGenerator(rescale=1./255)
    val_datagen = ImageDataGenerator(rescale=1./255)

    train_generator = train_datagen.flow_from_directory(
        'dataset/train',
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode='categorical'
    )
    val_generator = val_datagen.flow_from_directory(
        'dataset/val',
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode='categorical'
    )
    model = Sequential([
        Conv2D(32, (3, 3), activation='relu', input_shape=(IMG_SIZE, IMG_SIZE, 3)),
        MaxPooling2D(2, 2),
        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D(2, 2),
        Flatten(),
        Dense(128, activation='relu'),
        Dropout(0.5),
        Dense(3, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

    checkpoint = ModelCheckpoint('model/traffic_model.h5', monitor='val_accuracy', save_best_only=True, verbose=1)

    model.fit(
        train_generator,
        validation_data=val_generator,
        epochs=EPOCHS,
        callbacks=[checkpoint]
    )
    val_loss, val_accuracy = model.evaluate(val_generator)
    print(f"Validation Accuracy: {val_accuracy * 100:.2f}%")
else:
    print("Model file 'model/traffic_model.h5' found, skipping training.")
    model = load_model('model/traffic_model.h5')



COLOR_RANGES = {
    'Red': [
        (np.array([0, 120, 70]), np.array([10, 255, 255])),  
        (np.array([170, 120, 70]), np.array([180, 255, 255]))  
    ],
    'Yellow': [
        (np.array([20, 100, 100]), np.array([30, 255, 255]))  
    ],
    'Green': [
        (np.array([40, 50, 50]), np.array([90, 255, 255]))  
    ]
}


model = load_model('model/traffic_model.h5')
cap = cv2.VideoCapture(0)


#cap.set(cv2.CAP_PROP_AUTO_WB, 0)
#cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
#cap.set(cv2.CAP_PROP_EXPOSURE, -4)

def create_color_mask(hsv_img, color):
    mask = np.zeros(hsv_img.shape[:2], dtype=np.uint8)
    for lower, upper in COLOR_RANGES[color]:
        mask = cv2.bitwise_or(mask, cv2.inRange(hsv_img, lower, upper))
    return mask

prev_time = time.time()
confidence_threshold = 0.75

while True:
    ret, frame = cap.read()
    if not ret:
        break

    
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    hsv = cv2.GaussianBlur(hsv, (5, 5), 0)
    
   
    masks = {color: create_color_mask(hsv, color) for color in LABELS}
    
    
    kernel = np.ones((5,5), np.uint8)
    for color in LABELS:
        masks[color] = cv2.morphologyEx(masks[color], cv2.MORPH_OPEN, kernel)
        masks[color] = cv2.morphologyEx(masks[color], cv2.MORPH_CLOSE, kernel)
    
   
    detected_color = None
    max_pixels = 150
    pixel_counts = {}
    bounding_boxes = {}
    
    for color in LABELS:
        pixel_counts[color] = cv2.countNonZero(masks[color])
        contours, _ = cv2.findContours(masks[color], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            
            largest_contour = max(contours, key=cv2.contourArea)
            x, y, w, h = cv2.boundingRect(largest_contour)
            bounding_boxes[color] = (x, y, w, h)
            
            if pixel_counts[color] > max_pixels:
                max_pixels = pixel_counts[color]
                detected_color = color

    if detected_color:
        
        roi = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
        roi = roi.astype("float") / 255.0
        roi = img_to_array(roi)
        roi = np.expand_dims(roi, axis=0)

        preds = model.predict(roi, verbose=0)[0]
        confidence = np.max(preds)
        label_idx = np.argmax(preds)
        predicted_label = LABELS[label_idx]
        
       
        color_values = {
            'Red': (0, 0, 255),
            'Yellow': (0, 255, 255),
            'Green': (0, 255, 0)
        }
        action_messages = {
            'Red': 'STOP COMPLETELY',
            'Yellow': 'SLOW DOWN',
            'Green': 'GO AHEAD'
        }
        
       
        if confidence > confidence_threshold:
            if predicted_label == detected_color:
                display_color = color_values[predicted_label]
                main_text = f"{predicted_label} ({confidence*100:.1f}%)"
                action_text = action_messages[predicted_label]
            else:
                display_color = color_values[detected_color]
                main_text = f"{detected_color} detected (CNN unsure)"
                action_text = action_messages[detected_color]
        else:
            display_color = color_values[detected_color]
            main_text = f"{detected_color} detected (low confidence)"
            action_text = action_messages[detected_color]
        
        
        if detected_color in bounding_boxes:
            x, y, w, h = bounding_boxes[detected_color]
            cv2.rectangle(frame, (x, y), (x+w, y+h), display_color, 2)
        
        
        if detected_color == 'Red':
            winsound.Beep(440, 500)
        elif detected_color == 'Yellow':
            winsound.Beep(660, 300)
            time.sleep(0.2)
            winsound.Beep(660, 300)
        elif detected_color == 'Green':
            winsound.Beep(880, 500)
    else:
        display_color = (255, 255, 255)
        main_text = "No traffic light detected"
        action_text = ""

    
    current_time = time.time()
    fps = 1/(current_time - prev_time)
    prev_time = current_time

    
    frame_height, frame_width = frame.shape[:2]
    
    
    cv2.putText(frame, main_text, 
               (int(frame_width/2 - 150), 40),
               cv2.FONT_HERSHEY_SIMPLEX, 0.9, display_color, 2)
    
    
    if action_text:
        cv2.putText(frame, action_text,
                   (int(frame_width/2 - 100), 80),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.9, display_color, 2)
    
    
    cv2.putText(frame, f"FPS: {int(fps)}", 
               (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    
    
    for i, (color, mask) in enumerate(masks.items()):
        colored_mask = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        colored_mask[:,:,0] = 0
        if color == 'Red':
            colored_mask[:,:,2] = colored_mask[:,:,2] * 0.8
        elif color == 'Yellow':
            colored_mask[:,:,1] = colored_mask[:,:,1] * 0.8
        elif color == 'Green':
            colored_mask[:,:,0] = 0
        
        cv2.putText(colored_mask, f"{color}: {pixel_counts.get(color, 0)}", 
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.imshow(f"{color} Mask", colored_mask)
    
    cv2.imshow("Traffic Light Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()