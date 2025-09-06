import numpy as np
import tensorflow as tf
from tf_keras.models import Sequential
from tf_keras.layers import Conv2D, MaxPooling2D,Flatten,Dense
from tf_keras.preprocessing.image import ImageDataGenerator
import winsound
import time

img_size = 70
LABELS=['Red','Yellow','Green']
COLORS = {
    'Red': (0, 0, 150),
    'Yellow': (0, 255, 255),
    'Green': (0, 255, 0),
    'None': (255, 255, 255)
}
prev_time = time.time()
confidence_threshold = 0.8
datagen = ImageDataGenerator(rescale=1./255)
train_datagen = ImageDataGenerator(rescale=1./255)
val_datagen = ImageDataGenerator(rescale=1./255)

train_data = train_datagen.flow_from_directory(
    "train_data",
    target_size=(img_size, img_size),
    
    class_mode='categorical',
    subset='training'
)
val_data = val_datagen.flow_from_directory(
    "val_data",
    target_size=(img_size, img_size),
    
    class_mode='categorical',
    subset='validation'
)

model = Sequential([
    Conv2D(32, (3, 3), activation='relu', input_shape=(img_size, img_size, 3)),
    MaxPooling2D(2, 2),
    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),
    Flatten(),
    Dense(64, activation='relu'),
    Dense(3, activation='softmax') 
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

model.fit(train_data, validation_data=val_data, epochs=10)

model.save('model/traffic_model.h5')

import cv2
import numpy as np
from tf_keras.models import load_model
from tf_keras.preprocessing.image import img_to_array
current_label='None',

model = load_model('model/traffic_model.h5')
labels = ['Red', 'Yellow', 'Green']

cap = cv2.VideoCapture(0)
while True:
    ret, frame = cap.read()
    if not ret:
        break
    detected_color = None
    max_pixels = 150
    pixel_counts = {}
    bounding_boxes = {}

    roi = cv2.resize(frame, (img_size,img_size))
    roi = roi.astype("float") / 255.0
    roi = img_to_array(roi)
    roi = np.expand_dims(roi, axis=0)

    preds = model.predict(roi, verbose=0)[0]
    confidence = np.max(preds)
    label_idx = np.argmax(preds)

    current_label = LABELS[label_idx] if confidence > confidence_threshold else 'None'
    
        
    if current_label =='red':
        action_text = "Red Traffic Light - Action: PLEASE STOP"
        color=(0,0,150)
        winsound.Beep(440, 300)
    elif current_label=='Yellow':
         action_text = "Yellow Traffic Light - Action: WARNING"
         color=(0,255,255) 
         winsound.Beep(660, 200) 
         color=(0,255,0) 
    elif current_label == 'Green':
        action_text = "Green Traffic Light - Action: LET'S GO"
        color = (0, 255, 0)
        winsound.Beep(880, 300)
    else:
        action_text="waiting for traffic lights"
    
        
        

    current_time = time.time()
    fps = 1 / (current_time - prev_time)
    prev_time = current_time

    cv2.putText(frame, action_text, (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

    if confidence > confidence_threshold:
        cv2.putText(frame, f"Confidence: {confidence*100:.1f}%", (10, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    
    cv2.putText(frame, f"FPS: {int(fps)}", (10, 120),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    
    cv2.imshow("Traffic Light Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()       

