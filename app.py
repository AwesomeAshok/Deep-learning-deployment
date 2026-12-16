
# Import libraries

import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image,ImageOps

# Load trained CNN model
model=tf.keras.models.load_model("mnist_cnn.keras")

# Create Web Application
st.title("MNIST Digit Classifier")
st.write("Upload a handwritten digit image")

# Upload Image
upload_file=st.file_uploader(
  "Upload Image",
  type=["png","jpg","jpeg"]
  
)

# Process Upload Image

if upload_file is not None:
  image=Image.open(upload_file).convert("L")
  st.image(image,caption="Uploaded Image")
  image=image.resize((28,28))

  #convert image to Array
  image_array = np.array(image)
  image_array = 255 - image_array

  # Normalize Image

  image_array=image_array/255.0

  # Reshape Image

  image_array=image_array.reshape(1,28,28,1)

  # Predict Image
  prediction = model.predict(image_array)
  predict_digit=np.argmax(prediction[0])*100
  confidence = float(np.max(prediction[0])) * 100

  # Display Result
  st.success(f"predicted digit:{predict_digit}")

  st.write(f"Confidence:{confidence:.2f}%")






















