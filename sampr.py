from google.colab import files
uploaded = files.upload()

for filename in uploaded.keys():
    img = Image.open(filename).resize((30, 30))
    img_array = np.array(img) / 255.0
    prediction = np.argmax(model.predict(np.expand_dims(img_array, axis=0)))
    
    plt.imshow(img)
    plt.title(f"Result: {classes_names[prediction]}")
    plt.show()