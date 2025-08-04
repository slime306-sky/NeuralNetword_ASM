import struct
import numpy as np
import matplotlib.pyplot as plt

IMAGE_FILE = "t10k-images.idx3-ubyte"
LABEL_FILE = "t10k-labels.idx1-ubyte"

def read_big_endian_uint32(file):
    return struct.unpack('>I', file.read(4))[0]

def xor_model(image_data):
    # In a real scenario, image_data would be used to generate "result.txt"
    # Here we just read from result.txt
    with open("result.txt", "rb") as f:
        data = f.read()

    if len(data) != 40:
        raise ValueError("Whoa! Output file is the wrong size. Expected 40 bytes (10 floats).")
    
    output = struct.unpack("ffffffffff", data)

    max_val = float('-inf')
    max_idx = -1

    for i, val in enumerate(output):
        if val > max_val:
            max_val = val
            max_idx = i

    return max_idx, max_val, output  # Return more info if needed

def read_mnist_image(index=0):
    with open(IMAGE_FILE, 'rb') as img_f, open(LABEL_FILE, 'rb') as lbl_f:
        # Read headers
        read_big_endian_uint32(img_f)  # magic number
        num_images = read_big_endian_uint32(img_f)
        num_rows = read_big_endian_uint32(img_f)
        num_cols = read_big_endian_uint32(img_f)

        read_big_endian_uint32(lbl_f)  # magic number
        num_labels = read_big_endian_uint32(lbl_f)

        if num_images != num_labels:
            raise ValueError("Mismatch between number of images and labels!")

        if index < 0 or index >= num_images:
            raise IndexError(f"Invalid image index {index}, must be between 0 and {num_images - 1}")

        image_size = num_rows * num_cols

        # Move to correct image and label
        img_f.seek(16 + index * image_size)
        lbl_f.seek(8 + index)

        raw_image = img_f.read(image_size)
        label = struct.unpack('B', lbl_f.read(1))[0]

        # Normalize to float32
        float_image = np.frombuffer(raw_image, dtype=np.uint8).astype(np.float32) / 255.0

        # Predict using model
        predicted_label, confidence, output_vector = xor_model(float_image)

        # Show image
        plt.imshow(float_image.reshape(num_rows, num_cols), cmap='gray')
        plt.title(f"True Label: {label} | Predicted: {predicted_label} (Confidence: {confidence:.4f})")
        plt.axis('off')
        plt.show()

if __name__ == "__main__":
    import sys
    try:
        index = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].strip() else 0
    except ValueError:
        index = 0
    read_mnist_image(index)
