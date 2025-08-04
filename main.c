#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>

#define IMAGE_FILE "t10k-images.idx3-ubyte"
#define LABEL_FILE "t10k-labels.idx1-ubyte"

extern void mnistModel(const float *image_data, int length);

uint32_t read_big_endian(FILE *fp) {
    uint8_t bytes[4];
    fread(bytes, sizeof(uint8_t), 4, fp);
    return (bytes[0] << 24) | (bytes[1] << 16) | (bytes[2] << 8) | bytes[3];
}

int main(int argc, char *argv[]) {
    int target_index = 0;  // Default index

    if (argc > 1) {
        target_index = atoi(argv[1]);
    }

    FILE *image_file = fopen(IMAGE_FILE, "rb");
    FILE *label_file = fopen(LABEL_FILE, "rb");

    if (!image_file || !label_file) {
        printf("Error opening files 😵\n");
        return 1;
    }

    uint32_t magic_images = read_big_endian(image_file);
    uint32_t num_images = read_big_endian(image_file);
    uint32_t num_rows = read_big_endian(image_file);
    uint32_t num_cols = read_big_endian(image_file);

    uint32_t magic_labels = read_big_endian(label_file);
    uint32_t num_labels = read_big_endian(label_file);

    if (num_images != num_labels) {
        printf("Mismatch between images and labels! 😬\n");
        return 1;
    }

    if (target_index < 0 || target_index >= num_images) {
        printf("Invalid image index: %d (must be between 0 and %d)\n", target_index, num_images - 1);
        return 1;
    }

    int image_size = num_rows * num_cols;
    unsigned char *raw_image = malloc(image_size);
    float *float_image = malloc(image_size * sizeof(float));
    unsigned char label;

    if (!raw_image || !float_image) {
        printf("Memory allocation failed 😓\n");
        return 1;
    }

    // 🧠 Move file pointers to the correct index
    fseek(image_file, 16 + target_index * image_size, SEEK_SET); // Skip header (16 bytes)
    fseek(label_file, 8 + target_index, SEEK_SET);               // Skip header (8 bytes)

    fread(raw_image, sizeof(unsigned char), image_size, image_file);
    fread(&label, sizeof(unsigned char), 1, label_file);

    printf("🔥 Label of image at index %d is: %d\n", target_index, label);

    // Convert to float and normalize
    for (int i = 0; i < image_size; i++) {
        float_image[i] = raw_image[i] / 255.0f;
    }

    mnistModel(float_image, image_size);
    

    free(raw_image);
    free(float_image);
    fclose(image_file);
    fclose(label_file);

    return 0;
}
