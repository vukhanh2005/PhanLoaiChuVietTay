package com.example.mnist;

import java.io.BufferedInputStream;
import java.io.DataInputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.IOException;

/**
 * Class dùng để đọc và lưu dataset MNIST.
 * 
 * images  : chứa dữ liệu ảnh
 * labels  : chứa nhãn tương ứng của ảnh
 */

public final class MnistDataset {

     // Mảng chứa toàn bộ ảnh MNIST
    // Mỗi ảnh là một vector gồm 784 pixel (28x28)
    public final double[][] images;

    // Mảng chứa nhãn của từng ảnh (0 -> 9)
    public final int[] labels;

     /**
     * Constructor khởi tạo dataset.
     * 
     * @param images dữ liệu ảnh
     * @param labels nhãn tương ứng
     */
    public MnistDataset(double[][] images, int[] labels) {
        this.images = images;
        this.labels = labels;
    }

      /**
     * Trả về số lượng mẫu dữ liệu.
     * 
     * @return số lượng ảnh trong dataset
     */
    public int size() {
        return labels.length;
    }

    /**
     * Hàm load dataset MNIST từ thư mục.
     * 
     * train = true  -> đọc tập train
     * train = false -> đọc tập test
     * 
     * Hàm này sẽ:
     * 1. Xác định tên file image + label
     * 2. Đọc dữ liệu ảnh
     * 3. Đọc dữ liệu nhãn
     * 4. Kiểm tra số lượng ảnh và label có khớp không
     * 5. Trả về object MnistDataset
     * 
     * @param dataDir thư mục chứa file MNIST
     * @param train xác định train/test
     * @return dataset MNIST
     * @throws IOException lỗi đọc file
     */
    public static MnistDataset load(File dataDir, boolean train) throws IOException {

         // Chọn tên file image tùy theo train hay test
        String imageName = train ? "train-images-idx3-ubyte" : "t10k-images-idx3-ubyte";

         // Chọn tên file label tùy theo train hay test
        String labelName = train ? "train-labels-idx1-ubyte" : "t10k-labels-idx1-ubyte";
        
        // Đọc dữ liệu ảnh
        double[][] images = readImages(new File(dataDir, imageName));

          // Đọc dữ liệu label
        int[] labels = readLabels(new File(dataDir, labelName));

        // Kiểm tra số lượng ảnh và label có khớp không
        if (images.length != labels.length) {
            throw new IOException("So anh va so label khong khop.");
        }

        // Tạo object dataset và trả về
        return new MnistDataset(images, labels);
    }

     /**
     * Hàm đọc file ảnh IDX của MNIST.
     * 
     * Công việc:
     * 1. Mở file ảnh
     * 2. Đọc header IDX
     * 3. Kiểm tra magic number
     * 4. Đọc số lượng ảnh và kích thước ảnh
     * 5. Đọc từng pixel
     * 6. Normalize pixel
     * 7. Trả về mảng ảnh
     * 
     * @param file file image IDX
     * @return mảng ảnh đã normalize
     * @throws IOException lỗi đọc file
     */
    private static double[][] readImages(File file) throws IOException {

        // Tạo luồng đọc dữ liệu nhị phân từ file
        DataInputStream in = new DataInputStream(new BufferedInputStream(new FileInputStream(file)));
        try {
            // Đọc magic number để kiểm tra định dạng file IDX image
            int magic = in.readInt();

            // File image MNIST phải có magic number = 2051
            if (magic != 2051) {
                throw new IOException("File image IDX khong hop le: " + file);
            }
             // Đọc số lượng ảnh
            int count = in.readInt();

             // Đọc số hàng của ảnh
            int rows = in.readInt();

             // Đọc số cột của ảnh
            int cols = in.readInt();

             // Tạo mảng lưu toàn bộ ảnh
            // rows * cols = số pixel của mỗi ảnh
            double[][] images = new double[count][rows * cols];

             // Duyệt từng ảnh
            for (int i = 0; i < count; i++) {

                 // Duyệt từng pixel trong ảnh
                for (int p = 0; p < rows * cols; p++) {

                    // Đọc pixel dạng byte (0 -> 255)
                    // Chia 255 để đưa về khoảng 0 -> 1
                    // Sau đó normalize dữ liệu
                    images[i][p] = normalize(in.readUnsignedByte() / 255.0);
                }
            }
            return images;
        } finally {
            in.close();
        }
    }


     /**
     * Hàm đọc file label IDX của MNIST.
     * 
     * Công việc:
     * 1. Mở file label
     * 2. Kiểm tra magic number
     * 3. Đọc số lượng label
     * 4. Đọc từng nhãn
     * 5. Trả về mảng label
     * 
     * @param file file label IDX
     * @return mảng nhãn
     * @throws IOException lỗi đọc file
     */
    private static int[] readLabels(File file) throws IOException {

         // Tạo luồng đọc file nhị phân
        DataInputStream in = new DataInputStream(new BufferedInputStream(new FileInputStream(file)));
        try {
            // Đọc magic number của file label
            int magic = in.readInt();

             // File label MNIST phải có magic number = 2049
            if (magic != 2049) {
                throw new IOException("File label IDX khong hop le: " + file);
            }

             // Đọc số lượng label
            int count = in.readInt();

             // Tạo mảng chứa labels
            int[] labels = new int[count];

            // Đọc từng label
            for (int i = 0; i < count; i++) {

                // Mỗi label là số từ 0 -> 9
                labels[i] = in.readUnsignedByte();
            }
            return labels;
        } finally {

            // Đóng file
            in.close();
        }
    }

     /**
     * Hàm normalize dữ liệu pixel.
     * 
     * Công thức:
     * 
     * x' = (x - mean) / std
     * 
     * mean = 0.1307
     * std  = 0.3081
     * 
     * Mục đích:
     * - Giúp mạng neural học nhanh hơn
     * - Gradient ổn định hơn
     * - Tăng độ chính xác
     * 
     * @param value01 pixel trong khoảng 0 -> 1
     * @return giá trị đã normalize
     */
    public static double normalize(double value01) {
        return (value01 - 0.1307) / 0.3081;
    }
}
