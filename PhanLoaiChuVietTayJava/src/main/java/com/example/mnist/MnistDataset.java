package com.example.mnist;

import java.io.BufferedInputStream;
import java.io.DataInputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.IOException;

public final class MnistDataset {
    public final double[][] images;
    public final int[] labels;

    public MnistDataset(double[][] images, int[] labels) {
        this.images = images;
        this.labels = labels;
    }

    public int size() {
        return labels.length;
    }

    public static MnistDataset load(File dataDir, boolean train) throws IOException {
        String imageName = train ? "train-images-idx3-ubyte" : "t10k-images-idx3-ubyte";
        String labelName = train ? "train-labels-idx1-ubyte" : "t10k-labels-idx1-ubyte";
        double[][] images = readImages(new File(dataDir, imageName));
        int[] labels = readLabels(new File(dataDir, labelName));
        if (images.length != labels.length) {
            throw new IOException("So anh va so label khong khop.");
        }
        return new MnistDataset(images, labels);
    }

    private static double[][] readImages(File file) throws IOException {
        DataInputStream in = new DataInputStream(new BufferedInputStream(new FileInputStream(file)));
        try {
            int magic = in.readInt();
            if (magic != 2051) {
                throw new IOException("File image IDX khong hop le: " + file);
            }
            int count = in.readInt();
            int rows = in.readInt();
            int cols = in.readInt();
            double[][] images = new double[count][rows * cols];
            for (int i = 0; i < count; i++) {
                for (int p = 0; p < rows * cols; p++) {
                    images[i][p] = normalize(in.readUnsignedByte() / 255.0);
                }
            }
            return images;
        } finally {
            in.close();
        }
    }

    private static int[] readLabels(File file) throws IOException {
        DataInputStream in = new DataInputStream(new BufferedInputStream(new FileInputStream(file)));
        try {
            int magic = in.readInt();
            if (magic != 2049) {
                throw new IOException("File label IDX khong hop le: " + file);
            }
            int count = in.readInt();
            int[] labels = new int[count];
            for (int i = 0; i < count; i++) {
                labels[i] = in.readUnsignedByte();
            }
            return labels;
        } finally {
            in.close();
        }
    }

    public static double normalize(double value01) {
        return (value01 - 0.1307) / 0.3081;
    }
}
