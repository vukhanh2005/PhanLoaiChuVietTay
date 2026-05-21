package com.example.mnist;

import java.io.File;
import java.io.IOException;
import java.util.Random;

public final class Trainer {
    private Trainer() {
    }

    public static MLP train(File dataDir, int epochs, double learningRate, File modelFile) throws IOException {
        //đọc dữ liệu MNIST
        System.out.println("Dang doc MNIST tu: " + dataDir.getPath());
        MnistDataset train = MnistDataset.load(dataDir, true);
        MnistDataset test = MnistDataset.load(dataDir, false);
        //tạo model MLP
        MLP model = new MLP(28 * 28, 50, 10, 42L);
        //tao thứ tự mẫu để train
        int[] order = createOrder(train.size());
        Random random = new Random(42L);
        //bắt đầu train
        for (int epoch = 1; epoch <= epochs; epoch++) {
            //xáo trộn thứ tự mẫu
            shuffle(order, random);
            //train model trên từng mẫu
            for (int n = 0; n < order.length; n++) {
                int i = order[n];
                model.trainSample(train.images[i], train.labels[i], learningRate);
            }
            double trainAcc = accuracy(model, train, 10000);
            double testAcc = accuracy(model, test, test.size());
            System.out.printf(
                "Epoch %d/%d | train_acc=%.4f | test_acc=%.4f%n",
                epoch,
                epochs,
                trainAcc,
                testAcc
            );
        }
        //lưu model ra file
        ModelIO.save(model, modelFile);
        System.out.println("Da luu model: " + modelFile.getPath());
        return model;
    }

    //tính độ chính xác của model trên tập dữ liệu
    public static double accuracy(MLP model, MnistDataset dataset, int limit) {
        int count = Math.min(limit, dataset.size());
        int correct = 0;
        for (int i = 0; i < count; i++) {
            if (model.predict(dataset.images[i]) == dataset.labels[i]) {
                correct++;
            }
        }
        return correct / (double) count;
    }
    //tạo thứ tự mẫu từ 0 đến size-1
    private static int[] createOrder(int size) {
        int[] order = new int[size];
        for (int i = 0; i < size; i++) {
            order[i] = i;
        }
        return order;
    }
    //xáo trộn thứ tự mẫu
    private static void shuffle(int[] values, Random random) {
        for (int i = values.length - 1; i > 0; i--) {
            int j = random.nextInt(i + 1);
            int tmp = values[i];
            values[i] = values[j];
            values[j] = tmp;
        }
    }
}
