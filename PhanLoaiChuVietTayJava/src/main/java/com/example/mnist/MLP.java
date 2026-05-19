package com.example.mnist;

import java.io.Serializable;
import java.util.Random;

public final class MLP implements Serializable {
    private static final long serialVersionUID = 1L;

    private final int inputSize;
    private final int hiddenSize;
    private final int outputSize;
    private final double[][] w1;
    private final double[] b1;
    private final double[][] w2;
    private final double[] b2;

    public MLP(int inputSize, int hiddenSize, int outputSize, long seed) {
        this.inputSize = inputSize;
        this.hiddenSize = hiddenSize;
        this.outputSize = outputSize;
        this.w1 = new double[inputSize][hiddenSize];
        this.b1 = new double[hiddenSize];
        this.w2 = new double[hiddenSize][outputSize];
        this.b2 = new double[outputSize];
        initWeights(seed);
    }

    public int predict(double[] input) {
        double[] probs = forward(input).output;
        int best = 0;
        for (int i = 1; i < probs.length; i++) {
            if (probs[i] > probs[best]) {
                best = i;
            }
        }
        return best;
    }

    public double confidence(double[] input) {
        ForwardResult result = forward(input);
        int pred = 0;
        for (int i = 1; i < result.output.length; i++) {
            if (result.output[i] > result.output[pred]) {
                pred = i;
            }
        }
        return result.output[pred];
    }

    public void trainSample(double[] input, int label, double learningRate) {
        ForwardResult f = forward(input);
        double[] dz2 = new double[outputSize];
        for (int k = 0; k < outputSize; k++) {
            dz2[k] = f.output[k] - (k == label ? 1.0 : 0.0);
        }

        double[] dh = new double[hiddenSize];
        for (int j = 0; j < hiddenSize; j++) {
            double sum = 0.0;
            for (int k = 0; k < outputSize; k++) {
                sum += dz2[k] * w2[j][k];
            }
            dh[j] = f.hidden[j] > 0.0 ? sum : 0.0;
        }

        for (int j = 0; j < hiddenSize; j++) {
            for (int k = 0; k < outputSize; k++) {
                w2[j][k] -= learningRate * f.hidden[j] * dz2[k];
            }
        }
        for (int k = 0; k < outputSize; k++) {
            b2[k] -= learningRate * dz2[k];
        }

        for (int i = 0; i < inputSize; i++) {
            for (int j = 0; j < hiddenSize; j++) {
                w1[i][j] -= learningRate * input[i] * dh[j];
            }
        }
        for (int j = 0; j < hiddenSize; j++) {
            b1[j] -= learningRate * dh[j];
        }
    }

    private ForwardResult forward(double[] input) {
        double[] hidden = new double[hiddenSize];
        for (int j = 0; j < hiddenSize; j++) {
            double z = b1[j];
            for (int i = 0; i < inputSize; i++) {
                z += input[i] * w1[i][j];
            }
            hidden[j] = Math.max(0.0, z);
        }

        double[] logits = new double[outputSize];
        for (int k = 0; k < outputSize; k++) {
            double z = b2[k];
            for (int j = 0; j < hiddenSize; j++) {
                z += hidden[j] * w2[j][k];
            }
            logits[k] = z;
        }
        return new ForwardResult(hidden, softmax(logits));
    }

    private void initWeights(long seed) {
        Random random = new Random(seed);
        double scale1 = Math.sqrt(2.0 / inputSize);
        double scale2 = Math.sqrt(2.0 / hiddenSize);
        for (int i = 0; i < inputSize; i++) {
            for (int j = 0; j < hiddenSize; j++) {
                w1[i][j] = random.nextGaussian() * scale1;
            }
        }
        for (int j = 0; j < hiddenSize; j++) {
            for (int k = 0; k < outputSize; k++) {
                w2[j][k] = random.nextGaussian() * scale2;
            }
        }
    }

    private static double[] softmax(double[] logits) {
        double max = logits[0];
        for (int i = 1; i < logits.length; i++) {
            max = Math.max(max, logits[i]);
        }
        double sum = 0.0;
        double[] out = new double[logits.length];
        for (int i = 0; i < logits.length; i++) {
            out[i] = Math.exp(logits[i] - max);
            sum += out[i];
        }
        for (int i = 0; i < out.length; i++) {
            out[i] /= sum;
        }
        return out;
    }

    private static final class ForwardResult {
        final double[] hidden;
        final double[] output;

        ForwardResult(double[] hidden, double[] output) {
            this.hidden = hidden;
            this.output = output;
        }
    }
}
