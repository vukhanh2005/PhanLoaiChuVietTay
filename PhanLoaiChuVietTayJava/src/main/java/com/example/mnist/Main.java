package com.example.mnist;

import java.io.File;
import javax.swing.SwingUtilities;

public final class Main {
    private Main() {
    }

    public static void main(String[] args) throws Exception {
        Options options = Options.parse(args);
        File projectDir = new File(System.getProperty("user.dir"));
        File defaultDataDir = new File(projectDir.getParentFile(), "data/MNIST/raw");
        File dataDir = options.dataDir == null ? defaultDataDir : options.dataDir;
        File modelFile = options.modelFile == null ? new File(projectDir, "models/mlp-mnist.ser") : options.modelFile;

        MLP model;
        if (options.skipTrain) {
            model = ModelIO.load(modelFile);
            System.out.println("Da load model: " + modelFile.getPath());
        } else {
            model = Trainer.train(dataDir, options.epochs, options.learningRate, modelFile);
        }

        if (!options.noGui) {
            final MLP guiModel = model;
            SwingUtilities.invokeLater(new Runnable() {
                @Override
                public void run() {
                    new DigitRecognizerFrame(guiModel).setVisible(true);
                }
            });
        }
    }

    private static final class Options {
        int epochs = 3;
        double learningRate = 0.001;
        boolean noGui = false;
        boolean skipTrain = false;
        File dataDir;
        File modelFile;

        static Options parse(String[] args) {
            Options options = new Options();
            for (int i = 0; i < args.length; i++) {
                String arg = args[i];
                if ("--epochs".equals(arg)) {
                    options.epochs = Integer.parseInt(args[++i]);
                } else if ("--learning-rate".equals(arg)) {
                    options.learningRate = Double.parseDouble(args[++i]);
                } else if ("--no-gui".equals(arg)) {
                    options.noGui = true;
                } else if ("--skip-train".equals(arg)) {
                    options.skipTrain = true;
                } else if ("--data".equals(arg)) {
                    options.dataDir = new File(args[++i]);
                } else if ("--model".equals(arg)) {
                    options.modelFile = new File(args[++i]);
                } else if ("--help".equals(arg) || "-h".equals(arg)) {
                    printHelpAndExit();
                } else {
                    throw new IllegalArgumentException("Tham so khong hop le: " + arg);
                }
            }
            return options;
        }

        private static void printHelpAndExit() {
            System.out.println("Usage: run.cmd [--epochs N] [--learning-rate LR] [--no-gui] [--skip-train] [--data DIR] [--model FILE]");
            System.exit(0);
        }
    }
}
