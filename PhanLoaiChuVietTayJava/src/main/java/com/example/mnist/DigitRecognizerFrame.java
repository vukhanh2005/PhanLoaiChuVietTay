package com.example.mnist;

import java.awt.BorderLayout;
import java.awt.Color;
import java.awt.Dimension;
import java.awt.Graphics;
import java.awt.Graphics2D;
import java.awt.RenderingHints;
import java.awt.event.MouseAdapter;
import java.awt.event.MouseEvent;
import java.awt.image.BufferedImage;
import javax.swing.JButton;
import javax.swing.JFrame;
import javax.swing.JLabel;
import javax.swing.JOptionPane;
import javax.swing.JPanel;
import javax.swing.SwingConstants;

public final class DigitRecognizerFrame extends JFrame {
    private static final int CANVAS_SIZE = 280;
    private static final int MODEL_SIZE = 28;

    private final MLP model;
    private final DrawPanel drawPanel;

    public DigitRecognizerFrame(MLP model) {
        super("Phan loai chu so viet tay - Java MLP");
        this.model = model;
        this.drawPanel = new DrawPanel();
        setDefaultCloseOperation(JFrame.EXIT_ON_CLOSE);
        setResizable(false);
        setLayout(new BorderLayout(8, 8));

        JLabel title = new JLabel("Ve mot chu so tu 0 den 9", SwingConstants.CENTER);
        add(title, BorderLayout.NORTH);
        add(drawPanel, BorderLayout.CENTER);

        JPanel actions = new JPanel();
        JButton predict = new JButton("Du doan");
        JButton clear = new JButton("Xoa");
        predict.addActionListener(e -> predictDigit());
        clear.addActionListener(e -> drawPanel.clear());
        actions.add(predict);
        actions.add(clear);
        add(actions, BorderLayout.SOUTH);

        pack();
        setLocationRelativeTo(null);
    }

    private void predictDigit() {
        if (drawPanel.isBlank()) {
            JOptionPane.showMessageDialog(this, "Hay ve mot chu so truoc khi du doan.");
            return;
        }
        double[] input = preprocess(drawPanel.getImage());
        int digit = model.predict(input);
        double confidence = model.confidence(input) * 100.0;
        JOptionPane.showMessageDialog(
            this,
            String.format("So du doan: %d%nDo tin cay: %.2f%%", digit, confidence),
            "Ket qua du doan",
            JOptionPane.INFORMATION_MESSAGE
        );
    }

    private static double[] preprocess(BufferedImage source) {
        Bounds bounds = findBounds(source);
        BufferedImage result = new BufferedImage(MODEL_SIZE, MODEL_SIZE, BufferedImage.TYPE_BYTE_GRAY);
        Graphics2D g = result.createGraphics();
        g.setColor(Color.BLACK);
        g.fillRect(0, 0, MODEL_SIZE, MODEL_SIZE);
        if (bounds != null) {
            int bw = bounds.maxX - bounds.minX + 1;
            int bh = bounds.maxY - bounds.minY + 1;
            double scale = 20.0 / Math.max(bw, bh);
            int nw = Math.max(1, (int) Math.round(bw * scale));
            int nh = Math.max(1, (int) Math.round(bh * scale));
            BufferedImage digit = source.getSubimage(bounds.minX, bounds.minY, bw, bh);
            double[] center = centerOfMass(digit);
            int left = clamp((int) Math.round((MODEL_SIZE / 2.0) - center[0] * nw / bw), 0, MODEL_SIZE - nw);
            int top = clamp((int) Math.round((MODEL_SIZE / 2.0) - center[1] * nh / bh), 0, MODEL_SIZE - nh);
            g.setRenderingHint(RenderingHints.KEY_INTERPOLATION, RenderingHints.VALUE_INTERPOLATION_BICUBIC);
            g.drawImage(digit, left, top, nw, nh, null);
        }
        g.dispose();

        double[] input = new double[MODEL_SIZE * MODEL_SIZE];
        for (int y = 0; y < MODEL_SIZE; y++) {
            for (int x = 0; x < MODEL_SIZE; x++) {
                int gray = result.getRaster().getSample(x, y, 0);
                input[y * MODEL_SIZE + x] = MnistDataset.normalize(gray / 255.0);
            }
        }
        return input;
    }

    private static Bounds findBounds(BufferedImage image) {
        Bounds b = null;
        for (int y = 0; y < image.getHeight(); y++) {
            for (int x = 0; x < image.getWidth(); x++) {
                int gray = image.getRaster().getSample(x, y, 0);
                if (gray > 0) {
                    if (b == null) {
                        b = new Bounds(x, y, x, y);
                    } else {
                        b.include(x, y);
                    }
                }
            }
        }
        return b;
    }

    private static double[] centerOfMass(BufferedImage image) {
        double sum = 0.0;
        double sx = 0.0;
        double sy = 0.0;
        for (int y = 0; y < image.getHeight(); y++) {
            for (int x = 0; x < image.getWidth(); x++) {
                int gray = image.getRaster().getSample(x, y, 0);
                sum += gray;
                sx += x * gray;
                sy += y * gray;
            }
        }
        if (sum == 0.0) {
            return new double[] { image.getWidth() / 2.0, image.getHeight() / 2.0 };
        }
        return new double[] { sx / sum, sy / sum };
    }

    private static int clamp(int value, int min, int max) {
        return Math.max(min, Math.min(max, value));
    }

    private static final class DrawPanel extends JPanel {
        private final BufferedImage image;
        private int lastX = -1;
        private int lastY = -1;

        DrawPanel() {
            setPreferredSize(new Dimension(CANVAS_SIZE, CANVAS_SIZE));
            setBackground(Color.BLACK);
            image = new BufferedImage(CANVAS_SIZE, CANVAS_SIZE, BufferedImage.TYPE_BYTE_GRAY);
            clear();
            MouseAdapter mouse = new MouseAdapter() {
                @Override
                public void mousePressed(MouseEvent e) {
                    lastX = e.getX();
                    lastY = e.getY();
                }

                @Override
                public void mouseDragged(MouseEvent e) {
                    drawLine(e.getX(), e.getY());
                }

                @Override
                public void mouseReleased(MouseEvent e) {
                    lastX = -1;
                    lastY = -1;
                }
            };
            addMouseListener(mouse);
            addMouseMotionListener(mouse);
        }

        BufferedImage getImage() {
            return image;
        }

        boolean isBlank() {
            return findBounds(image) == null;
        }

        void clear() {
            Graphics2D g = image.createGraphics();
            g.setColor(Color.BLACK);
            g.fillRect(0, 0, image.getWidth(), image.getHeight());
            g.dispose();
            repaint();
        }

        private void drawLine(int x, int y) {
            if (lastX < 0 || lastY < 0) {
                lastX = x;
                lastY = y;
            }
            Graphics2D g = image.createGraphics();
            g.setColor(Color.WHITE);
            g.setStroke(new java.awt.BasicStroke(18, java.awt.BasicStroke.CAP_ROUND, java.awt.BasicStroke.JOIN_ROUND));
            g.drawLine(lastX, lastY, x, y);
            g.dispose();
            lastX = x;
            lastY = y;
            repaint();
        }

        @Override
        protected void paintComponent(Graphics g) {
            super.paintComponent(g);
            g.drawImage(image, 0, 0, null);
        }
    }

    private static final class Bounds {
        int minX;
        int minY;
        int maxX;
        int maxY;

        Bounds(int minX, int minY, int maxX, int maxY) {
            this.minX = minX;
            this.minY = minY;
            this.maxX = maxX;
            this.maxY = maxY;
        }

        void include(int x, int y) {
            minX = Math.min(minX, x);
            minY = Math.min(minY, y);
            maxX = Math.max(maxX, x);
            maxY = Math.max(maxY, y);
        }
    }
}
