package com.example.mnist;

import java.io.Serializable;
import java.util.Random;

// Định nghĩa lớp MLP (Mạng nơ-ron đa lớp) có khả năng mã hóa dữ liệu để lưu tệp
public final class MLP implements Serializable {
    // Mã định danh phiên bản để đảm bảo tính tương thích khi đọc/ghi file mã hóa
    private static final long serialVersionUID = 1L;

    // Khai báo số lượng nút (nơ-ron) của lớp đầu vào
    private final int inputSize;
    // Khai báo số lượng nút (nơ-ron) của lớp ẩn
    private final int hiddenSize;
    // Khai báo số lượng nút (nơ-ron) của lớp đầu ra
    private final int outputSize;
    // Khai báo mảng 2 chiều chứa trọng số giữa lớp đầu vào và lớp ẩn
    private final double[][] w1;
    // Khai báo mảng 1 chiều chứa hệ số chệch (bias) của lớp ẩn
    private final double[] b1;
    // Khai báo mảng 2 chiều chứa trọng số giữa lớp ẩn và lớp đầu ra
    private final double[][] w2;
    // Khai báo mảng 1 chiều chứa hệ số chệch (bias) của lớp đầu ra
    private final double[] b2;

    // Hàm khởi tạo để thiết lập cấu trúc và khởi tạo giá trị ban đầu cho mạng
    public MLP(int inputSize, int hiddenSize, int outputSize, long seed) {
        // Gán giá trị kích thước đầu vào được truyền vào cho biến của lớp
        this.inputSize = inputSize;
        // Gán giá trị kích thước lớp ẩn được truyền vào cho biến của lớp
        this.hiddenSize = hiddenSize;
        // Gán giá trị kích thước đầu ra được truyền vào cho biến của lớp
        this.outputSize = outputSize;
        // Cấp phát vùng nhớ cho ma trận trọng số lớp 1 với kích thước tương ứng
        this.w1 = new double[inputSize][hiddenSize];
        // Cấp phát vùng nhớ cho mảng hệ số chệch lớp 1
        this.b1 = new double[hiddenSize];
        // Cấp phát vùng nhớ cho ma trận trọng số lớp 2 với kích thước tương ứng
        this.w2 = new double[hiddenSize][outputSize];
        // Cấp phát vùng nhớ cho mảng hệ số chệch lớp 2
        this.b2 = new double[outputSize];
        // Gọi hàm để nạp các giá trị ngẫu nhiên ban đầu vào các ma trận trọng số
        initWeights(seed);
    }

    // Hàm nhận diện (dự đoán) nhãn của dữ liệu đầu vào
    public int predict(double[] input) {
        // Thực hiện lan truyền xuôi và lấy mảng xác suất kết quả đầu ra
        double[] probs = forward(input).output;
        // Khởi tạo biến lưu vị trí có xác suất cao nhất ban đầu là vị trí số 0
        int best = 0;
        // Duyệt qua từng phần tử trong mảng xác suất từ vị trí số 1 trở đi
        for (int i = 1; i < probs.length; i++) {
            // Nếu xác suất tại vị trí hiện tại lớn hơn xác suất tại vị trí tốt nhất đã biết
            if (probs[i] > probs[best]) {
                // Cập nhật vị trí tốt nhất bằng vị trí hiện tại
                best = i;
            }
        }
        // Trả về vị trí (nhãn số) có xác suất cao nhất tìm được
        return best;
    }

    // Hàm lấy mức độ tự tin (xác suất cao nhất) của dự đoán
    public double confidence(double[] input) {
        // Chạy thuật toán lan truyền xuôi để có kết quả đầu ra của mạng
        ForwardResult result = forward(input);
        // Khởi tạo biến chỉ số của dự đoán cao nhất ban đầu bằng 0
        int pred = 0;
        // Vòng lặp duyệt qua tất cả các đầu ra để tìm phần tử lớn nhất
        for (int i = 1; i < result.output.length; i++) {
            // Nếu giá trị xác suất ở vị trí i lớn hơn vị trí dự đoán hiện tại
            if (result.output[i] > result.output[pred]) {
                // Đổi chỉ số dự đoán cao nhất thành i
                pred = i;
            }
        }
        // Trả về giá trị phần trăm (xác suất) lớn nhất tìm được
        return result.output[pred];
    }

    // Hàm thực hiện huấn luyện mạng bằng 1 mẫu dữ liệu cụ thể
    public void trainSample(double[] input, int label, double learningRate) {
        // Bước 1: Lan truyền dữ liệu xuôi để lấy giá trị kích hoạt tại các lớp
        ForwardResult f = forward(input);
        // Khởi tạo mảng chứa sai số (gradient) tại lớp đầu ra
        double[] dz2 = new double[outputSize];
        // Vòng lặp tính toán sai số cho từng nút ở lớp đầu ra
        for (int k = 0; k < outputSize; k++) {
            // Lấy xác suất dự đoán trừ đi nhãn đúng (nhãn đúng = 1.0, các nhãn khác = 0.0)
            dz2[k] = f.output[k] - (k == label ? 1.0 : 0.0);
        }

        // Khởi tạo mảng chứa sai số lan truyền ngược về lớp ẩn
        double[] dh = new double[hiddenSize];
        // Vòng lặp tính sai số cho từng nút thuộc lớp ẩn
        for (int j = 0; j < hiddenSize; j++) {
            // Khởi tạo biến tích lũy tổng sai số từ lớp đầu ra truyền về
            double sum = 0.0;
            // Vòng lặp thu thập sai số từ tất cả các nút ở lớp đầu ra
            for (int k = 0; k < outputSize; k++) {
                // Cộng dồn tích của sai số nút đầu ra k với trọng số kết nối w2
                sum += dz2[k] * w2[j][k];
            }
            // Nhân với đạo hàm hàm ReLU (nếu giá trị lớp ẩn > 0 thì giữ nguyên, ngược lại bằng 0)
            dh[j] = f.hidden[j] > 0.0 ? sum : 0.0;
        }

        // Vòng lặp duyệt qua các nút lớp ẩn để chuẩn bị cập nhật trọng số lớp 2
        for (int j = 0; j < hiddenSize; j++) {
            // Vòng lặp duyệt qua các nút lớp đầu ra
            for (int k = 0; k < outputSize; k++) {
                // Cập nhật w2 bằng cách trừ đi hệ số học nhân giá trị kích hoạt ẩn nhân sai số đầu ra
                w2[j][k] -= learningRate * f.hidden[j] * dz2[k];
            }
        }
        // Vòng lặp duyệt qua từng nút đầu ra để cập nhật hệ số chệch (bias) b2
        for (int k = 0; k < outputSize; k++) {
            // Giảm giá trị b2 dựa theo tốc độ học và sai số tại nút đó
            b2[k] -= learningRate * dz2[k];
        }

        // Vòng lặp duyệt qua các nút đầu vào để chuẩn bị cập nhật trọng số lớp 1
        for (int i = 0; i < inputSize; i++) {
            // Vòng lặp duyệt qua các nút lớp ẩn
            for (int j = 0; j < hiddenSize; j++) {
                // Cập nhật w1 bằng cách trừ đi hệ số học nhân giá trị đầu vào nhân sai số lớp ẩn
                w1[i][j] -= learningRate * input[i] * dh[j];
            }
        }
        // Vòng lặp duyệt qua từng nút lớp ẩn để cập nhật hệ số chệch (bias) b1
        for (int j = 0; j < hiddenSize; j++) {
            // Giảm giá trị b1 dựa theo tốc độ học và sai số tại nút ẩn đó
            b1[j] -= learningRate * dh[j];
        }
    }
 
    // Hàm xử lý việc truyền dữ liệu từ đầu vào tiến về đầu ra của mạng
    private ForwardResult forward(double[] input) { 
        // Tạo mảng lưu trữ giá trị sau khi kích hoạt của lớp ẩn
        double[] hidden = new double[hiddenSize];
        // Vòng lặp tính toán giá trị cho từng nút thuộc lớp ẩn
        for (int j = 0; j < hiddenSize; j++) {
            // Đặt giá trị tổng ban đầu bằng chính hệ số chệch bias của nút đó
            double z = b1[j];
            // Vòng lặp tính tổng tích vô hướng của đầu vào với trọng số w1 tương ứng
            for (int i = 0; i < inputSize; i++) {
                // Cộng dồn tích của giá trị đầu vào i và trọng số kết nối
                z += input[i] * w1[i][j];
            }
            // Áp dụng hàm kích hoạt ReLU: giữ nguyên nếu > 0, ép về 0 nếu âm
            hidden[j] = Math.max(0.0, z);
        }

        // Tạo mảng lưu giá trị thô trước kích hoạt của lớp đầu ra (Logits)
        double[] logits = new double[outputSize];
        // Vòng lặp tính toán giá trị cho từng nút thuộc lớp đầu ra
        for (int k = 0; k < outputSize; k++) {
            // Đặt giá trị tổng ban đầu bằng hệ số chệch bias lớp 2 của nút đó
            double z = b2[k];
            // Vòng lặp tính tổng tích vô hướng của giá trị lớp ẩn với trọng số w2
            for (int j = 0; j < hiddenSize; j++) {
                // Cộng dồn tích của giá trị kích hoạt lớp ẩn j và trọng số kết nối
                z += hidden[j] * w2[j][k];
            }
            // Gán tổng tính được vào mảng logits đầu ra thô
            logits[k] = z;
        }
        // Đóng gói mảng lớp ẩn và mảng kết quả sau hàm Softmax để trả về kết quả cuối cùng
        return new ForwardResult(hidden, softmax(logits));
    }

    // Hàm tạo các giá trị ngẫu nhiên ban đầu cho trọng số của mô hình
    private void initWeights(long seed) {
        // Tạo đối tượng sinh số ngẫu nhiên dựa vào một hạt giống cố định
        Random random = new Random(seed);
        // Tính tỷ lệ độ lệch chuẩn He cho lớp 1 căn bậc hai của (2 / số đầu vào)
        double scale1 = Math.sqrt(2.0 / inputSize);
        // Tính tỷ lệ độ lệch chuẩn He cho lớp 2 căn bậc hai của (2 / số nút ẩn)
        double scale2 = Math.sqrt(2.0 / hiddenSize);
        // Vòng lặp duyệt qua toàn bộ số lượng nút đầu vào
        for (int i = 0; i < inputSize; i++) {
            // Vòng lặp duyệt qua toàn bộ số lượng nút lớp ẩn
            for (int j = 0; j < hiddenSize; j++) {
                // Gán trọng số w1 bằng một số ngẫu nhiên phân phối chuẩn nhân hệ số tỷ lệ lớp 1
                w1[i][j] = random.nextGaussian() * scale1;
            }
        }
        // Vòng lặp duyệt qua toàn bộ số lượng nút lớp ẩn để cấu hình lớp tiếp theo
        for (int j = 0; j < hiddenSize; j++) {
            // Vòng lặp duyệt qua toàn bộ số lượng nút đầu ra
            for (int k = 0; k < outputSize; k++) {
                // Gán trọng số w2 bằng một số ngẫu nhiên phân phối chuẩn nhân hệ số tỷ lệ lớp 2
                w2[j][k] = random.nextGaussian() * scale2;
            }
        }
    }

    // Hàm biến đổi các giá trị thô thành xác suất (Hàm Softmax)
    private static double[] softmax(double[] logits) {
        // Mặc định giả định giá trị đầu tiên là giá trị lớn nhất trong mảng thô
        double max = logits[0];
        // Vòng lặp quét qua mảng từ phần tử thứ 2 để tìm giá trị cực đại thực sự
        for (int i = 1; i < logits.length; i++) {
            // Cập nhật giá trị lớn nhất nếu tìm thấy phần tử nào lớn hơn biến max
            max = Math.max(max, logits[i]);
        }
        // Biến dùng để cộng dồn mẫu số (tổng của các lũy thừa cơ số e)
        double sum = 0.0;
        // Tạo mảng mới có kích thước bằng mảng logits để chứa kết quả trung gian
        double[] out = new double[logits.length];
        // Vòng lặp tính toán giá trị mũ e cho từng phần tử
        for (int i = 0; i < logits.length; i++) {
            // Tính e^(giá trị hiện tại - max) nhằm mục đích chống lỗi tràn số bộ nhớ
            out[i] = Math.exp(logits[i] - max);
            // Cộng dồn kết quả vừa tính vào biến tổng số
            sum += out[i];
        }
        // Vòng lặp thực hiện việc chuẩn hóa dữ liệu đầu ra thành phần trăm xác suất
        for (int i = 0; i < out.length; i++) {
            // Chia từng phần tử đã tính lũy thừa cho tổng số để đưa giá trị về khoảng [0, 1]
            out[i] /= sum;
        }
        // Trả về mảng chứa các phân phối xác suất có tổng bằng 1.0
        return out;
    }

    // Lớp nội bộ đóng vai trò cấu trúc dữ liệu lưu kết quả trả về từ hàm forward
    private static final class ForwardResult {
        // Biến hằng chứa mảng trạng thái lớp ẩn
        final double[] hidden;
        // Biến hằng chứa mảng trạng thái đầu ra cuối cùng
        final double[] output;

        // Hàm khởi tạo để gắn dữ liệu vào cấu trúc lưu trữ này khi tạo mới
        ForwardResult(double[] hidden, double[] output) {
            // Lưu mảng kích hoạt lớp ẩn vào cấu trúc
            this.hidden = hidden;
            // Lưu mảng xác suất đầu ra vào cấu trúc
            this.output = output;
        }
    }
}