# Pneumonia Detection in Chest X-Ray using Ensemble Learning   
(GoogLeNet + ResNet + DenseNet)  
# 📌 Project Overview  
Repository này tập trung vào việc phát triển một mô hình phân loại hình ảnh y tế nhằm phát hiện bệnh viêm phổi qua ảnh X-quang ngực. Điểm cốt lõi của mô hình là kỹ thuật Ensemble Learning, kết hợp sức mạnh của 3 kiến trúc Deep Learning để đạt được độ chính xác và độ ổn định, giảm thiểu tỷ lệ chẩn đoán sai trong y khoa.  
![](images/image_1.jpg)
# 🏗 Methodology & Architecture   
Hệ thống sử dụng chiến lược Weighted Averaging Ensemble (hoặc Voting) dựa trên 3 mô hình tiền huấn luyện (Pre-trained Models):  
+ GoogLeNet (Inception v3): Sử dụng các bộ lọc đa kích thước để bắt lấy các đặc trưng ở nhiều quy mô khác nhau.  
+ ResNet (Residual Network): Giải quyết vấn đề vanishing gradient trong mạng sâu, giúp học các đặc trưng chi tiết hiệu quả.  
+ DenseNet (Densely Connected Network): Tối ưu hóa việc truyền dẫn thông tin và tái sử dụng đặc trưng giữa các lớp.  

Công thức kết hợp đầu ra (Softmax Layer): P_final = w_1 * P_googlenet + w_2 * P_resnet + w_3 * P_densenet với tổng w_1 + w_2 + w_3 = 1  
# 📊 Dataset  
![](images/image_2.jpg)
+ Tên: Chest X-Ray Images (Pneumonia).  
+ Nguồn: https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia  
+ Cấu trúc: Gồm 3 thư mục chính train, val, test với hai nhãn: Normal và Pneumonia.  
# 🚀 Cấu hình tham số  
+ LEARNING_RATE_MAX = 0.01  
+ LEARNING_RATE_MIN = 0.0001  
+ WEIGHT_DECAY = 0.0001  
+ MOMENTUM = 0.9  
+ NUM_EPOCHES = 10  
+ NUM_CLASSES = 2  
+ P_DROPOUT = 0.25  
+ FEATURES_DIM = 1024  
# 📈 Results & Performance  
| Model         | Precision  | Recall     | F1-Score   |
|---------------|------------|------------|------------|
| GoogLeNet     | 0.7887     | 0.7218     |  0.7336    |
| ResNet        | 0.8349     | 0.7632     |  0.7787    |
| DenseNet      | 0.8319     | 0.7282     |  0.7423    |
| Ensemble      | 0.8758     | 0.7474     |  0.7650    |   
# 📂 Project Structure  
|-googenet_detection.ipynb: notebook huấn luyện googlenet  
|-resnet_detection.ipynb: notebook huấn luyện resnet  
|-densenet_detection.ipynb: notebook huấn luyện densenet    
|-enet_detection.ipynb: notebook huấn luyện esemble learning  
# 💻 Installation & Setup  
Môi trường UV: Python 3.9 +  
# 🤝 Contributing  
Đóng góp này chỉ với mục đích kiểm thử trên tài liệu đã được công bố.  
Nguồn tài liệu tham khảo tại đây: https://arxiv.org/pdf/2201.11440  



