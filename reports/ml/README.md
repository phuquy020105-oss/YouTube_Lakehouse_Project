# ML Report Bundle - YouTube Lakehouse

Bộ báo cáo được tổng hợp từ các kết quả MLflow đã được truy xuất trong phiên làm việc. Không huấn luyện lại model khi tạo bộ file này.

## Cấu trúc
- `training/`: so sánh mô hình, Group CV/holdout tổng hợp và Feature Ablation.
- `evaluation/`: Classification Report, Confusion Matrix, đánh giá Random Forest và Feature Ablation Full V2.
- `final_model/`: metadata Final Random Forest và phân bố nhãn.
- `category_analysis/`: Group CV theo danh mục.
- `figures/`: biểu đồ được dựng từ các metric/ma trận đã truy xuất.
- `ML_Final_Report.docx`: báo cáo tổng hợp tiếng Việt.

## Diễn giải quan trọng
- Group Holdout model comparison dùng Experiment 3, tập dữ liệu 36,342 rows và 6,248 channels.
- Random Forest Group CV Macro-F1 = 0.548255 ± 0.022377; Group Holdout Macro-F1 = 0.518361.
- Final Model run (Experiment 9) fit trên toàn bộ 36,342 rows sau model selection, không có holdout metrics trong final run. Dùng Group CV/holdout riêng để trình bày chất lượng.
- Feature Ablation (Experiment 4) là một thí nghiệm riêng, không gộp cùng runs so sánh 4 thuật toán.
- Category analysis (Experiment 8) là out-of-fold per-category metrics.
- Chưa có file Feature Importance trong artifact inventory đã kiểm tra; không có biểu đồ feature importance trong gói này.
- Chưa gồm kết quả inference 400 video; sẽ là báo cáo kiểm thử riêng.

## Nguồn MLflow
- Experiment 3: YouTube_Engagement_Tier_Group_Validation
- Experiment 4: YouTube_Engagement_Tier_Feature_Ablation
- Experiment 8: YouTube_Engagement_Category_Stratified_Group_CV
- Experiment 9: YouTube_Engagement_Tier_Final
