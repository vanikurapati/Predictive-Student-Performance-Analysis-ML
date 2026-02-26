# 🎓 Predictive Student Performance Analysis Using Machine Learning

## 📊 Project Overview
This project focuses on predicting student academic performance using Machine Learning algorithms. The system analyzes various academic and behavioral factors to categorize students into performance levels and help institutions identify students who may require academic support. This project is being developed as part of an academic internship and major project.

## 🎯 Project Objectives - 
**Data Collection**: Gather comprehensive student data through Google Forms  
**Data Preprocessing**: Clean, transform, and prepare data for ML models  
**Feature Engineering**: Extract meaningful features from raw data  
**Model Training**: Train multiple ML algorithms for performance prediction  
**Model Evaluation**: Compare and select the best performing model  
**Deployment**: Create user-friendly interface for predictions  (under development)

## 📁 Project Structure
Student_Performance_analysis/  
│  
├── data/  
│   ├── student_data.csv  
│   └── final_processed_data.csv  
│  
├── model/  
│   ├── decision_tree_model.pkl  
│   ├── random_forest_model.pkl  
│   ├── logistic_regression_model.pkl  
│   ├── svm_model.pkl  
│   ├── target_encoder.pkl  
│   └── feature_encoders.pkl  
│  
├── Data_Preprocessing.py  
├── Train_models.py  
├── compare_models.py  
├── feature_analysis.py  
├── check_target.py  
├── requirements.txt  
└── README.md  

## 🛠️ Technologies Used
- Python 3.8+  
- Pandas  
- NumPy  
- Scikit-learn  
- Joblib  
- Matplotlib  
- Seaborn  
- Django (UI module under development)  

## 📋 Dataset Information
- Total Records: 150+ students  
- Data collected through Google Forms  
- Exported to CSV format for processing  

## 📊 Data Description 
### Input Features -
- **Student ID**: Unique identifier  
- **College Name**: Educational institution  
- **Previous Score**: CGPA/Percentage (converted to percentage)  
- **Attendance**: Class attendance percentage  
- **Study Hours**: Daily study time  
- **Assignment Completion**: Homework submission frequency  
- **Class Participation**: Engagement level  
- **Practical Performance**: Lab work performance  
- **Self Motivation**: Student's motivation level  
- **Online Resources**: Usage of digital learning materials  
- **Extracurricular Activities**: Sports/other activities participation  

### 🎯 Target Variable
Students are categorized into:
- Excellent 
- Average   
- At Risk 

## 🤖 Machine Learning Models Implemented
The following models were trained and evaluated:
- Decision Tree  
- Random Forest  
- Logistic Regression  
- Support Vector Machine (SVM)  

Neural Network experimentation was initiated but is not included in the final implementation.

## 📈 Model Evaluation
Models were evaluated using:
- Accuracy  
- Precision  
- Recall  
- F1-Score  
- Confusion Matrix  
- Cross-validation  

The best performing model was selected based on overall accuracy and generalization performance. Detailed evaluation results are available in the project documentation.

## 🚀 How to Run the Project
1. Install Required Libraries:
   pip install -r requirements.txt  

2. Run Data Preprocessing:
   python Data_Preprocessing.py  

3. Train Models:
   python Train_models.py  

4. Compare Models:
   python compare_models.py  

5. Feature Analysis:
   python feature_analysis.py  

## 🔄 Project Status
⚠️ This project is currently under active development.  
- Machine Learning pipeline is completed.  
- Model comparison is implemented.  
- UI integration using Django is in progress.  
- Dataset may be expanded for improved performance.  
- Documentation will be updated with UI screenshots and final deployment steps.  

## 📌 Key Insights
- Attendance and previous academic performance strongly influence results.  
- Study hours and assignment completion significantly impact performance.  
- Machine learning models can effectively classify student performance categories.  

## 📝 Future Enhancements
- Complete Django-based user interface  
- Deploy project as a web application  
- Increase dataset size  
- Improve feature engineering  
- API-based real-time prediction system  

## 👨‍💻 Developer
Vani Kurapati


Note: This project was developed for academic purposes. All student data used in this project is anonymized and handled ethically.  

Last Updated: february 2026