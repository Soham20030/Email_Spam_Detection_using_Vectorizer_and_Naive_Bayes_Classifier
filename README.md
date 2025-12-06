# Email Spam Detection using Vectorizer and Naive Bayes Classifier

A machine learning project that classifies SMS messages as spam or ham (legitimate) using text vectorization and Multinomial Naive Bayes classification. This project demonstrates a complete ML workflow from data preprocessing to model deployment.

## 📋 Overview

This project implements a spam detection system that achieves **98.39% accuracy** on a dataset of 5,572 SMS messages. The model uses scikit-learn's `CountVectorizer` for text feature extraction and `MultinomialNB` for classification, combined in a streamlined pipeline architecture.

## 🎯 Features

- **Text Preprocessing**: Converts raw text messages into numerical features using bag-of-words representation
- **Pipeline Architecture**: Combines vectorization and classification in a single scikit-learn pipeline
- **Stratified Train-Test Split**: Maintains class distribution across training and testing sets
- **Comprehensive Evaluation**: Includes accuracy, precision, recall, F1-score, and confusion matrix
- **Data Visualization**: Label distribution charts and confusion matrix heatmaps
- **Model Persistence**: Trained model saved using joblib for easy deployment
- **Sample Predictions**: Demonstrates model performance on real-world examples

## 📊 Dataset

- **Total Messages**: 5,572
- **Ham (Legitimate)**: 4,825 messages (86.6%)
- **Spam**: 747 messages (13.4%)
- **Features**: Message text and binary classification labels
- **Train-Test Split**: 4,457 training samples (80%) | 1,115 test samples (20%)

## 🚀 Model Performance

### Overall Metrics
- **Accuracy**: 98.39%
- **Macro Average F1-Score**: 96%

### Per-Class Performance

| Class | Precision | Recall | F1-Score | Support |
|-------|-----------|--------|----------|---------|
| Ham (0) | 0.99 | 0.99 | 0.99 | 966 |
| Spam (1) | 0.96 | 0.91 | 0.94 | 149 |

### Confusion Matrix
```
                Predicted Ham  Predicted Spam
Actual Ham          961             5
Actual Spam          13           136
```

## 🛠️ Technologies

- **Python 3**
- **pandas** - Data manipulation and analysis
- **scikit-learn** - Machine learning pipeline
  - `CountVectorizer` - Text feature extraction
  - `MultinomialNB` - Naive Bayes classifier
  - `Pipeline` - Model pipeline
  - `train_test_split` - Data splitting
  - `accuracy_score`, `classification_report`, `confusion_matrix` - Evaluation metrics
- **matplotlib** - Data visualization
- **seaborn** - Statistical data visualization
- **joblib** - Model serialization

## 📁 Project Structure

```
NN/
├── Email_Spam_Detection_using_Vectorizer_and_Naive_Bayes_Classifier.ipynb
├── spam.csv
└── README.md
```

## 🔄 Workflow

The notebook follows a complete machine learning pipeline:

1. **Data Loading**: Load and explore the SMS spam dataset
2. **Data Preprocessing**: 
   - Clean and prepare the data
   - Encode labels (ham → 0, spam → 1)
   - Visualize label distribution
3. **Train-Test Split**: Split data with stratification (80/20)
4. **Model Creation**: Build a pipeline with CountVectorizer and MultinomialNB
5. **Model Training**: Fit the model on training data
6. **Model Evaluation**: 
   - Calculate accuracy and classification metrics
   - Generate confusion matrix visualization
7. **Sample Predictions**: Test the model on example messages
8. **Model Persistence**: Save the trained model using joblib

## 💻 Usage

### Running the Notebook

1. Ensure you have the required dependencies installed:
```bash
pip install pandas scikit-learn matplotlib seaborn joblib
```

2. Open the Jupyter notebook:
```bash
jupyter notebook Email_Spam_Detection_using_Vectorizer_and_Naive_Bayes_Classifier.ipynb
```

3. Run all cells to execute the complete workflow

### Loading the Saved Model

```python
import joblib

# Load the trained model
model = joblib.load('sms_spam_classifier_naive_bayes.pkl')

# Make predictions
sample_message = "Congratulations! You have won a prize!"
prediction = model.predict([sample_message])
print("Spam" if prediction[0] == 1 else "Ham")
```

## 📈 Results

The model successfully identifies spam messages with high accuracy:
- ✅ Correctly classifies promotional offers and phishing attempts as spam
- ✅ Maintains low false positive rates for legitimate messages
- ✅ Achieves 96% precision and 91% recall for spam detection
- ✅ Only 5 legitimate messages misclassified as spam out of 966

### Example Predictions

| Message | Prediction |
|---------|------------|
| "Congratulations! You have won a $1000 Walmart gift card. Click here to claim now." | Spam ✅ |
| "Hey, are we still on for dinner tonight?" | Ham ✅ |
| "URGENT! Your account has been compromised. Reply with your password to secure it." | Spam ✅ |
| "Can you send me the notes from yesterday's lecture?" | Ham ✅ |

## 🔍 Key Insights

- **CountVectorizer** effectively converts text into numerical features by creating a bag-of-words representation
- **Stop words removal** helps focus on meaningful words
- **Multinomial Naive Bayes** is well-suited for text classification tasks
- **Stratified splitting** ensures balanced class distribution in training and test sets
- The model demonstrates strong performance with minimal false positives

## 📝 Notes

- The model uses English stop words filtering to improve feature quality
- Random state is set to 42 for reproducibility
- The dataset is imbalanced (86.6% ham, 13.4% spam), but the model handles this well
- The saved model file (`sms_spam_classifier_naive_bayes.pkl`) can be used for production deployment

## 📄 License

This project is open source and available for educational purposes.

## 🤝 Contributing

Feel free to fork this project and submit pull requests for any improvements!

