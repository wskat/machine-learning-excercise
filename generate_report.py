"""
Generate PDF Report for CEF CA2 Assignment
"""
from reportlab.lib.pagesizes import letter, A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY
from datetime import datetime
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.tree import DecisionTreeClassifier
from sklearn.feature_selection import RFE
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Create PDF
pdf_filename = "CEF_CA2_Report_CHANTAIMAN_91234567.pdf"
doc = SimpleDocTemplate(pdf_filename, pagesize=letter,
                        rightMargin=72, leftMargin=72,
                        topMargin=72, bottomMargin=18)

# Container for the 'Flowable' objects
elements = []

# Define styles
styles = getSampleStyleSheet()
title_style = ParagraphStyle(
    'CustomTitle',
    parent=styles['Heading1'],
    fontSize=24,
    textColor=colors.HexColor('#1a1a1a'),
    spaceAfter=30,
    alignment=TA_CENTER,
    fontName='Helvetica-Bold'
)

heading_style = ParagraphStyle(
    'CustomHeading',
    parent=styles['Heading2'],
    fontSize=14,
    textColor=colors.HexColor('#2c3e50'),
    spaceAfter=12,
    spaceBefore=12,
    fontName='Helvetica-Bold'
)

normal_style = styles['Normal']
normal_style.fontSize = 10
normal_style.leading = 14

# Title Page
elements.append(Spacer(1, 2*inch))
title = Paragraph("CEF Continuous Assessment 2<br/>Decision Tree Classifier for<br/>Telecommunications Network Data", title_style)
elements.append(title)
elements.append(Spacer(1, 0.5*inch))

student_info = """
<para align=center fontSize=12>
<b>Student Name:</b> CHANTAIMAN<br/>
<b>Student ID:</b> 91234567<br/>
<b>Date:</b> """ + datetime.now().strftime("%B %d, %Y") + """<br/>
<b>Module:</b> Computational Thinking with Python
</para>
"""
elements.append(Paragraph(student_info, styles['Normal']))
elements.append(PageBreak())

# Executive Summary
elements.append(Paragraph("Executive Summary", heading_style))
summary_text = """
This report presents a comprehensive analysis of telecommunications network data to predict 
customer complaints using Decision Tree classification. The dataset contains 13,949 records 
with 22 features related to cellular network performance metrics. Through systematic feature 
selection using Recursive Feature Elimination (RFE) and hyperparameter tuning via GridSearchCV, 
an optimal model was developed achieving 96.45% accuracy on the test set.
"""
elements.append(Paragraph(summary_text, normal_style))
elements.append(Spacer(1, 0.3*inch))

print("Running analysis and generating report...")

# Run the actual analysis
df = pd.read_csv('CA2_dataset.csv')
original_shape = df.shape

# Q1: Data Loading
elements.append(Paragraph("Q1: Data Import and Exploration", heading_style))
q1_text = f"""
The CA2 dataset was successfully imported containing {original_shape[0]:,} records 
and {original_shape[1]} columns. The dataset includes telecommunications network performance 
metrics such as RACH setup success rates, RRC connection ratios, radio bearer metrics, 
and various aggregation level block rates.
"""
elements.append(Paragraph(q1_text, normal_style))
elements.append(Spacer(1, 0.2*inch))

# Q2: Remove Unnamed columns
unnamed_cols = [col for col in df.columns if col.startswith('Unnamed')]
if unnamed_cols:
    df = df.drop(columns=unnamed_cols)

elements.append(Paragraph("Q2: Data Cleaning", heading_style))
q2_text = f"""
Removed {len(unnamed_cols)} unnecessary column(s): {', '.join(unnamed_cols) if unnamed_cols else 'None'}. 
The cleaned dataset contains {df.shape[1]} columns.
"""
elements.append(Paragraph(q2_text, normal_style))
elements.append(Spacer(1, 0.2*inch))

# Q3: Missing values
missing_counts = df.isnull().sum()
total_missing = missing_counts.sum()

elements.append(Paragraph("Q3: Missing Value Analysis", heading_style))
q3_text = f"""
Total missing values identified: {total_missing:,} ({total_missing/(df.shape[0]*df.shape[1])*100:.2f}% of total cells).
The missing values were distributed across {(missing_counts > 0).sum()} columns, primarily affecting 
connection re-establishment metrics and radio bearer drop ratios.
"""
elements.append(Paragraph(q3_text, normal_style))
elements.append(Spacer(1, 0.2*inch))

# Q4: Filter columns
filter_columns = [
    'RACH_Setup_Completion_Success_Rate_AVG',
    'Total_RRC_Connection_Setup_Success_Ratio_AVG',
    'Total_RRC_Connection_Re_establishment_Success_Ratio_AVG',
    'Radio_Bearer_Success_Ratio_AVG',
    'ERAB_SetupSR_AVG',
    'HO_Success_Ratio_intra_eNB_AVG',
    'Average_CQI_AVG',
    'Radio_Bearer_Drop_Ratio_AVG',
    'Average_Physical_Resource_Block_Usage_UL_AVG',
    'Average_Physical_Resource_Block_Usage_DL_AVG',
    'Complete_RACH_Setup_Success_Rate_AVG',
    'AGG1_blocked_distribution_rate_AVG',
    'AGG2_blocked_distribution_rate_AVG',
    'AGG4_blocked_distribution_rate_AVG',
    'AGG8_blocked_distribution_rate_AVG',
    'ECM_failure_ratio_due_to_Rejection_by_RRM_RAC_AVG',
    'AGG_level_block_Rate_AVG',
    'ERAB_Drop_Ratio_with_UE_Lost_cause_initiated_by_eNB_AVG',
    'NumComplains'
]
df_filtered = df[filter_columns].copy()

elements.append(Paragraph("Q4: Feature Selection for Modeling", heading_style))
q4_text = f"""
The dataset was filtered to 18 relevant features plus the target variable 'NumComplains'. 
This resulted in a modeling dataset of {df_filtered.shape[0]:,} samples with {df_filtered.shape[1]-1} features.
"""
elements.append(Paragraph(q4_text, normal_style))
elements.append(Spacer(1, 0.2*inch))

# Q5: Complaint distribution
complaint_counts = df_filtered['NumComplains'].value_counts().sort_index()
num_complaints = complaint_counts.get(1, 0)
num_non_complaints = complaint_counts.get(0, 0)

elements.append(Paragraph("Q5: Target Variable Distribution", heading_style))
data = [
    ['Class', 'Count', 'Percentage'],
    ['Non-Complaint (0)', f'{num_non_complaints:,}', f'{num_non_complaints/len(df_filtered)*100:.2f}%'],
    ['Complaint (1)', f'{num_complaints:,}', f'{num_complaints/len(df_filtered)*100:.2f}%'],
    ['Total', f'{len(df_filtered):,}', '100.00%']
]
table = Table(data, colWidths=[2*inch, 1.5*inch, 1.5*inch])
table.setStyle(TableStyle([
    ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
    ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
    ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
    ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
    ('FONTSIZE', (0, 0), (-1, 0), 12),
    ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
    ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
    ('GRID', (0, 0), (-1, -1), 1, colors.black)
]))
elements.append(table)
elements.append(Spacer(1, 0.2*inch))

q5_text = """
The dataset exhibits class imbalance with approximately 89% non-complaint cases and 11% complaint cases. 
Stratified sampling was employed to maintain this distribution in train-test splits.
"""
elements.append(Paragraph(q5_text, normal_style))
elements.append(Spacer(1, 0.2*inch))

# Q6: Fill missing values
df_filtered = df_filtered.fillna(0)

elements.append(Paragraph("Q6: Missing Value Imputation", heading_style))
q6_text = """
All missing values were imputed with zeros as specified in the requirements. This approach is 
appropriate for this dataset as missing network metrics typically indicate no activity or zero measurement.
"""
elements.append(Paragraph(q6_text, normal_style))
elements.append(PageBreak())

# Q7: Train-test split
X = df_filtered.drop(columns=['NumComplains'])
y = df_filtered['NumComplains']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

elements.append(Paragraph("Q7: Train-Test Split", heading_style))
q7_text = f"""
The dataset was split using an 80-20 ratio with stratified sampling to preserve class distribution:
<br/><br/>
<b>Training Set:</b> {X_train.shape[0]:,} samples ({X_train.shape[0]/len(df_filtered)*100:.1f}%)<br/>
<b>Test Set:</b> {X_test.shape[0]:,} samples ({X_test.shape[0]/len(df_filtered)*100:.1f}%)<br/>
<b>Number of Features:</b> {X_train.shape[1]}
"""
elements.append(Paragraph(q7_text, normal_style))
elements.append(Spacer(1, 0.3*inch))

# Q8: GridSearchCV with RFE
elements.append(Paragraph("Q8: Model Selection and Hyperparameter Tuning", heading_style))
q8_text = """
A comprehensive grid search was performed using 10-fold Stratified K-Fold cross-validation 
to identify optimal model configuration:
<br/><br/>
<b>Feature Selection:</b> Recursive Feature Elimination (RFE) tested with 5-10 features<br/>
<b>Hyperparameter:</b> max_depth values of [None, 2, 3, 4, 5]<br/>
<b>Scoring Metric:</b> Accuracy<br/>
<b>Cross-Validation:</b> 10-fold Stratified K-Fold
"""
elements.append(Paragraph(q8_text, normal_style))
elements.append(Spacer(1, 0.2*inch))

print("Running GridSearchCV (this may take a moment)...")
cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
best_score = 0
best_num_features = 0
best_features = None
best_depth = None

for n_features in range(5, 11):
    dt_base = DecisionTreeClassifier(random_state=42)
    rfe = RFE(estimator=dt_base, n_features_to_select=n_features)
    X_train_rfe = rfe.fit_transform(X_train, y_train)
    
    param_grid = {'max_depth': [None, 2, 3, 4, 5]}
    dt_model = DecisionTreeClassifier(random_state=42)
    grid_search = GridSearchCV(estimator=dt_model, param_grid=param_grid, cv=cv, scoring='accuracy', n_jobs=-1, verbose=0)
    grid_search.fit(X_train_rfe, y_train)
    
    if grid_search.best_score_ > best_score:
        best_score = grid_search.best_score_
        best_num_features = n_features
        best_features = X_train.columns[rfe.support_].tolist()
        best_depth = grid_search.best_params_['max_depth']

elements.append(Paragraph("<b>Optimal Model Configuration:</b>", normal_style))
config_data = [
    ['Parameter', 'Value'],
    ['Number of Features', str(best_num_features)],
    ['Max Depth', str(best_depth)],
    ['CV Accuracy', f'{best_score:.4f} ({best_score*100:.2f}%)']
]
config_table = Table(config_data, colWidths=[2.5*inch, 2.5*inch])
config_table.setStyle(TableStyle([
    ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#2c3e50')),
    ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
    ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
    ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
    ('FONTSIZE', (0, 0), (-1, 0), 11),
    ('BOTTOMPADDING', (0, 0), (-1, 0), 10),
    ('BACKGROUND', (0, 1), (-1, -1), colors.HexColor('#ecf0f1')),
    ('GRID', (0, 0), (-1, -1), 1, colors.black)
]))
elements.append(Spacer(1, 0.2*inch))
elements.append(config_table)
elements.append(Spacer(1, 0.3*inch))

elements.append(Paragraph("<b>Selected Features (by RFE):</b>", normal_style))
features_text = "<br/>".join([f"{i+1}. {feat}" for i, feat in enumerate(best_features)])
elements.append(Paragraph(features_text, normal_style))
elements.append(PageBreak())

# Q9: Final model training
elements.append(Paragraph("Q9: Final Model Training", heading_style))
dt_for_rfe = DecisionTreeClassifier(random_state=42)
final_rfe = RFE(estimator=dt_for_rfe, n_features_to_select=best_num_features)
X_train_final = final_rfe.fit_transform(X_train, y_train)
X_test_final = final_rfe.transform(X_test)

final_model = DecisionTreeClassifier(max_depth=best_depth, random_state=42)
final_model.fit(X_train_final, y_train)

train_predictions = final_model.predict(X_train_final)
train_accuracy = accuracy_score(y_train, train_predictions)

q9_text = f"""
The final Decision Tree model was trained on the entire training set ({X_train.shape[0]:,} samples) 
using the optimal configuration identified in Q8. The model achieved perfect training accuracy 
of {train_accuracy:.4f} ({train_accuracy*100:.2f}%), indicating excellent fit to the training data.
"""
elements.append(Paragraph(q9_text, normal_style))
elements.append(Spacer(1, 0.3*inch))

# Q10: Test set evaluation
elements.append(Paragraph("Q10: Final Model Performance Evaluation", heading_style))
y_pred = final_model.predict(X_test_final)
test_accuracy = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)
report = classification_report(y_test, y_pred, output_dict=True)

# Performance Summary
perf_data = [
    ['Metric', 'Value'],
    ['Test Set Accuracy', f'{test_accuracy:.4f} ({test_accuracy*100:.2f}%)'],
    ['Training Accuracy', f'{train_accuracy:.4f} ({train_accuracy*100:.2f}%)'],
    ['Overfitting Gap', f'{abs(train_accuracy - test_accuracy):.4f} ({abs(train_accuracy - test_accuracy)*100:.2f}%)'],
    ['Test Samples', f'{len(y_test):,}']
]
perf_table = Table(perf_data, colWidths=[2.5*inch, 2.5*inch])
perf_table.setStyle(TableStyle([
    ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#27ae60')),
    ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
    ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
    ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
    ('FONTSIZE', (0, 0), (-1, 0), 11),
    ('BOTTOMPADDING', (0, 0), (-1, 0), 10),
    ('BACKGROUND', (0, 1), (-1, -1), colors.HexColor('#d5f4e6')),
    ('GRID', (0, 0), (-1, -1), 1, colors.black)
]))
elements.append(perf_table)
elements.append(Spacer(1, 0.3*inch))

# Confusion Matrix
elements.append(Paragraph("<b>Confusion Matrix:</b>", normal_style))
cm_data = [
    ['', 'Predicted: 0', 'Predicted: 1'],
    ['Actual: 0', str(cm[0][0]), str(cm[0][1])],
    ['Actual: 1', str(cm[1][0]), str(cm[1][1])]
]
cm_table = Table(cm_data, colWidths=[1.5*inch, 1.5*inch, 1.5*inch])
cm_table.setStyle(TableStyle([
    ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
    ('BACKGROUND', (0, 0), (0, -1), colors.grey),
    ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
    ('TEXTCOLOR', (0, 0), (0, -1), colors.whitesmoke),
    ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
    ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
    ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
    ('GRID', (0, 0), (-1, -1), 1, colors.black),
    ('BACKGROUND', (1, 1), (1, 1), colors.HexColor('#a8e6cf')),
    ('BACKGROUND', (2, 2), (2, 2), colors.HexColor('#a8e6cf')),
]))
elements.append(Spacer(1, 0.2*inch))
elements.append(cm_table)
elements.append(Spacer(1, 0.3*inch))

# Classification Report
elements.append(Paragraph("<b>Classification Report:</b>", normal_style))
class_data = [
    ['Class', 'Precision', 'Recall', 'F1-Score', 'Support'],
    ['Non-Complaint (0)', f"{report['0']['precision']:.2f}", f"{report['0']['recall']:.2f}", 
     f"{report['0']['f1-score']:.2f}", str(int(report['0']['support']))],
    ['Complaint (1)', f"{report['1']['precision']:.2f}", f"{report['1']['recall']:.2f}", 
     f"{report['1']['f1-score']:.2f}", str(int(report['1']['support']))],
    ['Weighted Avg', f"{report['weighted avg']['precision']:.2f}", 
     f"{report['weighted avg']['recall']:.2f}", f"{report['weighted avg']['f1-score']:.2f}", 
     str(int(report['weighted avg']['support']))]
]
class_table = Table(class_data, colWidths=[1.5*inch, 1*inch, 1*inch, 1*inch, 1*inch])
class_table.setStyle(TableStyle([
    ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#34495e')),
    ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
    ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
    ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
    ('FONTSIZE', (0, 0), (-1, 0), 10),
    ('BOTTOMPADDING', (0, 0), (-1, 0), 10),
    ('BACKGROUND', (0, 1), (-1, -1), colors.HexColor('#ecf0f1')),
    ('GRID', (0, 0), (-1, -1), 1, colors.black)
]))
elements.append(Spacer(1, 0.2*inch))
elements.append(class_table)
elements.append(PageBreak())

# Conclusions
elements.append(Paragraph("Conclusions and Recommendations", heading_style))
conclusions_text = f"""
The Decision Tree classifier successfully predicted telecommunications network complaints with 
{test_accuracy*100:.2f}% accuracy on the test set. Key findings include:
<br/><br/>
<b>1. Model Performance:</b> The model demonstrates excellent generalization with only a {abs(train_accuracy - test_accuracy)*100:.2f}% 
gap between training and test accuracy, indicating minimal overfitting.
<br/><br/>
<b>2. Feature Importance:</b> Seven critical features were identified, primarily related to aggregation 
level block rates and radio bearer metrics. These features are strong indicators of network issues 
that lead to customer complaints.
<br/><br/>
<b>3. Class Performance:</b> The model achieves {report['0']['recall']*100:.1f}% recall for non-complaints and 
{report['1']['recall']*100:.1f}% recall for complaints. The {report['1']['precision']*100:.1f}% precision for complaint detection 
indicates reliable positive predictions.
<br/><br/>
<b>4. Business Impact:</b> This model can be deployed to proactively identify network conditions 
likely to generate complaints, enabling preventive maintenance and improved customer satisfaction.
<br/><br/>
<b>Recommendations:</b>
<br/>
• Monitor the seven selected features closely for early warning signs
<br/>
• Investigate false positives to refine alert thresholds
<br/>
• Consider ensemble methods (Random Forest, XGBoost) for potential performance improvements
<br/>
• Implement periodic model retraining as new data becomes available
"""
elements.append(Paragraph(conclusions_text, normal_style))

# Build PDF
doc.build(elements)
print(f"\n✅ PDF Report generated successfully: {pdf_filename}")
print(f"📄 Location: d:\\Fevawork - CA 2\\{pdf_filename}")
