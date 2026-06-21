import base64
import io
import os
from flask import Flask, render_template, request
import matplotlib
# Use 'Agg' backend so matplotlib runs headlessly inside Flask
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

app = Flask(__name__)

# Global variables to hold pipeline data states
ai_model = None
comparison_metrics = {}
pie_chart_base64 = ""
scaler = StandardScaler()
dataset_means = {}

# --- DATA CLEANING & TRAINING PIPELINE ---
def pipeline_load_clean_and_train():
    global ai_model, comparison_metrics, pie_chart_base64, scaler, dataset_means
    
    csv_path = "WineQT.csv"
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Missing required dataset: Please place '{csv_path}' in the project folder.")
        
    df = pd.read_csv(csv_path)
    df = df.drop_duplicates().dropna()
    
    if 'Id' in df.columns:
        df = df.drop(columns=['Id'])
        
    df['quality_label'] = (df['quality'] >= 6).astype(int)
    
    feature_cols = ['fixed acidity', 'volatile acidity', 'residual sugar', 'sulphates', 'alcohol']
    X = df[feature_cols]
    y = df['quality_label']
    
    dataset_means = X.mean().to_dict()
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    rf_model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
    rf_model.fit(X_train_scaled, y_train)
    rf_acc = accuracy_score(y_test, rf_model.predict(X_test_scaled))
    
    lr_model = LogisticRegression(max_iter=1000, random_state=42)
    lr_model.fit(X_train_scaled, y_train)
    lr_acc = accuracy_score(y_test, lr_model.predict(X_test_scaled))
    
    pie_chart_base64 = generate_pie_chart(df)
    
    ai_model = rf_model
    comparison_metrics = {
        'Random Forest Accuracy': f"{rf_acc * 100:.1f}%",
        'Logistic Regression Accuracy': f"{lr_acc * 100:.1f}%"
    }

def generate_pie_chart(df):
    # Slightly taller canvas to handle the title and legend perfectly
    plt.figure(figsize=(7, 5.2))
    
    counts = df['quality_label'].value_counts()
    labels = ['Good Quality (Score >= 6)', 'Bad Quality (Score < 6)']
    colors = ['#2ecc71', '#e74c3c']
    
    # FIX: We remove text labels from the pie slices and only keep percentages inside
    wedges, texts, autotexts = plt.pie(
        counts, 
        autopct='%1.1f%%', 
        startangle=90, 
        colors=colors, 
        textprops={'color': 'white', 'weight': 'bold', 'fontsize': 11}
    )
    
    # Add a clean legend box at the bottom instead of squeezing text inside
    plt.legend(
        wedges, 
        labels, 
        title="Wine Categories", 
        loc="lower center", 
        bbox_to_anchor=(0.5, -0.15), # Places it safely below the pie
        facecolor='#15102a', 
        edgecolor='none', 
        labelcolor='white'
    )
    
    plt.title("Dataset Quality Distribution Breakdown", color="white", fontsize=14, pad=15, weight='bold')
    
    # Give breathing room at the bottom for the new legend layout
    plt.subplots_adjust(bottom=0.2) 
    
    buf = io.BytesIO()
    plt.savefig(buf, format='png', transparent=True, dpi=150)
    buf.seek(0)
    img_b64 = base64.b64encode(buf.getvalue()).decode('utf-8')
    plt.close()
    return img_b64

# --- DYNAMIC BAR CHART GENERATION ---
# --- UPDATE THIS FUNCTION INSIDE YOUR app.py ---
def generate_dynamic_bar_chart(user_inputs):
    features = ['fixed acidity', 'volatile acidity', 'residual sugar', 'sulphates', 'alcohol']
    labels = ['Fixed Acid', 'Volatile Acid', 'Sugar', 'Sulphates', 'Alcohol']
    
    user_vals = [
        float(user_inputs['acidity']),
        float(user_inputs['volatile_acidity']),
        float(user_inputs['sugar']),
        float(user_inputs['sulphates']),
        float(user_inputs['alcohol'])
    ]
    
    avg_vals = [dataset_means[f] for f in features]
    
    x = np.arange(len(features))
    width = 0.3
    
    plt.figure(figsize=(8, 5)) # Slightly taller canvas
    
    plt.bar(x - width/2, user_vals, width, label='Your Input Sample', color='#ff3366')
    plt.bar(x + width/2, avg_vals, width, label='Global Dataset Average', color='#94a3b8')
    
    # Clean spacing for labels so they never get compressed
    plt.xticks(x, labels, color='white', fontsize=11, rotation=0) 
    plt.yticks(color='white')
    plt.title('Your Sample Input Metrics vs Global Dataset Averages', color='white', fontsize=13, pad=15, weight='bold')
    plt.legend(facecolor='#15102a', edgecolor='none', labelcolor='white', fontsize=10)
    
    # CRITICAL FIX: Push the bottom layout up so text fits perfectly
    plt.subplots_adjust(bottom=0.22) 
    
    buf = io.BytesIO()
    plt.savefig(buf, format='png', transparent=True, dpi=150)
    buf.seek(0)
    img_b64 = base64.b64encode(buf.getvalue()).decode('utf-8')
    plt.close()
    return img_b64

pipeline_load_clean_and_train()

# --- RECOMMENDATION ENGINE LOGIC ---
def get_wine_recommendations(prediction, fixed_acidity, volatile_acidity, residual_sugar, sulphates, alcohol):
    recommendations = []
    
    # 1. IF THE WINE IS PREDICTED AS GOOD QUALITY
    if prediction == 1:
        recommendations.append("🌟 Target Premium Profile Matched: The machine learning ensemble confirms that this combination of chemical metrics falls into the top-tier quality cluster.")
        
        if alcohol >= dataset_means['alcohol']:
            recommendations.append(f"🍇 Optimal Fermentation: Your high alcohol level ({alcohol}%) acts as a strong body stabilizer, seamlessly binding the flavor profiles together.")
        
        if volatile_acidity <= dataset_means['volatile acidity']:
            recommendations.append(f"🧪 Excellent Preservation: Low volatile acidity ({volatile_acidity}) guarantees structural purity, proving that acetic spoilage risk is completely minimized.")
            
        if sulphates >= dataset_means['sulphates']:
            recommendations.append(f"🛡️ Antioxidant Shield: Robust sulphate content ({sulphates}) provides an excellent sulfur dioxide (SO2) matrix, perfectly preserving organic compounds over time.")
            
        if fixed_acidity >= dataset_means['fixed acidity']:
            recommendations.append(f"⚖️ Balanced Crispness: A strong fixed acidity profile ({fixed_acidity}) gives the blend a vibrant, refreshing tartness that balances out residual sugars.")

    # 2. IF THE WINE IS PREDICTED AS BAD QUALITY
    else:
        recommendations.append("🛑 Suboptimal Profile Warning: The model detected critical chemical imbalances that lower the vintage evaluation.")
        
        if alcohol < dataset_means['alcohol']:
            recommendations.append(f"🚨 Weak Alcohol Footprint: An alcohol score of {alcohol}% is low. This can leave the wine tasting flat or thin. Consider adjusting initial sugar yields.")
            
        if volatile_acidity > dataset_means['volatile acidity']:
            recommendations.append(f"🚨 High Volatile Acidity Detected: A level of {volatile_acidity} introduces prominent vinegar-like notes. Drastically limit oxygen exposure right away.")
            
        if sulphates < dataset_means['sulphates']:
            recommendations.append(f"🚨 Suboptimal Microbial Defense: Your sulphates value ({sulphates}) is too low to safely inhibit wild yeasts. Review sulfur dioxide treatment adjustments.")
            
        if fixed_acidity < dataset_means['fixed acidity']:
            recommendations.append(f"💡 Flat Tartness Profile: Fixed acidity ({fixed_acidity}) sits under the standard baseline. Consider adding tartaric acid to revive the wine's crisp edge.")

    return recommendations

# --- WEBAPP ROUTES ---
@app.route("/")
def home():
    return render_template("index.html", pie_chart=pie_chart_base64, comparison=comparison_metrics, bar_chart=None)

@app.route("/predict", methods=["POST"])
def predict():
    if request.method == "POST":
        f_acid = float(request.form["acidity"])
        v_acid = float(request.form["volatile_acidity"])
        sugar = float(request.form["sugar"])
        sulphates = float(request.form["sulphates"])
        alcohol = float(request.form["alcohol"])

        raw_features = np.array([[f_acid, v_acid, sugar, sulphates, alcohol]])
        scaled_features = scaler.transform(raw_features)
        
        prediction = ai_model.predict(scaled_features)[0]
        probabilities = ai_model.predict_proba(scaled_features)[0]
        confidence_score = f"{probabilities[prediction] * 100:.1f}%"

        if prediction == 1:
            result_text = "Good Quality Wine! 🍷"
            status = "success"
        else:
            result_text = "Bad Quality Wine. 🛑"
            status = "alert"

        # Correctly passing prediction integer value to trigger premium/suboptimal output states
        recommendations = get_wine_recommendations(int(prediction), f_acid, v_acid, sugar, sulphates, alcohol)
        user_bar_chart = generate_dynamic_bar_chart(request.form)

        return render_template(
            "index.html",
            prediction_text=result_text,
            status=status,
            confidence=confidence_score,
            recommendations=recommendations,
            pie_chart=pie_chart_base64,
            comparison=comparison_metrics,
            bar_chart=user_bar_chart,
            inputs=request.form
        )

if __name__ == "__main__":
    app.run(debug=True)