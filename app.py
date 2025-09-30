import io
import base64
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-GUI backend
import matplotlib.pyplot as plt
import seaborn as sns
from mpl_toolkits.mplot3d import Axes3D
from flask import Flask, render_template, request
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report

app = Flask(__name__)

# Load and prepare data
df = pd.read_csv("AirIndia.csv")
df = df.dropna(axis=1, how="all")   
df.columns = df.columns.str.strip().str.upper()   
print("CSV Columns:", df.columns.tolist())  

df_encoded = df.copy()
label_encoders = {}

for col in df_encoded.select_dtypes(include=['object']).columns:
    if col != "OUTCOME":  # skip OUTCOME for now
        le = LabelEncoder()
        df_encoded[col] = le.fit_transform(df_encoded[col].astype(str))
        label_encoders[col] = le

le_outcome = LabelEncoder()
df_encoded["OUTCOME"] = le_outcome.fit_transform(df["OUTCOME"].astype(str))

# Training model
X = df_encoded.drop("OUTCOME", axis=1)
y = df_encoded["OUTCOME"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
report = classification_report(y_test, y_pred)

def plot_to_base64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", facecolor='#0a0e1a', edgecolor='none')
    buf.seek(0)
    img_base64 = base64.b64encode(buf.read()).decode("utf-8")
    plt.close(fig)
    return img_base64

@app.route("/")
def index():
    return render_template('index.html', accuracy=accuracy)

@app.route("/visuals")
def visuals():
    plots = {}
    
    # Set style for all plots
    plt.style.use('dark_background')
    sns.set_palette("husl")
    
    # Get numeric and categorical columns
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
    
    # Remove 'OUTCOME' from lists for plotting
    if 'OUTCOME' in numeric_cols:
        numeric_cols.remove('OUTCOME')
    if 'OUTCOME' in categorical_cols:
        categorical_cols.remove('OUTCOME')

    # Plot 1: First numeric column histogram (if exists)
    if len(numeric_cols) > 0:
        fig, ax = plt.subplots(figsize=(10, 6))
        fig.patch.set_facecolor('#0a0e1a')
        ax.set_facecolor('#0d1218')
        sns.histplot(df[numeric_cols[0]], kde=True, bins=20, ax=ax, color='#4da3ff')
        ax.set_title(f"{numeric_cols[0]} Distribution", fontsize=16, color='#e8f0fe')
        ax.set_xlabel(numeric_cols[0], color='#c5d9f5')
        ax.set_ylabel("Frequency", color='#c5d9f5')
        ax.grid(alpha=0.2)
        plots[f"{numeric_cols[0]} Histogram"] = plot_to_base64(fig)

    # Plot 2: Scatterplot of first two numeric columns (if they exist)
    if len(numeric_cols) >= 2:
        fig, ax = plt.subplots(figsize=(10, 6))
        fig.patch.set_facecolor('#0a0e1a')
        ax.set_facecolor('#0d1218')
        sns.scatterplot(data=df, x=numeric_cols[0], y=numeric_cols[1], hue="OUTCOME", ax=ax, s=100, alpha=0.7)
        ax.set_title(f"{numeric_cols[0]} vs {numeric_cols[1]} by OUTCOME", fontsize=16, color='#e8f0fe')
        ax.set_xlabel(numeric_cols[0], color='#c5d9f5')
        ax.set_ylabel(numeric_cols[1], color='#c5d9f5')
        ax.legend(facecolor='#0d1218', edgecolor='#4da3ff')
        ax.grid(alpha=0.2)
        plots["Scatterplot"] = plot_to_base64(fig)

    # Plot 3: 3D Scatterplot of first three numeric columns (if they exist)
    if len(numeric_cols) >= 3:
        fig = plt.figure(figsize=(12, 8))
        fig.patch.set_facecolor('#0a0e1a')
        ax = fig.add_subplot(111, projection="3d")
        ax.set_facecolor('#0d1218')
        outcome_codes = df["OUTCOME"].astype("category").cat.codes
        scatter = ax.scatter(df[numeric_cols[0]], df[numeric_cols[1]], df[numeric_cols[2]], 
                            c=outcome_codes, cmap="coolwarm", s=50, alpha=0.7)
        ax.set_xlabel(numeric_cols[0], color='#c5d9f5')
        ax.set_ylabel(numeric_cols[1], color='#c5d9f5')
        ax.set_zlabel(numeric_cols[2], color='#c5d9f5')
        ax.set_title(f"3D Scatter: {numeric_cols[0]} vs {numeric_cols[1]} vs {numeric_cols[2]}", 
                    fontsize=16, color='#e8f0fe')
        ax.tick_params(colors='#c5d9f5')
        plots["3D Scatterplot"] = plot_to_base64(fig)

    # Plot 4: Correlation Heatmap
    if len(numeric_cols) > 0:
        fig, ax = plt.subplots(figsize=(10, 8))
        fig.patch.set_facecolor('#0a0e1a')
        ax.set_facecolor('#0d1218')
        corr = df_encoded.corr()
        sns.heatmap(corr, cmap="coolwarm", annot=True, ax=ax, cbar_kws={'label': 'Correlation'}, 
                   fmt='.2f', square=True)
        ax.set_title("Correlation Heatmap", fontsize=16, color='#e8f0fe')
        plots["Heatmap"] = plot_to_base64(fig)

    # Plot 5+: Pie charts for categorical columns
    colors = ['#4da3ff', '#ff6b9d', '#4dffb8', '#ffd84d', '#ff8c42', '#9d4dff', '#4dffff', '#ff4d9d']
    
    for cat_col in categorical_cols[:5]:  # Limit to first 5 categorical columns
        if cat_col in df.columns:
            fig, ax = plt.subplots(figsize=(8, 8))
            fig.patch.set_facecolor('#0a0e1a')
            value_counts = df[cat_col].value_counts()
            
            # Only plot if there are values
            if len(value_counts) > 0:
                value_counts.plot.pie(
                    autopct="%1.1f%%", 
                    ax=ax, 
                    colors=colors[:len(value_counts)],
                    textprops={'color': '#e8f0fe', 'fontsize': 11}
                )
                ax.set_ylabel("")
                ax.set_title(f"{cat_col} Distribution", fontsize=16, color='#e8f0fe')
                plots[f"{cat_col} Pie"] = plot_to_base64(fig)

    # Count plot for OUTCOME
    fig, ax = plt.subplots(figsize=(10, 6))
    fig.patch.set_facecolor('#0a0e1a')
    ax.set_facecolor('#0d1218')
    outcome_counts = df["OUTCOME"].value_counts()
    ax.bar(outcome_counts.index, outcome_counts.values, color='#4da3ff', alpha=0.8)
    ax.set_title("OUTCOME Distribution", fontsize=16, color='#e8f0fe')
    ax.set_xlabel("OUTCOME", color='#c5d9f5')
    ax.set_ylabel("Count", color='#c5d9f5')
    ax.grid(alpha=0.2, axis='y')
    plt.xticks(rotation=45, ha='right', color='#c5d9f5')
    plt.tight_layout()
    plots["OUTCOME Distribution"] = plot_to_base64(fig)

    return render_template('visuals.html', plots=plots)

@app.route("/predict", methods=["GET", "POST"])
def predict():
    if request.method == "POST":
        user_input = {}
        for col in X.columns:
            val = request.form.get(col, 0)
            if col in label_encoders:
                try:
                    val = label_encoders[col].transform([val])[0]
                except:
                    val = 0  # Default value if transform fails
            else:
                try:
                    val = float(val)
                except:
                    val = 0.0
            user_input[col] = val

        input_df = pd.DataFrame([user_input])
        pred = model.predict(input_df)[0]
        pred_label = le_outcome.inverse_transform([pred])[0]
        
        return render_template('predict.html', 
                             columns=X.columns, 
                             label_encoders=label_encoders,
                             prediction=pred_label,
                             accuracy=accuracy,
                             report=report)

    return render_template('predict.html', 
                         columns=X.columns, 
                         label_encoders=label_encoders,
                         prediction=None,
                         accuracy=accuracy,
                         report=report)

if __name__ == "__main__":
    app.run(debug=True)
