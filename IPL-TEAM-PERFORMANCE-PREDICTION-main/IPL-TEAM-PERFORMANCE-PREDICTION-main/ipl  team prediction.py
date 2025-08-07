import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Load the dataset
matches = pd.read_csv('matches.csv')

# --- Data Cleaning ---
matches = matches.dropna(subset=['winner', 'team1', 'team2', 'venue', 'toss_winner', 'toss_decision', 'season'])
matches = matches[matches['result'].str.lower() != 'no result']

# Standardize older team names
team_map = {
    'Delhi Daredevils': 'Delhi Capitals',
    'Deccan Chargers': 'Sunrisers Hyderabad',
    'Rising Pune Supergiant': 'Rising Pune Supergiants'
}
for col in ['team1', 'team2', 'toss_winner', 'winner']:
    matches[col] = matches[col].replace(team_map)

# --- Feature Engineering ---
for col in ['team1', 'team2', 'venue', 'toss_winner', 'toss_decision']:
    matches[col] = matches[col].astype('category')

X = pd.get_dummies(matches[['team1', 'team2', 'venue', 'toss_winner', 'toss_decision']])
y = matches['winner'].astype('category').cat.codes
winner_mapping = dict(enumerate(matches['winner'].astype('category').cat.categories))

# --- Train/Test Split ---
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# --- Model Training ---
model = RandomForestClassifier(n_estimators=120, random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# --- Evaluation ---
print("🔍 Accuracy:", accuracy_score(y_test, y_pred))
print("\n📋 Classification Report:\n", classification_report(y_test, y_pred, target_names=winner_mapping.values()))

# --- Visualizations ---
# 1. Confusion Matrix
plt.figure(figsize=(12,8))
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, xticklabels=winner_mapping.values(), yticklabels=winner_mapping.values(), cmap='Blues', fmt='g')
plt.title('Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.tight_layout()
plt.show()

# 2. Total Wins
plt.figure(figsize=(12,5))
matches['winner'].value_counts().plot(kind='bar', color='skyblue')
plt.title('Total Wins by Team')
plt.ylabel('Wins')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# 3. Toss Decision Impact
plt.figure(figsize=(8,5))
sns.countplot(x='toss_decision', hue='winner', data=matches)
plt.title('Toss Decision vs Winner')
plt.xticks(rotation=0)
plt.legend(title='Winner', bbox_to_anchor=(1.05, 1), loc='upper left')
plt.tight_layout()
plt.show()

# 4. Matches Per Season
plt.figure(figsize=(10,5))
matches['season'].value_counts().sort_index().plot(kind='bar', color='green')
plt.title('Matches Played Per Season')
plt.ylabel('Match Count')
plt.tight_layout()
plt.show()

# --- Sample Prediction ---
sample_match = {
    'team1': 'Mumbai Indians',
    'team2': 'Chennai Super Kings',
    'venue': 'Wankhede Stadium',
    'toss_winner': 'Chennai Super Kings',
    'toss_decision': 'bat'
}
sample_df = pd.DataFrame([sample_match])
sample_encoded = pd.get_dummies(sample_df)
sample_encoded = sample_encoded.reindex(columns=X.columns, fill_value=0)

predicted_winner = model.predict(sample_encoded)[0]
print(f"\n🏏 Sample Match Prediction: Likely Winner – {winner_mapping[predicted_winner]}")
