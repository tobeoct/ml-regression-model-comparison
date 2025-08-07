import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# Problem Definition: Software Engineer Performance Prediction
# Dataset: Synthetic dataset predicting engineer performance scores
# Features: Code commits, code reviews, meeting attendance, project complexity, etc.
# Target: Performance score (0-100 scale)

print("=" * 60)
print("MODEL COMPARISON FOR REGRESSION")
print("=" * 60)
print("\nPROBLEM DEFINITION:")
print("Predicting software engineer performance scores based on work metrics")
print("Dataset: Engineering performance dataset (500 samples, 10 features)")
print("Target: Performance score (0-100 scale) for quarterly review")

# Generate synthetic engineering performance dataset
np.random.seed(42)
n_samples = 500

# Feature generation with realistic engineering metrics
data = {
    'code_commits_per_week': np.random.normal(15, 5, n_samples),  # commits per week
    'code_reviews_completed': np.random.normal(8, 3, n_samples),  # reviews per week
    'meeting_attendance_pct': np.random.normal(85, 15, n_samples),  # % attendance
    'project_complexity': np.random.uniform(1, 10, n_samples),  # complexity score
    'bugs_fixed_per_week': np.random.normal(3, 2, n_samples),  # bugs resolved
    'documentation_score': np.random.normal(7, 2, n_samples),  # docs quality (1-10)
    'team_collaboration_score': np.random.normal(8, 1.5, n_samples),  # teamwork (1-10)
    'learning_hours_per_week': np.random.normal(2, 1, n_samples),  # professional development
    'mentoring_sessions': np.random.normal(1, 0.8, n_samples),  # mentoring others
    'years_experience': np.random.normal(4, 2, n_samples)  # years of experience
}

# Ensure realistic ranges
data['code_commits_per_week'] = np.clip(data['code_commits_per_week'], 0, 40)
data['code_reviews_completed'] = np.clip(data['code_reviews_completed'], 0, 20)
data['meeting_attendance_pct'] = np.clip(data['meeting_attendance_pct'], 30, 100)
data['bugs_fixed_per_week'] = np.clip(data['bugs_fixed_per_week'], 0, 10)
data['documentation_score'] = np.clip(data['documentation_score'], 1, 10)
data['team_collaboration_score'] = np.clip(data['team_collaboration_score'], 1, 10)
data['learning_hours_per_week'] = np.clip(data['learning_hours_per_week'], 0, 8)
data['mentoring_sessions'] = np.clip(data['mentoring_sessions'], 0, 5)
data['years_experience'] = np.clip(data['years_experience'], 0, 15)

# Create DataFrame
df = pd.DataFrame(data)

# Generate realistic performance score with moderate relationships
# Normalize features first for better scaling
normalized_commits = (df['code_commits_per_week'] - df['code_commits_per_week'].mean()) / df['code_commits_per_week'].std()
normalized_reviews = (df['code_reviews_completed'] - df['code_reviews_completed'].mean()) / df['code_reviews_completed'].std()
normalized_attendance = (df['meeting_attendance_pct'] - df['meeting_attendance_pct'].mean()) / df['meeting_attendance_pct'].std()
normalized_complexity = (df['project_complexity'] - df['project_complexity'].mean()) / df['project_complexity'].std()
normalized_bugs = (df['bugs_fixed_per_week'] - df['bugs_fixed_per_week'].mean()) / df['bugs_fixed_per_week'].std()
normalized_docs = (df['documentation_score'] - df['documentation_score'].mean()) / df['documentation_score'].std()
normalized_team = (df['team_collaboration_score'] - df['team_collaboration_score'].mean()) / df['team_collaboration_score'].std()
normalized_learning = (df['learning_hours_per_week'] - df['learning_hours_per_week'].mean()) / df['learning_hours_per_week'].std()
normalized_mentoring = (df['mentoring_sessions'] - df['mentoring_sessions'].mean()) / df['mentoring_sessions'].std()
normalized_experience = (df['years_experience'] - df['years_experience'].mean()) / df['years_experience'].std()

performance_score = (
    60 +  # baseline score
    8 * normalized_commits +  # commits impact
    6 * normalized_reviews +  # reviews impact  
    4 * normalized_attendance +  # attendance impact
    5 * normalized_complexity +  # complexity impact
    7 * normalized_bugs +  # bug fixing impact
    6 * normalized_docs +  # documentation impact
    8 * normalized_team +  # teamwork impact
    4 * normalized_learning +  # learning impact
    3 * normalized_mentoring +  # mentoring impact
    5 * normalized_experience +  # experience impact
    np.random.normal(0, 8, n_samples)  # realistic noise
)

# Ensure realistic 0-100 range
performance_score = np.clip(performance_score, 20, 95)  # More realistic range
df['performance_score'] = performance_score

# Prepare features and target
feature_names = list(df.columns[:-1])
X = df[feature_names].values
y = df['performance_score'].values

print(f"\nDATASET OVERVIEW:")
print(f"Features: {X.shape[1]}")
print(f"Samples: {X.shape[0]}")
print(f"Target range: {y.min():.2f} to {y.max():.2f}")
print(f"Feature names: {feature_names}")

# Show feature statistics
print(f"\nFEATURE STATISTICS:")
for i, feature in enumerate(feature_names):
    print(f"{feature}: mean={X[:, i].mean():.2f}, std={X[:, i].std():.2f}")

print(f"\nPERFORMANCE SCORE STATISTICS:")
print(f"Mean: {y.mean():.2f}")
print(f"Std: {y.std():.2f}")
print(f"Median: {np.median(y):.2f}")

# Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"\nTRAINING SET: {X_train.shape[0]} samples")
print(f"TEST SET: {X_test.shape[0]} samples")

# Initialize results storage
results = {}

# 1. LINEAR REGRESSION
print("\n" + "="*60)
print("1. LINEAR REGRESSION MODEL")
print("="*60)

lr_model = LinearRegression()
lr_model.fit(X_train, y_train)
lr_pred = lr_model.predict(X_test)

lr_rmse = np.sqrt(mean_squared_error(y_test, lr_pred))
lr_r2 = r2_score(y_test, lr_pred)
lr_mae = mean_absolute_error(y_test, lr_pred)

results['Linear Regression'] = {
    'RMSE': lr_rmse,
    'R²': lr_r2,
    'MAE': lr_mae
}

print(f"Linear Regression Results:")
print(f"RMSE: {lr_rmse:.4f}")
print(f"R²: {lr_r2:.4f}")
print(f"MAE: {lr_mae:.4f}")

# 2. XGBOOST MODEL
print("\n" + "="*60)
print("2. XGBOOST MODEL")
print("="*60)

# XGBoost with basic tuning
xgb_model = xgb.XGBRegressor(
    n_estimators=100,
    max_depth=4,
    learning_rate=0.1,
    subsample=0.8,
    random_state=42
)

print("Training XGBoost model...")
xgb_model.fit(X_train, y_train)
best_xgb = xgb_model
xgb_pred = best_xgb.predict(X_test)

xgb_rmse = np.sqrt(mean_squared_error(y_test, xgb_pred))
xgb_r2 = r2_score(y_test, xgb_pred)
xgb_mae = mean_absolute_error(y_test, xgb_pred)

results['XGBoost'] = {
    'RMSE': xgb_rmse,
    'R²': xgb_r2,
    'MAE': xgb_mae
}

print(f"XGBoost Results:")
print(f"Parameters used: n_estimators=100, max_depth=4, learning_rate=0.1")
print(f"RMSE: {xgb_rmse:.4f}")
print(f"R²: {xgb_r2:.4f}")
print(f"MAE: {xgb_mae:.4f}")

# 3. DECISION TREE MODEL
print("\n" + "="*60)
print("3. DECISION TREE MODEL")
print("="*60)

# Decision Tree with basic tuning
dt_model = DecisionTreeRegressor(
    max_depth=5,
    min_samples_split=10,
    min_samples_leaf=2,
    random_state=42
)

print("Training Decision Tree model...")
dt_model.fit(X_train, y_train)
best_dt = dt_model
dt_pred = best_dt.predict(X_test)

dt_rmse = np.sqrt(mean_squared_error(y_test, dt_pred))
dt_r2 = r2_score(y_test, dt_pred)
dt_mae = mean_absolute_error(y_test, dt_pred)

results['Decision Tree'] = {
    'RMSE': dt_rmse,
    'R²': dt_r2,
    'MAE': dt_mae
}

print(f"Decision Tree Results:")
print(f"Parameters used: max_depth=5, min_samples_split=10, min_samples_leaf=2")
print(f"RMSE: {dt_rmse:.4f}")
print(f"R²: {dt_r2:.4f}")
print(f"MAE: {dt_mae:.4f}")

# 4. PERFORMANCE COMPARISON
print("\n" + "="*60)
print("4. PERFORMANCE COMPARISON")
print("="*60)

# Create comparison table
comparison_df = pd.DataFrame(results).T
comparison_df = comparison_df.round(4)

print("\nCOMPREHENSIVE PERFORMANCE COMPARISON:")
print(comparison_df)

# Find best model for each metric
best_rmse = comparison_df['RMSE'].idxmin()
best_r2 = comparison_df['R²'].idxmax()
best_mae = comparison_df['MAE'].idxmin()

print(f"\nBEST MODELS BY METRIC:")
print(f"Lowest RMSE: {best_rmse} ({comparison_df.loc[best_rmse, 'RMSE']:.4f})")
print(f"Highest R²: {best_r2} ({comparison_df.loc[best_r2, 'R²']:.4f})")
print(f"Lowest MAE: {best_mae} ({comparison_df.loc[best_mae, 'MAE']:.4f})")

# Create visualization
plt.figure(figsize=(15, 5))

# RMSE comparison
plt.subplot(1, 3, 1)
models = list(results.keys())
rmse_values = [results[model]['RMSE'] for model in models]
plt.bar(models, rmse_values, color=['blue', 'green', 'red'])
plt.title('RMSE Comparison (Lower is Better)')
plt.ylabel('RMSE')
plt.xticks(rotation=45)

# R² comparison
plt.subplot(1, 3, 2)
r2_values = [results[model]['R²'] for model in models]
plt.bar(models, r2_values, color=['blue', 'green', 'red'])
plt.title('R² Comparison (Higher is Better)')
plt.ylabel('R²')
plt.xticks(rotation=45)

# MAE comparison
plt.subplot(1, 3, 3)
mae_values = [results[model]['MAE'] for model in models]
plt.bar(models, mae_values, color=['blue', 'green', 'red'])
plt.title('MAE Comparison (Lower is Better)')
plt.ylabel('MAE')
plt.xticks(rotation=45)

plt.tight_layout()
plt.savefig('model_comparison.png', dpi=300, bbox_inches='tight')
print("Visualization saved as 'model_comparison.png'")

# 5. FINDINGS AND RECOMMENDATIONS
print("\n" + "="*60)
print("5. FINDINGS AND RECOMMENDATIONS")
print("="*60)

print("\nKEY FINDINGS:")

# Determine overall best model
overall_ranks = {}
for model in models:
    rank_rmse = sorted(rmse_values).index(results[model]['RMSE']) + 1
    rank_r2 = sorted(r2_values, reverse=True).index(results[model]['R²']) + 1
    rank_mae = sorted(mae_values).index(results[model]['MAE']) + 1
    overall_ranks[model] = (rank_rmse + rank_r2 + rank_mae) / 3

best_overall = min(overall_ranks.keys(), key=lambda x: overall_ranks[x])

print(f"\n1. BEST OVERALL MODEL: {best_overall}")
print(f"   - Average ranking across all metrics: {overall_ranks[best_overall]:.2f}")

print(f"\n2. MODEL-SPECIFIC INSIGHTS:")
print(f"   • Linear Regression: Simple baseline with {results['Linear Regression']['R²']:.4f} R²")
print(f"   • XGBoost: Advanced ensemble with {results['XGBoost']['R²']:.4f} R²")
print(f"   • Decision Tree: Interpretable model with {results['Decision Tree']['R²']:.4f} R²")

print(f"\n3. PERFORMANCE ANALYSIS:")
if results['XGBoost']['R²'] > results['Linear Regression']['R²']:
    improvement = ((results['XGBoost']['R²'] - results['Linear Regression']['R²']) / results['Linear Regression']['R²']) * 100
    print(f"   • XGBoost improved R² by {improvement:.1f}% over Linear Regression")
else:
    print(f"   • Linear Regression performed surprisingly well for this dataset")

print(f"\n4. RECOMMENDATIONS FOR ENGINEERING PERFORMANCE PREDICTION:")
print(f"   • For HR SYSTEMS: Use {best_overall} (best overall performance)")
print(f"   • For MANAGER INSIGHTS: Use Decision Tree (most explainable decisions)")
print(f"   • For QUICK ASSESSMENTS: Use Linear Regression (fastest predictions)")

print(f"\n5. ENGINEERING DATASET CHARACTERISTICS:")
print(f"   • Performance influenced by multiple work factors (commits, reviews, collaboration)")
print(f"   • {X.shape[0]} engineer samples provide good training data")
print(f"   • Feature importance could guide performance improvement strategies")
print(f"   • Model could help identify high-potential engineers for promotion")

print(f"\n6. BUSINESS IMPLICATIONS:")
print(f"   • RMSE of ~{min(results[model]['RMSE'] for model in results):.1f} points means predictions within ±{min(results[model]['RMSE'] for model in results)*2:.1f} of actual scores")
print(f"   • R² of {max(results[model]['R²'] for model in results):.3f} explains {max(results[model]['R²'] for model in results)*100:.1f}% of performance variance")
print(f"   • Can help managers focus on key performance indicators")
print(f"   • Could assist in fair and objective performance evaluations")

print("\n" + "="*60)
print("ANALYSIS COMPLETE")
print("="*60)