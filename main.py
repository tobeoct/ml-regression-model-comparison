import numpy as np
import warnings
warnings.filterwarnings('ignore')

from data_generator import EngineerDataGenerator
from model_trainer import ModelTrainer
from model_evaluator import ModelEvaluator
from visualizer import ModelVisualizer


def print_header():
    print("=" * 60)
    print("MODEL COMPARISON FOR REGRESSION")
    print("=" * 60)
    print("\nPROBLEM DEFINITION:")
    print("Predicting software engineer performance scores based on work metrics")
    print("Dataset: Engineering performance dataset (500 samples, 10 features)")
    print("Target: Performance score (0-100 scale) for quarterly review")


def print_dataset_info(df, X, y, feature_names):
    print(f"\nDATASET OVERVIEW:")
    print(f"Features: {X.shape[1]}")
    print(f"Samples: {X.shape[0]}")
    print(f"Target range: {y.min():.2f} to {y.max():.2f}")
    print(f"Feature names: {feature_names}")
    
    print(f"\nFEATURE STATISTICS:")
    for i, feature in enumerate(feature_names):
        print(f"{feature}: mean={X[:, i].mean():.2f}, std={X[:, i].std():.2f}")
    
    print(f"\nPERFORMANCE SCORE STATISTICS:")
    print(f"Mean: {y.mean():.2f}")
    print(f"Std: {y.std():.2f}")
    print(f"Median: {np.median(y):.2f}")


def print_training_info(X_train, X_test):
    print(f"\nTRAINING SET: {X_train.shape[0]} samples")
    print(f"TEST SET: {X_test.shape[0]} samples")


def print_model_results(model_name, results):
    print(f"\n{model_name} Results:")
    print(f"RMSE: {results['RMSE']:.4f}")
    print(f"R²: {results['R²']:.4f}")
    print(f"MAE: {results['MAE']:.4f}")


def print_comparison_results(evaluator):
    comparison_df = evaluator.get_comparison_dataframe()
    best_models = evaluator.find_best_models()
    
    print("\n" + "="*60)
    print("4. PERFORMANCE COMPARISON")
    print("="*60)
    
    print("\nCOMPREHENSIVE PERFORMANCE COMPARISON:")
    print(comparison_df)
    
    print(f"\nBEST MODELS BY METRIC:")
    print(f"Lowest RMSE: {best_models['best_rmse']} ({comparison_df.loc[best_models['best_rmse'], 'RMSE']:.4f})")
    print(f"Highest R²: {best_models['best_r2']} ({comparison_df.loc[best_models['best_r2'], 'R²']:.4f})")
    print(f"Lowest MAE: {best_models['best_mae']} ({comparison_df.loc[best_models['best_mae'], 'MAE']:.4f})")


def print_findings_and_recommendations(evaluator, X):
    print("\n" + "="*60)
    print("5. FINDINGS AND RECOMMENDATIONS")
    print("="*60)
    
    print("\nKEY FINDINGS:")
    
    best_overall, overall_ranks = evaluator.calculate_overall_ranking()
    results = evaluator.results
    
    print(f"\n1. BEST OVERALL MODEL: {best_overall}")
    print(f"   - Average ranking across all metrics: {overall_ranks[best_overall]:.2f}")
    
    print(f"\n2. MODEL-SPECIFIC INSIGHTS:")
    print(f"   • Linear Regression: Simple baseline with {results['Linear Regression']['R²']:.4f} R²")
    print(f"   • XGBoost: Advanced ensemble with {results['XGBoost']['R²']:.4f} R²")
    print(f"   • Decision Tree: Interpretable model with {results['Decision Tree']['R²']:.4f} R²")
    
    print(f"\n3. PERFORMANCE ANALYSIS:")
    improvement = evaluator.get_performance_improvement()
    if improvement:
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
    min_rmse = min(results[model]['RMSE'] for model in results)
    max_r2 = max(results[model]['R²'] for model in results)
    print(f"   • RMSE of ~{min_rmse:.1f} points means predictions within ±{min_rmse*2:.1f} of actual scores")
    print(f"   • R² of {max_r2:.3f} explains {max_r2*100:.1f}% of performance variance")
    print(f"   • Can help managers focus on key performance indicators")
    print(f"   • Could assist in fair and objective performance evaluations")


def main():
    print_header()
    
    data_generator = EngineerDataGenerator()
    df = data_generator.generate_dataset()
    
    trainer = ModelTrainer()
    X_train, X_test, y_train, y_test, feature_names = trainer.prepare_data(df)
    
    X = df[feature_names].values
    y = df['performance_score'].values
    
    print_dataset_info(df, X, y, feature_names)
    print_training_info(X_train, X_test)
    
    print("\n" + "="*60)
    print("1. LINEAR REGRESSION MODEL")
    print("="*60)
    trainer.train_linear_regression(X_train, y_train)
    
    print("\n" + "="*60)
    print("2. XGBOOST MODEL")
    print("="*60)
    print("Training XGBoost model...")
    trainer.train_xgboost(X_train, y_train)
    print(f"Parameters used: n_estimators=100, max_depth=4, learning_rate=0.1")
    
    print("\n" + "="*60)
    print("3. DECISION TREE MODEL")
    print("="*60)
    print("Training Decision Tree model...")
    trainer.train_decision_tree(X_train, y_train)
    print(f"Parameters used: max_depth=5, min_samples_split=10, min_samples_leaf=2")
    
    predictions = trainer.generate_predictions(X_test)
    
    evaluator = ModelEvaluator()
    results = evaluator.evaluate_all_models(predictions, y_test)
    
    for model_name in results:
        print_model_results(model_name, results[model_name])
    
    print_comparison_results(evaluator)
    
    visualizer = ModelVisualizer()
    filepath = visualizer.create_comparison_chart(results)
    print(f"Visualization saved as '{filepath}'")
    
    print_findings_and_recommendations(evaluator, X)
    
    print("\n" + "="*60)
    print("ANALYSIS COMPLETE")
    print("="*60)


if __name__ == "__main__":
    main()