import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error


class ModelEvaluator:
    def __init__(self):
        self.results = {}
        
    def calculate_metrics(self, y_true, y_pred):
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        r2 = r2_score(y_true, y_pred)
        mae = mean_absolute_error(y_true, y_pred)
        
        return {
            'RMSE': rmse,
            'R²': r2,
            'MAE': mae
        }
    
    def evaluate_all_models(self, predictions, y_test):
        for model_name, pred in predictions.items():
            self.results[model_name] = self.calculate_metrics(y_test, pred)
        return self.results
    
    def get_comparison_dataframe(self):
        return pd.DataFrame(self.results).T.round(4)
    
    def find_best_models(self):
        comparison_df = self.get_comparison_dataframe()
        
        return {
            'best_rmse': comparison_df['RMSE'].idxmin(),
            'best_r2': comparison_df['R²'].idxmax(),
            'best_mae': comparison_df['MAE'].idxmin()
        }
    
    def calculate_overall_ranking(self):
        comparison_df = self.get_comparison_dataframe()
        models = comparison_df.index.tolist()
        
        overall_ranks = {}
        for i, model in enumerate(models):
            rank_rmse = comparison_df['RMSE'].rank().loc[model]
            rank_r2 = comparison_df['R²'].rank(ascending=False).loc[model]
            rank_mae = comparison_df['MAE'].rank().loc[model]
            overall_ranks[model] = (rank_rmse + rank_r2 + rank_mae) / 3
            
        best_overall = min(overall_ranks.keys(), key=lambda x: overall_ranks[x])
        return best_overall, overall_ranks
    
    def get_performance_improvement(self, baseline_model='Linear Regression', comparison_model='XGBoost'):
        if baseline_model in self.results and comparison_model in self.results:
            baseline_r2 = self.results[baseline_model]['R²']
            comparison_r2 = self.results[comparison_model]['R²']
            
            if comparison_r2 > baseline_r2:
                improvement = ((comparison_r2 - baseline_r2) / baseline_r2) * 100
                return improvement
        return None