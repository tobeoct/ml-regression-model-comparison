import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
from datetime import datetime


class ModelVisualizer:
    def __init__(self, output_dir='output'):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
    
    def create_comparison_chart(self, results, filename=None):
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"model_comparison_{timestamp}.png"
        
        filepath = os.path.join(self.output_dir, filename)
        
        models = list(results.keys())
        rmse_values = [results[model]['RMSE'] for model in models]
        r2_values = [results[model]['R²'] for model in models]
        mae_values = [results[model]['MAE'] for model in models]
        
        plt.figure(figsize=(15, 5))
        
        plt.subplot(1, 3, 1)
        plt.bar(models, rmse_values, color=['blue', 'green', 'red'])
        plt.title('RMSE Comparison (Lower is Better)')
        plt.ylabel('RMSE')
        plt.xticks(rotation=45)
        
        plt.subplot(1, 3, 2)
        plt.bar(models, r2_values, color=['blue', 'green', 'red'])
        plt.title('R² Comparison (Higher is Better)')
        plt.ylabel('R²')
        plt.xticks(rotation=45)
        
        plt.subplot(1, 3, 3)
        plt.bar(models, mae_values, color=['blue', 'green', 'red'])
        plt.title('MAE Comparison (Lower is Better)')
        plt.ylabel('MAE')
        plt.xticks(rotation=45)
        
        plt.tight_layout()
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        return filepath