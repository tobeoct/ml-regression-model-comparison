# Engineer Performance Prediction Model Comparison

This project compares three machine learning models for predicting software engineer performance scores based on work metrics.

## Overview

The system predicts quarterly performance scores (0-100 scale) using metrics such as:
- Code commits per week
- Code reviews completed
- Meeting attendance percentage
- Project complexity
- Bugs fixed per week
- Documentation quality score
- Team collaboration score
- Learning hours per week
- Mentoring sessions
- Years of experience

## Models Compared

1. **Linear Regression** - Simple baseline model
2. **XGBoost** - Gradient boosting ensemble method
3. **Decision Tree** - Interpretable tree-based model

## Installation

1. Install required dependencies:
```bash
pip install -r requirements.txt
```

## Usage

Run the complete analysis:
```bash
python main.py
```

This will:
- Generate synthetic engineer performance dataset
- Train all three models
- Evaluate model performance using RMSE, R², and MAE
- Create comparison visualizations
- Generate recommendations

## Output

- Console output with detailed analysis and recommendations
- Timestamped charts saved to `output/` folder (e.g., `model_comparison_20250807_163721.png`)
- Each run creates a versioned chart for tracking results over time

## Project Structure

- `main.py` - Main orchestrator script
- `data_generator.py` - Synthetic dataset generation
- `model_trainer.py` - Model training functionality
- `model_evaluator.py` - Performance evaluation and comparison
- `visualizer.py` - Chart generation with versioned output
- `output/` - Folder containing timestamped visualization files (git-ignored)
- `requirements.txt` - Python dependencies
- `.gitignore` - Excludes output folder and generated files

## Results

The analysis provides:
- Performance comparison across multiple metrics
- Best model recommendations for different use cases
- Business implications and actionable insights