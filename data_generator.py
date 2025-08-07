import numpy as np
import pandas as pd


class EngineerDataGenerator:
    def __init__(self, random_seed=42):
        self.random_seed = random_seed
        np.random.seed(random_seed)
    
    def generate_features(self, n_samples):
        data = {
            'code_commits_per_week': np.random.normal(15, 5, n_samples),
            'code_reviews_completed': np.random.normal(8, 3, n_samples),
            'meeting_attendance_pct': np.random.normal(85, 15, n_samples),
            'project_complexity': np.random.uniform(1, 10, n_samples),
            'bugs_fixed_per_week': np.random.normal(3, 2, n_samples),
            'documentation_score': np.random.normal(7, 2, n_samples),
            'team_collaboration_score': np.random.normal(8, 1.5, n_samples),
            'learning_hours_per_week': np.random.normal(2, 1, n_samples),
            'mentoring_sessions': np.random.normal(1, 0.8, n_samples),
            'years_experience': np.random.normal(4, 2, n_samples)
        }
        return self._clip_features(data)
    
    def _clip_features(self, data):
        data['code_commits_per_week'] = np.clip(data['code_commits_per_week'], 0, 40)
        data['code_reviews_completed'] = np.clip(data['code_reviews_completed'], 0, 20)
        data['meeting_attendance_pct'] = np.clip(data['meeting_attendance_pct'], 30, 100)
        data['bugs_fixed_per_week'] = np.clip(data['bugs_fixed_per_week'], 0, 10)
        data['documentation_score'] = np.clip(data['documentation_score'], 1, 10)
        data['team_collaboration_score'] = np.clip(data['team_collaboration_score'], 1, 10)
        data['learning_hours_per_week'] = np.clip(data['learning_hours_per_week'], 0, 8)
        data['mentoring_sessions'] = np.clip(data['mentoring_sessions'], 0, 5)
        data['years_experience'] = np.clip(data['years_experience'], 0, 15)
        return data
    
    def generate_performance_score(self, df):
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
            60 +
            8 * normalized_commits +
            6 * normalized_reviews +
            4 * normalized_attendance +
            5 * normalized_complexity +
            7 * normalized_bugs +
            6 * normalized_docs +
            8 * normalized_team +
            4 * normalized_learning +
            3 * normalized_mentoring +
            5 * normalized_experience +
            np.random.normal(0, 8, len(df))
        )
        
        return np.clip(performance_score, 20, 95)
    
    def generate_dataset(self, n_samples=500):
        data = self.generate_features(n_samples)
        df = pd.DataFrame(data)
        df['performance_score'] = self.generate_performance_score(df)
        return df