from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import train_test_split
import xgboost as xgb


class ModelTrainer:
    def __init__(self, test_size=0.2, random_state=42):
        self.test_size = test_size
        self.random_state = random_state
        self.models = {}
        self.predictions = {}
        
    def prepare_data(self, df):
        feature_names = list(df.columns[:-1])
        X = df[feature_names].values
        y = df['performance_score'].values
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=self.test_size, random_state=self.random_state
        )
        
        return X_train, X_test, y_train, y_test, feature_names
        
    def train_linear_regression(self, X_train, y_train):
        model = LinearRegression()
        model.fit(X_train, y_train)
        self.models['Linear Regression'] = model
        return model
        
    def train_xgboost(self, X_train, y_train):
        model = xgb.XGBRegressor(
            n_estimators=100,
            max_depth=4,
            learning_rate=0.1,
            subsample=0.8,
            random_state=self.random_state
        )
        model.fit(X_train, y_train)
        self.models['XGBoost'] = model
        return model
        
    def train_decision_tree(self, X_train, y_train):
        model = DecisionTreeRegressor(
            max_depth=5,
            min_samples_split=10,
            min_samples_leaf=2,
            random_state=self.random_state
        )
        model.fit(X_train, y_train)
        self.models['Decision Tree'] = model
        return model
        
    def train_all_models(self, X_train, y_train):
        self.train_linear_regression(X_train, y_train)
        self.train_xgboost(X_train, y_train)
        self.train_decision_tree(X_train, y_train)
        
    def generate_predictions(self, X_test):
        for model_name, model in self.models.items():
            self.predictions[model_name] = model.predict(X_test)
        return self.predictions