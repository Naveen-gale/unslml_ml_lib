from .data.loader import load_data
from .preprocessing.preprocess import preprocess_data, is_genuine_numeric_string
from .models.classifier import train_models
from sklearn.model_selection import train_test_split
import pandas as pd

class AutoML:
    def fit(self, file, target):
        # Load and clean target column
        self.df = load_data(file)
        self.df = self.df.dropna(subset=[target])
        self.target = target
        
        self.X = self.df.drop(self.target, axis=1)
        self.y = self.df[self.target]
        
        # Detect task type: classification or regression
        if pd.api.types.is_numeric_dtype(self.y):
            if pd.api.types.is_float_dtype(self.y) or self.y.nunique() > 20:
                self.task_type = "regression"
            else:
                self.task_type = "classification"
        else:
            self.task_type = "classification"
            
        print(f"Detected task type: {self.task_type}")

        # Drop extreme target outliers for regression
        if self.task_type == "regression":
            q_99 = self.y.quantile(0.99)
            if self.y.max() > 10 * q_99:
                print(f"Filtering out extreme target outliers above {10 * q_99}")
                valid_idx = self.y[self.y <= 10 * q_99].index
                self.df = self.df.loc[valid_idx]
                self.X = self.X.loc[valid_idx]
                self.y = self.y.loc[valid_idx]


        # Identify high-cardinality columns before preprocessing (when they are still string types)
        # but skip those that can be parsed as numeric.
        self.cols_to_drop = []
        for col in self.X.columns:
            if pd.api.types.is_string_dtype(self.X[col]) and self.X[col].nunique() > 200:
                non_nulls = self.X[col].dropna()
                if len(non_nulls) > 0:
                    sample = non_nulls.head(100)
                    is_numeric_sample = sample.apply(is_genuine_numeric_string)
                    if is_numeric_sample.sum() / len(sample) > 0.5:
                        continue
                self.cols_to_drop.append(col)

        if self.cols_to_drop:
            print(f"Dropping high-cardinality categorical columns: {self.cols_to_drop}")
            self.X = self.X.drop(columns=self.cols_to_drop)


        # Train/Test Split
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X, self.y, test_size=0.2, random_state=42
        )
        
        # Stateful Preprocessing
        self.X_train, self.encoders = preprocess_data(self.X_train.copy())
        self.X_test, _ = preprocess_data(self.X_test.copy(), self.encoders)

        # Performance optimization: sample down if dataset is very large
        X_train_fit = self.X_train
        y_train_fit = self.y_train
        if len(self.X_train) > 10000:
            print(f"Training set has {len(self.X_train)} samples. Sampling 10,000 for tuning...")
            sample_idx = self.X_train.sample(n=10000, random_state=42).index
            X_train_fit = self.X_train.loc[sample_idx]
            y_train_fit = self.y_train.loc[sample_idx]
            
        X_test_fit = self.X_test
        y_test_fit = self.y_test
        if len(self.X_test) > 2000:
            print(f"Test set has {len(self.X_test)} samples. Sampling 2,000 for evaluation...")
            sample_idx = self.X_test.sample(n=2000, random_state=42).index
            X_test_fit = self.X_test.loc[sample_idx]
            y_test_fit = self.y_test.loc[sample_idx]

        # Fit models
        self.results, self.best_models = train_models(
            X_train_fit, X_test_fit, y_train_fit, y_test_fit, task_type=self.task_type
        )

        print("\nModel Results\n")
        metric_name = "R2 Score" if self.task_type == "regression" else "Accuracy"
        for name, score in self.results.items():
            print(f"{name}: {score:.4f} ({metric_name})")

        self.best_model = max(self.results, key=self.results.get)
        print(f"\nBest Model: {self.best_model}")

        # Prompt user to save the model
        try:
            save_path = input("\nEnter the file path to save the best model (default: best_model.pkl): ").strip()
            if not save_path:
                save_path = "best_model.pkl"
        except (IOError, EOFError):
            save_path = "best_model.pkl"
            
        self.save(save_path)

    def predict(self, X):
        X_proc = X.drop(columns=self.cols_to_drop, errors='ignore')
        X_proc, _ = preprocess_data(X_proc.copy(), self.encoders)
        return self.best_models[self.best_model].predict(X_proc)

    def save(self, filepath):
        """
        Save the entire AutoML pipeline (best model, encoders, and config) to a pickle file.
        """
        import pickle
        pipeline_data = {
            "model": self.best_models[self.best_model],
            "encoders": self.encoders,
            "task_type": self.task_type,
            "cols_to_drop": self.cols_to_drop,
            "target": self.target,
            "best_model_name": self.best_model
        }
        with open(filepath, "wb") as f:
            pickle.dump(pipeline_data, f)
        print(f"Pipeline saved successfully to {filepath}")

    @classmethod
    def load(cls, filepath):
        """
        Load a saved AutoML pipeline from a pickle file.
        """
        import pickle
        with open(filepath, "rb") as f:
            data = pickle.load(f)
        
        instance = cls()
        instance.best_model = data["best_model_name"]
        instance.best_models = {instance.best_model: data["model"]}
        instance.encoders = data["encoders"]
        instance.task_type = data["task_type"]
        instance.cols_to_drop = data["cols_to_drop"]
        instance.target = data["target"]
        return instance