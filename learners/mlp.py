from learners.learner import Learner
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import log_loss
import numpy as np

class MLPLearner(Learner):
    def __init__(self, hidden_layer_sizes=(100,), max_iter=200, random_state=None):
        if random_state is None:
            random_state = np.random.RandomState()
        self.__learner = MLPClassifier(hidden_layer_sizes=hidden_layer_sizes,
                                       max_iter=max_iter,
                                       random_state=random_state)
        self.__scaler = None
        self.__fitted = False
        self.__fitted_ds = None

    def fit(self, X, y):
        self.__scaler = StandardScaler().fit(X)
        self.__learner.fit(self.__scaler.transform(X), y)
        self.__fitted_ds = (X, y)
        self.__fitted = True

    def evaluate(self, X, y):
        if not self.__fitted:
            raise Exception("Cannot evaluate learner that has not been fitted yet.")

        X_scaled = self.__scaler.transform(X)
        y_pred = self.__learner.predict_proba(X_scaled)
        generalization_error = log_loss(y, y_pred)

        fittness = log_loss(self.__fitted_ds[1],
                            self.__learner.predict_proba(
                                self.__scaler.transform(self.__fitted_ds[0])
                            ))
        train_test_gap = abs(generalization_error - fittness)

        return train_test_gap, generalization_error
