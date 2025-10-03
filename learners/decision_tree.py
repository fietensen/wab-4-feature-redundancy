from learners.learner import Learner
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import log_loss
from sklearn.preprocessing import StandardScaler

import numpy as np

class DecisionTreeLearner(Learner):
    def __init__(self, random_state=None):
        if random_state is None:
            random_state = np.random.RandomState()
        self.__learner = DecisionTreeClassifier(random_state=random_state)
        self.__fitted = False
        self.__fitted_ds = None
        self.__scaler = None

    def fit(self, X, y):
        self.__scaler = StandardScaler().fit(X)
        self.__learner.fit(self.__scaler.transform(X), y)
        self.__fitted_ds = (X, y)
        self.__fitted = True

    def evaluate(self, X, y):
        if not self.__fitted:
            raise Exception("Cannot evaluate learner that has not been fitted yet.")

        y_pred = self.__learner.predict_proba(self.__scaler.transform(X))
        generalization_error = log_loss(y, y_pred)
        fittness = log_loss(self.__fitted_ds[1],
                            self.__learner.predict_proba(self.__scaler.transform(self.__fitted_ds[0])))
        train_test_gap = abs(generalization_error - fittness)

        return train_test_gap, generalization_error
