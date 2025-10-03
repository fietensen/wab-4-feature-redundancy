from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from itertools import product

import numpy as np

np.seterr(all='raise')

class Dataset:
    def __init__(self, X, y, train_indices = None, test_indices = None):
        self.__X = X
        self.__y = y

        self.__split = not (type(train_indices) == type(None) or type(test_indices) == type(None))
        if self.__split:
            self.__X_train = X[[train_indices]]
            self.__y_train = y[[train_indices]]

            self.__X_test = X[[test_indices]]
            self.__y_test = y[[test_indices]]
    
    @property
    def X(self):
        return self.__X
    
    @property
    def y(self):
        return self.__y

    @property
    def X_train(self):
        if not self.__split:
            raise Exception("Dataset hasn't been partitioned into train and test datasets.")
        return self.__X_train
    
    @property
    def y_train(self):
        if not self.__split:
            raise Exception("Dataset hasn't been partitioned into train and test datasets.")
        return self.__y_train

    @property
    def X_test(self):
        if not self.__split:
            raise Exception("Dataset hasn't been partitioned into train and test datasets.")
        return self.__X_test
    
    @property
    def y_test(self):
        if not self.__split:
            raise Exception("Dataset hasn't been partitioned into train and test datasets.")
        return self.__y_test

def add_redundant_features(X, correlation_level, n_features=1, random_state=None):
    if n_features == 0:
        return X
    
    if not random_state:
        random_state = np.random.RandomState()
    
    if correlation_level == 100:
        a = random_state.uniform(-100, 100)
        b = random_state.uniform(-100, 100)
        new_feature = a * X[:,-1] + b
    else:
        try:
            a = correlation_level/(100*X[:,-1].std()*np.sqrt(1-np.pow(correlation_level/100, 2)))
        except Exception as e:
            print(X)
            print("correlation_level:", correlation_level)
            print("X[:,-1].std():", X[:,-1].std())
            print("inside sqrt:", 1 - np.pow(correlation_level / 100, 2))
            raise e
        b = random_state.uniform(-100, 100)
        new_feature = a * X[:,-1] + b + random_state.normal(loc=0, scale=1, size=X.shape[0])
    
    return add_redundant_features(np.vstack([X.T, new_feature.reshape(-1, 1).T]).T, correlation_level, n_features-1, random_state)



def generate_datasets(n_info: list[int], n_redundant: list[int], feature_correlation: list[int], n_samples: list[int], random_seed=None) -> dict[tuple[int, int, int, int], Dataset]:
    datasets = {}

    for (_n_info, _n_redundant, _feature_correlation, _n_samples) in product(n_info, n_redundant, feature_correlation, n_samples):
        total_samples = _n_samples * 2
        X, y = make_classification(
            n_samples=total_samples,
            n_features=_n_info,
            n_informative=_n_info,
            n_redundant=0,
            n_repeated=0,
            n_classes=2,
            n_clusters_per_class=1,
            random_state=np.random.RandomState(random_seed)
        )

        X = add_redundant_features(X, _feature_correlation, _n_redundant, np.random.RandomState(random_seed))
        train_indices, test_indices = train_test_split(np.arange(total_samples), test_size=0.5, random_state=np.random.RandomState(random_seed))

        datasets[(_n_info, _n_redundant, _feature_correlation, _n_samples)] = Dataset(X, y, train_indices, test_indices)
    
    return datasets