from abc import ABC, abstractmethod

class Learner(ABC):

    @abstractmethod
    def fit(self, X, y) -> None:
        ...
    
    @abstractmethod
    def evaluate(self, X, y) -> tuple[float, float]:
        ...

if __name__ == '__main__':
    print("This file is not meant to be run directly.")
    exit(1)