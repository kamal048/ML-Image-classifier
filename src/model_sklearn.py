import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

def train_baseline(x_train, y_train, x_test, y_test):
    # Flatten images
    X_train = x_train.reshape(len(x_train), -1)
    X_test  = x_test.reshape(len(x_test), -1)

    pipe = Pipeline([
        ('scaler', StandardScaler(with_mean=True)),
        ('clf', LogisticRegression(max_iter=2000, n_jobs=None))
    ])

    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)
    acc = accuracy_score(y_test, preds)
    return pipe, acc
