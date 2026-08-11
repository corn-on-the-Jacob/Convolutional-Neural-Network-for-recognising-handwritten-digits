from cnnimpl import Conv2D, ReLU, MaxPool2D, Flatten, Dense, MSELoss
import numpy as np


class SimpleCNN:
    def __init__(self):
        self.layers = [
            Conv2D(in_channels=1, out_channels=8, kernel_size=3, stride=1, padding=0, lr=0.001),
            ReLU(),
            MaxPool2D(pool_size=2, stride=2),

            Conv2D(in_channels=8, out_channels=16, kernel_size=3, stride=1, padding=0, lr=0.001),
            ReLU(),
            MaxPool2D(pool_size=2, stride=2),

            Flatten(),
            Dense(in_features=5*5*16, out_features=128, lr=0.001),
            ReLU(),
            Dense(in_features=128, out_features=10, lr=0.001)
        ]
        self.loss_fn = MSELoss()


    def forward(self, x, target=None):
        for layer in self.layers:
            x = layer.forward(x)
        if target is not None:
            loss = self.loss_fn.forward(x, target)
            return x, loss
        return x

    def backward(self):
        grad = self.loss_fn.backward()
        for layer in reversed(self.layers):
            grad = layer.backward(grad)

    def predict(self, x):
        logits = self.forward(x)
        return np.argmax(logits, axis=1)

    def train_step(self, x, target):
        logits, loss = self.forward(x, target)
        self.backward()
        return logits, loss
