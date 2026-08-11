import numpy as np


class Conv2D:
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, lr):
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.k = kernel_size
        self.s = stride
        self.p = padding
        self.lr = lr

        limit = np.sqrt(2 / (in_channels * kernel_size * kernel_size))
        self.kernels = np.random.randn(out_channels, in_channels, kernel_size, kernel_size) * limit
        self.biases = np.zeros(out_channels)

    def forward(self, x):
        self.input = x
        b, _, h, w = x.shape
        out_h = (h + 2 * self.p - self.k) // self.s + 1
        out_w = (w + 2 * self.p - self.k) // self.s + 1

        x_padded = np.pad(x, ((0,0), (0,0), (self.p,self.p), (self.p,self.p)), mode='constant')
        self.output = np.zeros((b, self.out_channels, out_h, out_w))

        for i in range(out_h):
            for j in range(out_w):
                region = x_padded[:, :, i*self.s:i*self.s+self.k, j*self.s:j*self.s+self.k]
                for oc in range(self.out_channels):
                    self.output[:, oc, i, j] = np.sum(
                        region * self.kernels[oc][np.newaxis, :, :, :],
                        axis=(1,2,3)
                    )
        self.output += self.biases[None, :, None, None]
        return self.output

    def backward(self, d_out):
        _, _, out_h, out_w = d_out.shape

        x_padded = np.pad(self.input, ((0,0), (0,0), (self.p,self.p), (self.p,self.p)), mode='constant')
        dx_padded = np.zeros_like(x_padded)
        d_kernels = np.zeros_like(self.kernels)
        d_biases = np.sum(d_out, axis=(0,2,3))

        for i in range(out_h):
            for j in range(out_w):
                region = x_padded[:, :, i*self.s:i*self.s+self.k, j*self.s:j*self.s+self.k]
                for oc in range(self.out_channels):
                    d_kernels[oc] += np.sum(region * d_out[:, oc, i, j][:, None, None, None], axis=0)
                    dx_padded[:, :, i*self.s:i*self.s+self.k, j*self.s:j*self.s+self.k] += (
                        d_out[:, oc, i, j][:, None, None, None] * self.kernels[oc]
                    )

        if self.p > 0:
            dx = dx_padded[:, :, self.p:-self.p, self.p:-self.p]
        else:
            dx = dx_padded

        self.kernels -= self.lr * d_kernels
        self.biases -= self.lr * d_biases
        return dx


class ReLU:
    def forward(self, x):
        self.input = x
        return np.maximum(0, x)

    def backward(self, d_out):
        return d_out * (self.input > 0)


class MaxPool2D:
    def __init__(self, pool_size, stride):
        self.pool_size = pool_size
        self.stride = stride

    def forward(self, x):
        self.input = x
        b, c, h, w = x.shape
        out_h = (h - self.pool_size) // self.stride + 1
        out_w = (w - self.pool_size) // self.stride + 1
        output = np.zeros((b, c, out_h, out_w))

        self.max_indices = np.zeros_like(x, dtype=bool)

        for i in range(out_h):
            for j in range(out_w):
                region = x[:, :, i*self.stride:i*self.stride+self.pool_size,
                              j*self.stride:j*self.stride+self.pool_size]
                max_val = np.max(region, axis=(2, 3), keepdims=True)
                mask = (region == max_val)
                self.max_indices[:, :, i*self.stride:i*self.stride+self.pool_size,
                                      j*self.stride:j*self.stride+self.pool_size] += mask
                output[:, :, i, j] = max_val.reshape(b, c)

        return output

    def backward(self, d_out):
        dx = np.zeros_like(self.input, dtype=float)
        out_h, out_w = d_out.shape[2], d_out.shape[3]

        for i in range(out_h):
            for j in range(out_w):
                mask = self.max_indices[:, :, i*self.stride:i*self.stride+self.pool_size,
                                             j*self.stride:j*self.stride+self.pool_size].astype(float)
                dx[:, :, i*self.stride:i*self.stride+self.pool_size,
                    j*self.stride:j*self.stride+self.pool_size] += \
                    mask * d_out[:, :, i, j][:, :, None, None]
        return dx
    

class Flatten:
    def forward(self, x):
        self.input_shape = x.shape
        return x.reshape(x.shape[0], -1)

    def backward(self, d_out):
        return d_out.reshape(self.input_shape)


class Dense:
    def __init__(self, in_features, out_features, lr):
        self.in_features = in_features
        self.out_features = out_features
        self.lr = lr
        limit = np.sqrt(2 / (in_features + out_features))
        self.weights = np.random.uniform(-limit, limit, (in_features, out_features))
        self.biases = np.zeros(out_features)

    def forward(self, x):
        self.input = x
        return x @ self.weights + self.biases

    def backward(self, d_out):
        d_input = d_out @ self.weights.T
        d_weights = self.input.T @ d_out
        d_biases = np.sum(d_out, axis=0)

        self.weights -= self.lr * d_weights
        self.biases -= self.lr * d_biases
        return d_input


class MSELoss:
    def forward(self, prediction, target):
        self.prediction = prediction
        self.target = target
        return np.mean((prediction - target) ** 2)

    def backward(self):
        return 2 * (self.prediction - self.target) / self.target.size
