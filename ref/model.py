"""The model the kernels are checked for: the book's chapter-7 SimpleConvNet with ChannelBatchNorm after Conv1.

Layers at the default sizes, input (B, 1, 28, 28), labels as integers (B,) or one-hot (B, 10):

    Conv1 (30 filters, 5x5, pad 0, stride 1) -> BatchNorm1 (ChannelBatchNorm) -> Relu1
    -> Pool1 (2x2, stride 2) -> Affine1 (4320 -> 100) -> Relu2 -> Affine2 (100 -> 10)
    -> SoftmaxWithLoss

Based on ch07/simple_convnet.py of https://github.com/WegraLee/deep-learning-from-scratch at commit
4fafa7151783f31c9ebc8fb24a4193dfb0e0a2ec (MIT, Copyright (c) 2016 Koki Saitoh; see THIRD_PARTY_NOTICES.md):
the same layers, parameter names W1..b3, weight initialisation (weight_init_std * np.random.randn, drawn in
the order W1, W2, W3, so a given seed gives the book's weights; biases zero) and backward pass. The batch
normalization is wired as in the book's common/multi_layer_net_extend.py: gamma1 = 1, beta1 = 0, layer name
BatchNorm1, train_flg passed to it (default False in predict and loss), train mode in gradient.
Not carried over from the book's model: accuracy, numerical_gradient, save_params, load_params.
"""

from collections import OrderedDict

import numpy as np

from ref.dlfs.layers import Affine, ChannelBatchNorm, Convolution, Pooling, Relu, SoftmaxWithLoss

# Fixed by the model's structure; the sizes that may change are the constructor's arguments.
FILTER_SIZE, FILTER_PAD, FILTER_STRIDE = 5, 0, 1
POOL_SIZE, POOL_STRIDE = 2, 2


class SimpleConvNetBN:
    """conv - batchnorm - relu - pool - affine - relu - affine - softmax.

    input_dim, filter_num and hidden_size default to the model's sizes; smaller values build a model
    of the same structure (e.g. for gradient checks). params and the dict that gradient() returns have
    the same keys, in layer order: W1, b1, gamma1, beta1, W2, b2, W3, b3. The layers hold the arrays in
    params themselves (not copies), so changing a params array in place changes the model.
    """

    def __init__(self, input_dim=(1, 28, 28), filter_num=30, hidden_size=100, output_size=10,
                 weight_init_std=0.01):
        channels, height, width = input_dim
        conv_h = (height + 2 * FILTER_PAD - FILTER_SIZE) // FILTER_STRIDE + 1
        conv_w = (width + 2 * FILTER_PAD - FILTER_SIZE) // FILTER_STRIDE + 1
        pool_h = (conv_h - POOL_SIZE) // POOL_STRIDE + 1
        pool_w = (conv_w - POOL_SIZE) // POOL_STRIDE + 1
        pool_output_size = filter_num * pool_h * pool_w  # 30 * 12 * 12 = 4320 at the default sizes

        # Weight initialisation (as in the book)
        self.params = {}
        self.params['W1'] = weight_init_std * \
                            np.random.randn(filter_num, channels, FILTER_SIZE, FILTER_SIZE)
        self.params['b1'] = np.zeros(filter_num)
        self.params['gamma1'] = np.ones(filter_num)
        self.params['beta1'] = np.zeros(filter_num)
        self.params['W2'] = weight_init_std * \
                            np.random.randn(pool_output_size, hidden_size)
        self.params['b2'] = np.zeros(hidden_size)
        self.params['W3'] = weight_init_std * \
                            np.random.randn(hidden_size, output_size)
        self.params['b3'] = np.zeros(output_size)

        # Layers
        self.layers = OrderedDict()
        self.layers['Conv1'] = Convolution(self.params['W1'], self.params['b1'],
                                           FILTER_STRIDE, FILTER_PAD)
        self.layers['BatchNorm1'] = ChannelBatchNorm(self.params['gamma1'], self.params['beta1'])
        self.layers['Relu1'] = Relu()
        self.layers['Pool1'] = Pooling(pool_h=POOL_SIZE, pool_w=POOL_SIZE, stride=POOL_STRIDE)
        self.layers['Affine1'] = Affine(self.params['W2'], self.params['b2'])
        self.layers['Relu2'] = Relu()
        self.layers['Affine2'] = Affine(self.params['W3'], self.params['b3'])

        self.last_layer = SoftmaxWithLoss()

    def predict(self, x, train_flg=False):
        """Return the scores before softmax; train_flg=True normalizes with the batch statistics."""
        for key, layer in self.layers.items():
            if "BatchNorm" in key:
                x = layer.forward(x, train_flg)
            else:
                x = layer.forward(x)

        return x

    def loss(self, x, t, train_flg=False):
        """Return the loss (a NumPy scalar); pass train_flg=True for the loss that gradient() differentiates."""
        y = self.predict(x, train_flg)
        return self.last_layer.forward(y, t)

    def gradient(self, x, t):
        """Run forward in train mode and backward; return the gradients keyed like params."""
        # forward
        self.loss(x, t, train_flg=True)

        # backward
        dout = 1
        dout = self.last_layer.backward(dout)

        layers = list(self.layers.values())
        layers.reverse()
        for layer in layers:
            dout = layer.backward(dout)

        grads = {}
        grads['W1'], grads['b1'] = self.layers['Conv1'].dW, self.layers['Conv1'].db
        grads['gamma1'], grads['beta1'] = self.layers['BatchNorm1'].dgamma, self.layers['BatchNorm1'].dbeta
        grads['W2'], grads['b2'] = self.layers['Affine1'].dW, self.layers['Affine1'].db
        grads['W3'], grads['b3'] = self.layers['Affine2'].dW, self.layers['Affine2'].db

        return grads
