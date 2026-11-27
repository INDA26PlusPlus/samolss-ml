from mnist import MNIST
import numpy as np
import matplotlib.pyplot as plt
from math import sqrt

IMAGE_HEIGHT = 28
IMAGE_WIDTH = 28

mndata = MNIST("./dataset/")
train_images, train_labels = mndata.load_training()
train_images = np.array(train_images) / 255.0
test_images, test_labels = mndata.load_testing()
test_images = np.array(test_images) / 255.0


class NeuralNetwork:
    def __init__(self, layers, start_learning_rate, epochs, nth_error=10000, decay=1.0):
        self.rng = np.random.default_rng(67)
        self.layers = layers
        self.weights = [
            self.rng.standard_normal((in_size, out_size)) * np.sqrt(2 / in_size)
            for in_size, out_size in zip(layers[:-1], layers[1:])
        ]
        self.biases = [np.zeros(size) for size in layers[1:]]
        self.learning_rate = start_learning_rate
        self.decay = decay
        self.epochs = epochs

        self.errors_over_time = []
        self.correct_test = 0
        self.total_test = 0
        self.nth_error = nth_error

    def activate(self, output):
        return np.maximum(0, output)

    def derive_activations(self, activations):
        return 1.0 * (activations > 0)

    def forward(self, input):

        activations = [input]
        for weights, biases in zip(self.weights, self.biases):
            output = activations[-1] @ weights + biases
            activations.append(self.activate(output))

        return activations

    def predict(self, input):
        activations = self.forward(input)
        return activations[-1]

    def backward(self, input, answer, store_error=False):
        activations = self.forward(input)
        targets = [1 if i == answer else 0 for i in range(10)]
        if store_error:
            self.errors_over_time.append(self.error(targets, activations[-1]))
        errors = self.derive_error(targets, activations[-1])

        delta = errors * self.derive_activations(activations[-1])

        for i in range(len(self.weights) - 1, -1, -1):
            gradient_matrix = np.outer(activations[i], delta)
            bias_gradient_matrix = delta

            if i > 0:
                delta = (delta @ self.weights[i].T) * self.derive_activations(
                    activations[i]
                )
            self.gradient_descent(i, gradient_matrix, bias_gradient_matrix)

    def gradient_descent(self, layer, gradient_matrix, bias_matrix):
        d_weights = -(self.learning_rate * gradient_matrix)
        d_bias = -(self.learning_rate * bias_matrix)

        self.weights[layer] += d_weights
        self.biases[layer] += d_bias
        self.weights_diff = d_weights
        self.bias_diff = d_bias

    def error(self, targets, outputs):
        return sum([(t - o) ** 2 for t, o in zip(targets, outputs)]) / len(outputs)

    def derive_error(self, targets, outputs):
        return 2 * (outputs - targets) / len(outputs)

    def accuracy(self, images, labels):
        correct = 0
        for image, label in zip(images, labels):
            guess = np.argmax(self.predict(image))
            if guess == label:
                correct += 1

        return correct / len(images)

    def train(
        self,
        images,
        labels,
        validation_images,
        validation_labels,
        max_epochs_without_improvment,
    ):
        best_accuracy = 0
        epochs_without_improvment = 0

        for epoch in range(self.epochs):
            order = self.rng.permutation(len(images))
            print(f"Starting epoch: {epoch + 1}")
            for i, index in enumerate(order):
                store_error = i % self.nth_error == 0
                self.backward(images[index], labels[index], store_error)

            epoch_accuracy = self.accuracy(validation_images, validation_labels)
            if epoch_accuracy > best_accuracy:
                self.best_weights = [w.copy() for w in self.weights]
                self.best_biases = [b.copy() for b in self.biases]
                epochs_without_improvment = 0
                best_accuracy = epoch_accuracy
            else:
                epochs_without_improvment += 1

            if epochs_without_improvment >= max_epochs_without_improvment:
                print("Stopping early")
                self.weights = self.best_weights
                self.biases = self.best_biases
                break

            self.learning_rate = self.learning_rate * self.decay

    def test(self, images, labels):
        correct = 0
        for image, label in zip(images, labels):
            guess = self.predict(image)
            guessed_number = np.argmax(guess)
            if label == guessed_number:
                correct += 1

        self.correct_test = correct
        self.total_test = len(labels)


learning_rate = 0.03
epochs = 15
nth_error = 1000
decay = 0.97
max_epochs_without_improvment = 15
nn = NeuralNetwork(
    [IMAGE_HEIGHT * IMAGE_WIDTH, 16, 16, 10], learning_rate, epochs, nth_error, decay
)

nn.train(
    train_images[:-10000],
    train_labels[:-10000],
    train_images[:10000],
    train_labels[-10000:],
    max_epochs_without_improvment,
)
nn.test(test_images, test_labels)

plt.plot([i * nth_error for i in range(len(nn.errors_over_time))], nn.errors_over_time)
plt.title(
    f"Learning rate: {learning_rate}, epochs: {epochs}. Test results: {nn.correct_test}/{nn.total_test}({nn.correct_test / nn.total_test}%)"
)
plt.ylabel("Error")
plt.xlabel("Training_images")
plt.savefig(
    f"./results/learning_rate_{learning_rate}__epochs_{epochs}__res_{nn.correct_test}_of_{nn.total_test}({nn.correct_test / nn.total_test}%)__decay_{decay}__max_no_improve_{max_epochs_without_improvment}.png"
)
plt.show()
