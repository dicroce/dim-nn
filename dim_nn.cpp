// dim-nn
//
// Q: Why is it dim?
// A: Because it's not that bright.
//
// Q: What is it good for?
// A: Learning about neural networks and backpropagation.
//
// Q: What is it not good for?
// A: Anything else.
//
// Q: Will it ever be good for anything else?
// A: Probably not. If I ever learn enough about them I would like to implement a convolutional layer.
//
// Q: What is implemented?
// A: relu, leaky-relu, softmax, dense networks, adam & regular gradient descent.
//
// Q: Is it fast?
// A: No. But it does use std::inner_product() which is something I always wanted to do since I found out it existed.

#include <vector>
#include <array>
#include <numeric>
#include <iostream>
#include <functional>
#include <random>
#include <fstream>
#include <algorithm>
#include <iterator>
#include <vector>
#include <memory>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <unordered_map>
#include "iris.h"

using namespace std;

template<typename T>
struct activation_function
{
    std::function<void(std::vector<T>&)> activation;

    // derivative(x, y, grad): x is the input to the activation and y is its output. On entry grad holds
    // the gradient of the loss with respect to y, on return it holds the gradient with respect to x.
    std::function<void(const std::vector<T>&, const std::vector<T>&, std::vector<T>&)> derivative;
};

template<typename T>
struct activation_functions
{
    inline static const activation_function<T> relu = {
        [](std::vector<T>& x) {
            for (auto& val : x)
                val = (val > T(0)) ? val : T(0);
        },
        [](const std::vector<T>& x, const std::vector<T>& y, std::vector<T>& grad) {
            for (size_t i = 0; i < x.size(); ++i)
                grad[i] *= (x[i] > T(0)) ? T(1) : T(0);
        }
    };

    inline static const activation_function<T> leaky_relu = {
        [](std::vector<T>& x) {
            for (auto& val : x)
                val = (val > T(0)) ? val : T(0.01) * val;
        },
        [](const std::vector<T>& x, const std::vector<T>& y, std::vector<T>& grad) {
            for (size_t i = 0; i < x.size(); ++i)
                grad[i] *= (x[i] > T(0)) ? T(1) : T(0.01);
        }
    };

    inline static const activation_function<T> softmax = {
        [](std::vector<T>& x) {
            T max_val = *std::max_element(x.begin(), x.end());
            std::vector<T> exp_values(x.size());
            T sum_exp = 0;
            for (size_t i = 0; i < x.size(); ++i) {
                exp_values[i] = std::exp(x[i] - max_val);
                sum_exp += exp_values[i];
            }
            for (size_t i = 0; i < x.size(); ++i) {
                x[i] = exp_values[i] / sum_exp;
            }
        },
        [](const std::vector<T>& x, const std::vector<T>& y, std::vector<T>& grad) {
            // Every output depends on every input: dy[j]/dx[i] = y[j] * ((i == j) - y[i]).
            // Summing grad[j] * dy[j]/dx[i] over j simplifies to the following. (With cross-entropy
            // loss this works out to the well known outputs - targets.)
            T dot = std::inner_product(y.begin(), y.end(), grad.begin(), T(0));
            for (size_t i = 0; i < y.size(); ++i)
                grad[i] = y[i] * (grad[i] - dot);
        }
    };
};

template<typename T>
struct loss_function
{
    std::function<T(const std::vector<T>&, const std::vector<T>&)> compute_loss;
    std::function<std::vector<T>(const std::vector<T>&, const std::vector<T>&)> derivative;
};

template<typename T>
struct loss_functions {
    inline static const loss_function<T> mse =
    {
        // MSE Loss
        [](const std::vector<T>& outputs, const std::vector<T>& targets)
        {
            T sum = 0;
            for (size_t i = 0; i < outputs.size(); ++i)
            {
                T diff = outputs[i] - targets[i];
                sum += diff * diff;
            }
            return sum / outputs.size();
        },
        // Derivative of MSE
        [](const std::vector<T>& outputs, const std::vector<T>& targets)
        {
            std::vector<T> result(outputs.size());
            for (size_t i = 0; i < outputs.size(); ++i)
                result[i] = 2 * (outputs[i] - targets[i]) / outputs.size();
            return result;
        }
    };

    inline static const loss_function<T> cross_entropy =
    {
        // Cross-Entropy Loss. min() avoids log(0) and dividing by 0. It has to be far smaller than any
        // realistic output, otherwise the gradient vanishes when the network is confidently wrong.
        [](const std::vector<T>& outputs, const std::vector<T>& targets)
        {
            T sum = 0;
            for (size_t i = 0; i < outputs.size(); ++i)
            {
                sum -= targets[i] * std::log(outputs[i] + std::numeric_limits<T>::min());
            }
            return sum;
        },
        // Derivative of Cross-Entropy Loss
        [](const std::vector<T>& outputs, const std::vector<T>& targets)
        {
            std::vector<T> result(outputs.size());
            for (size_t i = 0; i < outputs.size(); ++i)
                result[i] = -targets[i] / (outputs[i] + std::numeric_limits<T>::min());
            return result;
        }
    };
};

template<typename T>
class layer {
public:
    std::vector<T> _neurons;
    std::vector<T> _unactivated_neurons;
    std::vector<T> _errors;
    std::vector<std::vector<T>> _weights;
    activation_function<T> _activation_func;
    std::vector<T> _inputs; // Store inputs for use in backward pass

    layer(size_t num_neurons, size_t inputs_per_neuron, activation_function<T> activation = activation_functions<T>::relu) :
        _activation_func(activation)
    {
        _neurons.resize(num_neurons);
        _unactivated_neurons.resize(num_neurons);
        _errors.resize(num_neurons);
        _weights.resize(num_neurons);

        for (auto& w : _weights)
        {
            w.resize(inputs_per_neuron + 1); // +1 for bias
            initialize_weights(w, inputs_per_neuron, num_neurons);
        }
    }

    // Weight initialization with fixed seed for reproducibility
    void initialize_weights(std::vector<T>& w, size_t input_size, size_t output_size)
    {
        static std::mt19937 gen(42); // Fixed seed
        T range = std::sqrt(6.0 / (input_size + output_size));
        std::uniform_real_distribution<T> dist(-range, range);

        for (size_t i = 0; i < w.size(); ++i)
            w[i] = dist(gen);
    }

    virtual ~layer() = default;

    virtual void forward(const std::vector<T>& inputs) = 0;
    virtual void backward(const std::vector<T>& inputs, T learningRate) = 0;
    virtual void backward(const std::vector<T>& inputs, T learningRate,
                          std::vector<std::vector<T>>& m, std::vector<std::vector<T>>& v,
                          size_t t, T beta1, T beta2, T epsilon) = 0;
};

template<typename T>
class optimizer {
public:
    virtual ~optimizer() = default;

    virtual void update_weights(std::vector<std::shared_ptr<layer<T>>>& layers, T learning_rate) = 0;
};

template<typename T>
class sgd_optimizer : public optimizer<T> {
public:
    void update_weights(std::vector<std::shared_ptr<layer<T>>>& layers, T learning_rate) override {
        for (size_t idx = 0; idx < layers.size(); ++idx) {
            auto& layer = layers[idx];
            layer->backward(layer->_inputs, learning_rate);
        }
    }
};

template<typename T>
class adam_optimizer : public optimizer<T> {
public:
    adam_optimizer(T beta1 = 0.9, T beta2 = 0.999, T epsilon = 1e-8)
        : _beta1(beta1), _beta2(beta2), _epsilon(epsilon), _t(0)
    {
    }

    void update_weights(std::vector<std::shared_ptr<layer<T>>>& layers, T learning_rate) override {
        ++_t;

        for (size_t idx = 0; idx < layers.size(); ++idx) {
            auto& layer = layers[idx];

            if (_m.find(layer.get()) == _m.end()) {
                _m[layer.get()].resize(layer->_weights.size());
                _v[layer.get()].resize(layer->_weights.size());
                for (size_t i = 0; i < layer->_weights.size(); ++i) {
                    _m[layer.get()][i].resize(layer->_weights[i].size(), 0);
                    _v[layer.get()][i].resize(layer->_weights[i].size(), 0);
                }
            }

            layer->backward(layer->_inputs, learning_rate,
                            _m[layer.get()], _v[layer.get()], _t, _beta1, _beta2, _epsilon);
        }
    }

private:
    T _beta1;
    T _beta2;
    T _epsilon;
    size_t _t;
    std::unordered_map<layer<T>*, std::vector<std::vector<T>>> _m;
    std::unordered_map<layer<T>*, std::vector<std::vector<T>>> _v;
};

template<typename T>
class dense_layer : public layer<T> {
public:
    dense_layer(size_t num_neurons, size_t inputs_per_neuron, activation_function<T> activation = activation_functions<T>::relu) :
        layer<T>(num_neurons, inputs_per_neuron, activation)
    {
    }

    void forward(const std::vector<T>& inputs) override
    {
        this->_inputs = inputs; // Store inputs for backward pass
        for (size_t i = 0; i < this->_neurons.size(); ++i) {
            // Compute the dot product of weights and inputs
            this->_unactivated_neurons[i] = std::inner_product(inputs.begin(), inputs.end(), this->_weights[i].begin(), T(0));
            // Add the bias term
            this->_unactivated_neurons[i] += this->_weights[i].back();
        }
        this->_neurons = this->_unactivated_neurons;
        this->_activation_func.activation(this->_neurons);
    }

    void backward(const std::vector<T>& inputs, T learningRate) override
    {
        for (size_t i = 0; i < this->_neurons.size(); ++i)
        {
            for (size_t j = 0; j < inputs.size(); ++j)
                this->_weights[i][j] -= learningRate * this->_errors[i] * inputs[j];
            this->_weights[i].back() -= learningRate * this->_errors[i]; // Update bias
        }
    }

    void backward(const std::vector<T>& inputs, T learningRate,
                  std::vector<std::vector<T>>& m, std::vector<std::vector<T>>& v,
                  size_t t, T beta1, T beta2, T epsilon) override
    {
        for (size_t i = 0; i < this->_neurons.size(); ++i)
        {
            for (size_t j = 0; j < inputs.size(); ++j)
            {
                T g = this->_errors[i] * inputs[j];
                m[i][j] = beta1 * m[i][j] + (1 - beta1) * g;
                v[i][j] = beta2 * v[i][j] + (1 - beta2) * g * g;

                T m_hat = m[i][j] / (1 - std::pow(beta1, t));
                T v_hat = v[i][j] / (1 - std::pow(beta2, t));

                this->_weights[i][j] -= learningRate * m_hat / (std::sqrt(v_hat) + epsilon);
            }

            // Bias term
            T g = this->_errors[i];
            m[i].back() = beta1 * m[i].back() + (1 - beta1) * g;
            v[i].back() = beta2 * v[i].back() + (1 - beta2) * g * g;

            T m_hat = m[i].back() / (1 - std::pow(beta1, t));
            T v_hat = v[i].back() / (1 - std::pow(beta2, t));

            this->_weights[i].back() -= learningRate * m_hat / (std::sqrt(v_hat) + epsilon);
        }
    }

    // loss_gradient is the gradient of the loss with respect to this layer's outputs
    void calculate_output_errors(const std::vector<T>& loss_gradient)
    {
        this->_errors = loss_gradient;
        this->_activation_func.derivative(this->_unactivated_neurons, this->_neurons, this->_errors);
    }

    void calculate_hidden_errors(const std::vector<T>& next_layer_errors, const std::vector<std::vector<T>>& next_layer_weights)
    {
        for (size_t i = 0; i < this->_neurons.size(); ++i)
        {
            this->_errors[i] = 0;
            for (size_t j = 0; j < next_layer_errors.size(); ++j)
                this->_errors[i] += next_layer_errors[j] * next_layer_weights[j][i];
        }
        this->_activation_func.derivative(this->_unactivated_neurons, this->_neurons, this->_errors);
    }
};

template<typename T = float>
class neural_network {
public:
    neural_network(float learning_rate, loss_function<T> loss_function = loss_functions<T>::mse, std::unique_ptr<optimizer<T>> optimizer = std::make_unique<sgd_optimizer<T>>()) :
        _learning_rate(learning_rate),
        _loss_function(loss_function),
        _optimizer(std::move(optimizer))
    {
    }

    void add_layer(std::shared_ptr<layer<T>> layer) {_layers.push_back(layer);}

    std::vector<T> forward(const std::vector<T>& inputs)
    {
        std::vector<T> layer_input = inputs;
        for (auto& layer : _layers)
        {
            layer->forward(layer_input);
            layer_input = layer->_neurons; // Output of current layer is input to next
        }
        return layer_input; // Output of last layer
    }

    T compute_loss(const std::vector<T>& outputs, const std::vector<T>& targets)
    {
        return _loss_function.compute_loss(outputs, targets);
    }

    void backpropagate(const std::vector<T>& inputs, const std::vector<T>& targets)
    {
        calculate_errors(targets);

        // Update weights using the optimizer
        _optimizer->update_weights(_layers, _learning_rate);
    }

    // Compares the gradients from backpropagation with gradients measured by nudging each weight and
    // watching the loss. Returns the worst relative error, which should be tiny (use T = double).
    // The backpropagation gradients are recovered from a real SGD step with a learning rate of 1, so
    // this tests the weight update as well as the error calculation. The weights are left unchanged.
    T check_gradients(const std::vector<T>& inputs, const std::vector<T>& targets, T nudge = T(1e-6))
    {
        std::vector<std::vector<std::vector<T>>> original;
        for (auto& layer : _layers)
            original.push_back(layer->_weights);

        forward(inputs);
        calculate_errors(targets);
        sgd_optimizer<T>().update_weights(_layers, T(1));

        std::vector<std::vector<std::vector<T>>> stepped;
        for (size_t l = 0; l < _layers.size(); ++l)
        {
            stepped.push_back(_layers[l]->_weights);
            _layers[l]->_weights = original[l];
        }

        T worst = 0;
        for (size_t l = 0; l < _layers.size(); ++l)
        {
            for (size_t i = 0; i < original[l].size(); ++i)
            {
                for (size_t j = 0; j < original[l][i].size(); ++j)
                {
                    T& weight = _layers[l]->_weights[i][j];

                    weight = original[l][i][j] + nudge;
                    T loss_up = compute_loss(forward(inputs), targets);
                    weight = original[l][i][j] - nudge;
                    T loss_down = compute_loss(forward(inputs), targets);
                    weight = original[l][i][j];

                    T measured = (loss_up - loss_down) / (2 * nudge);
                    T backprop = original[l][i][j] - stepped[l][i][j];

                    // The floor keeps rounding noise in near-zero gradients from looking like a big error
                    T scale = std::max(std::abs(measured) + std::abs(backprop), T(1e-3));
                    worst = std::max(worst, std::abs(measured - backprop) / scale);
                }
            }
        }

        return worst;
    }

private:
    void calculate_errors(const std::vector<T>& targets)
    {
        // Calculate errors for output layer
        auto output_layer = std::dynamic_pointer_cast<dense_layer<T>>(_layers.back());
        output_layer->calculate_output_errors(_loss_function.derivative(output_layer->_neurons, targets));

        // Calculate errors for hidden layers
        for (long i = _layers.size() - 2; i >= 0; --i)
        {
            auto layer = std::dynamic_pointer_cast<dense_layer<T>>(_layers[i]);
            auto next_layer = std::dynamic_pointer_cast<dense_layer<T>>(_layers[i + 1]);

            layer->calculate_hidden_errors(next_layer->_errors, next_layer->_weights);
        }
    }

    float _learning_rate;
    std::vector<std::shared_ptr<layer<T>>> _layers;
    loss_function<T> _loss_function;
    std::unique_ptr<optimizer<T>> _optimizer;
};

// Checks backpropagation for one combination of activations and loss. Returns true if the gradients are right.
bool check_network(const char* name, activation_function<double> hidden, activation_function<double> output, loss_function<double> loss)
{
    neural_network<double> nn(0.01f, loss);
    nn.add_layer(std::make_shared<dense_layer<double>>(10, 4, hidden));
    nn.add_layer(std::make_shared<dense_layer<double>>(10, 10, hidden));
    nn.add_layer(std::make_shared<dense_layer<double>>(3, 10, output));

    double worst = 0;
    for (size_t species = 0; species < 3; ++species)
    {
        std::vector<double> targets(3, 0.0);
        targets[species] = 1.0;
        worst = std::max(worst, nn.check_gradients({0.2, 0.6, 0.4, 0.9}, targets));
    }

    bool passed = worst < 1e-5;
    printf("%s: %s, worst relative error: %g\n", passed ? "passed" : "FAILED", name, worst);
    return passed;
}

bool run_gradient_check()
{
    using act = activation_functions<double>;
    using loss = loss_functions<double>;

    bool passed = true;
    passed &= check_network("leaky_relu, softmax, cross_entropy", act::leaky_relu, act::softmax, loss::cross_entropy);
    passed &= check_network("relu, softmax, cross_entropy", act::relu, act::softmax, loss::cross_entropy);
    passed &= check_network("relu, relu, mse", act::relu, act::relu, loss::mse);
    passed &= check_network("leaky_relu, leaky_relu, mse", act::leaky_relu, act::leaky_relu, loss::mse);
    passed &= check_network("leaky_relu, softmax, mse", act::leaky_relu, act::softmax, loss::mse);
    return passed;
}

int main(int argc, char* argv[])
{
    // "dim_nn --check-gradients" verifies backpropagation instead of training
    if (argc > 1 && std::strcmp(argv[1], "--check-gradients") == 0)
        return run_gradient_check() ? 0 : 1;

    // Normalize the input data
    std::vector<float> sepal_lengths, sepal_widths, petal_lengths, petal_widths;
    for (const auto& iris : irises)
    {
        sepal_lengths.push_back(iris.sepal_length);
        sepal_widths.push_back(iris.sepal_width);
        petal_lengths.push_back(iris.petal_length);
        petal_widths.push_back(iris.petal_width);
    }

    auto min_max = [](const std::vector<float>& data) {
        auto [min_it, max_it] = std::minmax_element(data.begin(), data.end());
        return std::make_pair(*min_it, *max_it);
    };

    auto [sl_min, sl_max] = min_max(sepal_lengths);
    auto [sw_min, sw_max] = min_max(sepal_widths);
    auto [pl_min, pl_max] = min_max(petal_lengths);
    auto [pw_min, pw_max] = min_max(petal_widths);

    // Create a neural network
    neural_network<float> nn(0.01, loss_functions<float>::cross_entropy, std::make_unique<adam_optimizer<float>>());

    // Define the network architecture
    auto hiddenLayer1 = std::make_shared<dense_layer<float>>(10, 4, activation_functions<float>::leaky_relu);
    auto hiddenLayer2 = std::make_shared<dense_layer<float>>(10, 10, activation_functions<float>::leaky_relu);
    auto outputLayer = std::make_shared<dense_layer<float>>(3, 10, activation_functions<float>::softmax);

    // Add layers to the network
    nn.add_layer(std::dynamic_pointer_cast<layer<float>>(hiddenLayer1));
    nn.add_layer(std::dynamic_pointer_cast<layer<float>>(hiddenLayer2));
    nn.add_layer(std::dynamic_pointer_cast<layer<float>>(outputLayer));

    // Training parameters
    int numEpochs = 5000;

    // Fixed random seed for reproducibility
    std::default_random_engine rng(42);

    // Train the network
    for (int epoch = 0; epoch < numEpochs; ++epoch)
    {
        float totalLoss = 0.0f;

        // Shuffle the dataset each epoch
        std::shuffle(irises.begin(), irises.end(), rng);

        for (const auto& iris : irises)
        {
            // Normalize the input features
            std::vector<float> inputs = {
                (iris.sepal_length - sl_min) / (sl_max - sl_min),
                (iris.sepal_width - sw_min) / (sw_max - sw_min),
                (iris.petal_length - pl_min) / (pl_max - pl_min),
                (iris.petal_width - pw_min) / (pw_max - pw_min)
            };

            // Prepare the expected output (one-hot encoded)
            std::vector<float> expectedOutput(3, 0.0f);
            int speciesIndex = static_cast<int>(iris.species) - 1;
            expectedOutput[speciesIndex] = 1.0f;

            // Forward pass
            auto outputs = nn.forward(inputs);

            // Calculate loss
            auto loss = nn.compute_loss(outputs, expectedOutput);
            totalLoss += loss;

            // Backward pass
            nn.backpropagate(inputs, expectedOutput);
        }

        // Print the average loss for every 100 epochs
        if ((epoch + 1) % 100 == 0)
        {
            float avgLoss = totalLoss / irises.size();
            printf("Epoch: %d, Loss: %.4f\n", epoch + 1, avgLoss);
        }
    }

    // Test the trained network
    for (const auto& iris : irises)
    {
        // Normalize the input features
        std::vector<float> inputs = {
            (iris.sepal_length - sl_min) / (sl_max - sl_min),
            (iris.sepal_width - sw_min) / (sw_max - sw_min),
            (iris.petal_length - pl_min) / (pl_max - pl_min),
            (iris.petal_width - pw_min) / (pw_max - pw_min)
        };

        // Forward pass
        auto outputs = nn.forward(inputs);

        // Find the predicted class
        auto max_it = std::max_element(outputs.begin(), outputs.end());
        int predicted_class = std::distance(outputs.begin(), max_it) + 1;

        // Print the results
        printf("Actual species: %d, Predicted species: %d, Probabilities: ", static_cast<int>(iris.species), predicted_class);
        for (const auto& prob : outputs)
        {
            printf("%.4f ", prob);
        }
        printf("\n");
    }

    return 0;
}
