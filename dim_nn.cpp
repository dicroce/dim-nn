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
// A: This used to say "Probably not. If I ever learn enough about them I would like to implement a
//    convolutional layer." Well, it has one now, and it recognizes photos. Sometimes.
//
// Q: What is implemented?
// A: relu, leaky-relu, softmax, dense, convolutional and max pooling layers, adam & regular gradient descent.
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
#include <stdexcept>
#include <unordered_map>
#include <chrono>
#include <execution>
#include <filesystem>
#include <limits>
#include <string>
#include "iris.h"
#include "cifar10.h"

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
    std::vector<std::vector<T>> _weight_gradients; // Same shape as _weights
    activation_function<T> _activation_func;
    std::vector<T> _inputs; // Store inputs for use in backward pass

    // Every row of weights has weights_per_row weights followed by a bias. In a dense layer there is one
    // row per output. In a convolutional layer many outputs share a row, so there are fewer rows.
    // fan_out is the number of outputs each input affects, it is used to pick the initial weights.
    layer(size_t num_outputs, size_t num_weight_rows, size_t weights_per_row, size_t fan_out, activation_function<T> activation) :
        _activation_func(activation)
    {
        _neurons.resize(num_outputs);
        _unactivated_neurons.resize(num_outputs);
        _errors.resize(num_outputs);
        _weights.resize(num_weight_rows);

        for (auto& w : _weights)
        {
            w.resize(weights_per_row + 1); // +1 for bias
            initialize_weights(w, weights_per_row, fan_out);
        }

        _weight_gradients = _weights; // Only for the shape, the values are replaced during training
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

    // Makes a copy of the layer, whatever type it really is.
    virtual std::shared_ptr<layer<T>> clone() const = 0;

    virtual void forward(const std::vector<T>& inputs) = 0;

    // Takes the gradient of the loss with respect to this layer's outputs and stores the
    // result in _errors. Returns the gradient with respect to this layer's inputs, which are the outputs
    // of the layer before it. This way no layer needs to know what kind of layer its neighbors are.
    virtual std::vector<T> calculate_errors(const std::vector<T>& output_gradient) = 0;

    // Fills _weight_gradients using _errors and _inputs. The optimizers do the rest.
    virtual void calculate_weight_gradients() = 0;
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
        for (auto& layer : layers) {
            for (size_t i = 0; i < layer->_weights.size(); ++i) {
                for (size_t j = 0; j < layer->_weights[i].size(); ++j)
                    layer->_weights[i][j] -= learning_rate * layer->_weight_gradients[i][j];
            }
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

        // m and v start at zero, these correct for that
        const double m_correction = 1 - std::pow(_beta1, _t);
        const double v_correction = 1 - std::pow(_beta2, _t);

        for (auto& layer : layers) {
            auto& m = _m[layer.get()];
            auto& v = _v[layer.get()];

            if (m.empty()) {
                for (auto& w : layer->_weights) {
                    m.emplace_back(w.size(), T(0));
                    v.emplace_back(w.size(), T(0));
                }
            }

            for (size_t i = 0; i < layer->_weights.size(); ++i) {
                for (size_t j = 0; j < layer->_weights[i].size(); ++j) {
                    T g = layer->_weight_gradients[i][j];
                    m[i][j] = _beta1 * m[i][j] + (1 - _beta1) * g;
                    v[i][j] = _beta2 * v[i][j] + (1 - _beta2) * g * g;

                    T m_hat = m[i][j] / m_correction;
                    T v_hat = v[i][j] / v_correction;

                    layer->_weights[i][j] -= learning_rate * m_hat / (std::sqrt(v_hat) + _epsilon);
                }
            }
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
        layer<T>(num_neurons, num_neurons, inputs_per_neuron, num_neurons, activation)
    {
    }

    std::shared_ptr<layer<T>> clone() const override {return std::make_shared<dense_layer<T>>(*this);}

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

    std::vector<T> calculate_errors(const std::vector<T>& output_gradient) override
    {
        this->_errors = output_gradient;
        this->_activation_func.derivative(this->_unactivated_neurons, this->_neurons, this->_errors);

        // Each input feeds every neuron, so its gradient is the sum of their errors times its weights
        std::vector<T> input_gradient(this->_inputs.size(), T(0));
        for (size_t i = 0; i < input_gradient.size(); ++i)
        {
            for (size_t j = 0; j < this->_errors.size(); ++j)
                input_gradient[i] += this->_errors[j] * this->_weights[j][i];
        }
        return input_gradient;
    }

    void calculate_weight_gradients() override
    {
        for (size_t i = 0; i < this->_neurons.size(); ++i)
        {
            for (size_t j = 0; j < this->_inputs.size(); ++j)
                this->_weight_gradients[i][j] = this->_errors[i] * this->_inputs[j];
            this->_weight_gradients[i].back() = this->_errors[i]; // Bias, its input is always 1
        }
    }
};

// A convolutional layer.
//
// THE IDEA
//
// In a dense layer every neuron looks at every input, and every neuron has its own weights. For images
// that is wasteful: a neuron that learns to spot an edge in the top left corner knows nothing about
// edges anywhere else. A convolutional layer changes two things:
//
//   1. Each neuron only looks at a small patch of the image (3x3 pixels, say).
//   2. Neurons looking at different patches share the same weights.
//
// The shared set of weights is called a filter. You can picture one filter sliding over the image,
// asking "is my pattern here?" at every position. The answers form a new image, called a feature map,
// that is bright wherever the pattern was found.
//
// AN EXAMPLE
//
// A 2x2 filter sliding over a 3x3 image has 4 positions, so it makes a 2x2 feature map:
//
//      image         filter       feature map
//
//     1  2  3         1  0           6   8
//     4  5  6         0  1          12  14
//     7  8  9
//
//     top left:      1*1 + 2*0 + 4*0 + 5*1 =  6
//     top right:     2*1 + 3*0 + 5*0 + 6*1 =  8
//     bottom left:   4*1 + 5*0 + 7*0 + 8*1 = 12
//     bottom right:  5*1 + 6*0 + 8*0 + 9*1 = 14
//
// (Then, just like in a dense layer, the bias is added and the activation function is applied.)
//
// CHANNELS
//
// A color image is really 3 images: red, green and blue. These are called channels. A filter looks at
// the same patch in all channels at once, so a "3x3" filter on a color image really has 3*3*3 = 27
// weights, plus one bias. It still produces a single number at each position.
//
// One filter finds one pattern, so a layer has several. Each filter makes its own feature map, and
// those maps are the channels of this layer's output. With 16 filters the next layer sees a 16 channel
// image, and its filters look for patterns in the patterns.
//
// PADDING
//
// In the example the output is smaller than the input, because the filter can't hang over the edge.
// Padding pretends there is a border of zeros around the image so that it can. With a 3x3 filter, a
// padding of 1 makes the output the same size as the input.
//
// MEMORY LAYOUT
//
// Images are stored in flat vectors: all of channel 0, then all of channel 1, and so on. Within a
// channel the pixels go row by row. CIFAR-10 files already store their images this way. The output uses
// the same layout, so it can feed another conv_layer, or a dense_layer, directly.
//
// _weights has one row per filter. Each row has the same layout as a tiny image, with the bias at the end.
template<typename T>
class conv_layer : public layer<T> {
public:
    // For example, 16 filters of 3x3 on a 32x32 color image, keeping the size at 32x32:
    //
    //     conv_layer<float>(3, 32, 32, 16, 3, 1, activation_functions<float>::leaky_relu)
    //
    // That has 16 * (3*3*3 + 1) = 448 weights. A dense layer with as many inputs (3072) and outputs
    // (16384) would have over 50 million.
    conv_layer(size_t input_channels, size_t input_height, size_t input_width,
               size_t num_filters, size_t filter_size, size_t padding = 0,
               activation_function<T> activation = activation_functions<T>::relu) :
        layer<T>(num_filters * output_size(input_height, filter_size, padding) * output_size(input_width, filter_size, padding),
                 num_filters,                                // One row of weights per filter, NOT per output
                 input_channels * filter_size * filter_size, // How many inputs each output looks at
                 num_filters * filter_size * filter_size,    // How many outputs each input affects (ignoring the edges)
                 activation),
        _input_channels(input_channels),
        _input_height(input_height),
        _input_width(input_width),
        _num_filters(num_filters),
        _filter_size(filter_size),
        _padding(padding),
        _output_height(output_size(input_height, filter_size, padding)),
        _output_width(output_size(input_width, filter_size, padding))
    {
    }

    std::shared_ptr<layer<T>> clone() const override {return std::make_shared<conv_layer<T>>(*this);}

    // The shape of the output, which is what the next layer needs to know about its input.
    // The number of output channels is the number of filters.
    size_t output_height() const {return _output_height;}
    size_t output_width() const {return _output_width;}

    // FORWARD: calculate the outputs.
    //
    // Each output is the sum of (weight * input) over its patch, plus the bias.
    void forward(const std::vector<T>& inputs) override
    {
        if (inputs.size() != _input_channels * _input_height * _input_width)
            throw std::runtime_error("conv_layer got an input of the wrong size.");

        this->_inputs = inputs; // Needed later by calculate_weight_gradients()

        // Start every output at its filter's bias. All outputs in a feature map share the same one.
        size_t outputs_per_filter = _output_height * _output_width;
        for (size_t output = 0; output < this->_neurons.size(); ++output)
            this->_unactivated_neurons[output] = this->_weights[output / outputs_per_filter].back();

        // Then add up weight * input over all connections.
        for_each_connection([&](size_t output, size_t filter, size_t weight, size_t input) {
            this->_unactivated_neurons[output] += this->_weights[filter][weight] * inputs[input];
        });

        this->_neurons = this->_unactivated_neurons;
        this->_activation_func.activation(this->_neurons);
    }

    // BACKWARD, PART 1: work out how much each output, and then each input, affected the loss.
    //
    // output_gradient says how the loss changes when one of our outputs changes. The activation
    // function's derivative takes that back to before the activation, which gives us _errors.
    //
    // Now for the inputs. An input reaches the loss through every output whose patch it was in, and
    // each of those connections carries (error * weight) back to it. So we add those up. Note that this
    // is the forward pass with the direction reversed: there inputs were spread over the outputs using
    // the weights, here errors are spread over the inputs using the same weights.
    std::vector<T> calculate_errors(const std::vector<T>& output_gradient) override
    {
        this->_errors = output_gradient;
        this->_activation_func.derivative(this->_unactivated_neurons, this->_neurons, this->_errors);

        std::vector<T> input_gradient(this->_inputs.size(), T(0));
        for_each_connection([&](size_t output, size_t filter, size_t weight, size_t input) {
            input_gradient[input] += this->_errors[output] * this->_weights[filter][weight];
        });
        return input_gradient;
    }

    // BACKWARD, PART 2: work out how much each weight affected the loss.
    //
    // In a dense layer a weight is used once, so its gradient is simply (error * input). Here the same
    // weight is used at every position of the filter. Changing it changes all of those outputs, so its
    // gradient is the SUM of (error * input) over all the places it was used.
    //
    // That sum is the whole cost of sharing weights, and it is also why sharing works so well: every
    // position in the image helps to teach the same filter.
    void calculate_weight_gradients() override
    {
        // We are about to add things up, so clear what is left from the previous training step.
        for (auto& row : this->_weight_gradients)
            std::fill(row.begin(), row.end(), T(0));

        for_each_connection([&](size_t output, size_t filter, size_t weight, size_t input) {
            this->_weight_gradients[filter][weight] += this->_errors[output] * this->_inputs[input];
        });

        // The bias is shared as well, so it is also a sum. Its input is always 1.
        size_t outputs_per_filter = _output_height * _output_width;
        for (size_t output = 0; output < this->_errors.size(); ++output)
            this->_weight_gradients[output / outputs_per_filter].back() += this->_errors[output];
    }

private:
    // A connection is one input feeding one output through one weight. This visits all of them, calling
    //
    //     visit(output, filter, weight, input)
    //
    // where output is an index into _neurons (and _errors), input is an index into _inputs, and
    // _weights[filter][weight] is the weight between them.
    //
    // This is the heart of the layer. Forward and both backward steps need exactly the same connections,
    // and only differ in what they do with them:
    //
    //     forward:           output          += weight * input
    //     input gradient:    input gradient  += error  * weight
    //     weight gradient:   weight gradient += error  * input
    //
    // A dense layer does the same three things. It just has a connection from every input to every
    // output, and a separate weight for each one.
    template<typename F>
    void for_each_connection(F visit) const
    {
        // Pick an output: a filter, and a position for it on the image...
        for (size_t filter = 0; filter < _num_filters; ++filter)
        for (size_t out_y = 0; out_y < _output_height; ++out_y)
        for (size_t out_x = 0; out_x < _output_width; ++out_x)
        {
            size_t output = (filter * _output_height + out_y) * _output_width + out_x;

            // ...then go over the patch of the image that is under the filter.
            for (size_t channel = 0; channel < _input_channels; ++channel)
            for (size_t filter_y = 0; filter_y < _filter_size; ++filter_y)
            for (size_t filter_x = 0; filter_x < _filter_size; ++filter_x)
            {
                // The position in the padded image, where the real image starts at (_padding, _padding).
                size_t padded_y = out_y + filter_y;
                size_t padded_x = out_x + filter_x;

                // Skip the padding. Those inputs are 0, so they add nothing to the output. There is also
                // no real input there to send a gradient to, and error * 0 adds nothing to the weight.
                if (padded_y < _padding || padded_y >= _padding + _input_height ||
                    padded_x < _padding || padded_x >= _padding + _input_width)
                    continue;

                size_t in_y = padded_y - _padding;
                size_t in_x = padded_x - _padding;

                // See MEMORY LAYOUT above. Both of these are "channel, then row, then column".
                size_t input = (channel * _input_height + in_y) * _input_width + in_x;
                size_t weight = (channel * _filter_size + filter_y) * _filter_size + filter_x;

                visit(output, filter, weight, input);
            }
        }
    }

    // How many positions a filter has along one side of the image. An image of 5 with a filter of 3:
    //
    //     [x x x] . .
    //      . [x x x] .        5 - 3 + 1 = 3 positions
    //      . . [x x x]
    //
    // Padding adds to both ends, so it makes the image 2 * padding larger.
    static size_t output_size(size_t input_size, size_t filter_size, size_t padding)
    {
        size_t padded_size = input_size + 2 * padding;
        if (filter_size == 0 || filter_size > padded_size)
            throw std::runtime_error("The filter of a conv_layer has to fit in its (padded) input.");
        return padded_size - filter_size + 1;
    }

    size_t _input_channels;
    size_t _input_height;
    size_t _input_width;
    size_t _num_filters;
    size_t _filter_size;
    size_t _padding;
    size_t _output_height;
    size_t _output_width;
};

// A max pooling layer.
//
// THE IDEA
//
// A pooling layer shrinks an image. It cuts the image into small blocks, usually 2x2, and keeps only the
// largest number in each block. The rest are thrown away.
//
// That sounds destructive, but think about what the numbers mean. After a convolutional layer, each one
// says how strongly a filter's pattern was found at that position. So the largest number in a block
// answers the question "was the pattern found anywhere around here?" We keep that answer, and only lose
// exactly where in the block it was. That helps in three ways:
//
//   1. There is less to calculate. Halving the width and height leaves a quarter of the numbers, so a
//      dense_layer that comes next needs about a quarter of the weights.
//   2. The next filters see more. A 3x3 filter after 2x2 pooling covers a 6x6 area of the image before
//      it. That is how later layers can find bigger things: edges, then corners, then wheels...
//   3. Small shifts matter less. If a pattern moves by a pixel but stays in the same block, the output
//      is the same.
//
// AN EXAMPLE
//
// Pooling a 4x4 image with 2x2 blocks makes a 2x2 image:
//
//        image              output
//
//     1  3 | 2  0
//     5  4 | 1  1           5  2
//     -----+-----           7  9
//     0  7 | 9  8
//     2  6 | 3  4
//
// Unlike the patches of a convolutional layer, the blocks don't overlap.
//
// CHANNELS
//
// Every channel is pooled on its own, so 16 channels go in and 16 come out. (A convolutional filter
// does mix the channels.) The memory layout is the same as in conv_layer.
//
// WHAT IT LEARNS
//
// Nothing! There are no weights, because "take the largest" has nothing to adjust. But it still has a job
// in the backward pass: the layers before it can only learn if it passes the gradient on to them.
template<typename T>
class max_pool_layer : public layer<T> {
public:
    // The input is described by the first three. For example, to pool the output of a conv_layer called
    // conv that has 16 filters:
    //
    //     max_pool_layer<float>(16, conv.output_height(), conv.output_width())
    //
    // If the input can't be divided evenly into blocks, the rows and columns left over at the bottom and
    // right are ignored. A 5x5 image pooled with 2x2 blocks gives a 2x2 output.
    max_pool_layer(size_t channels, size_t input_height, size_t input_width, size_t pool_size = 2) :
        layer<T>(channels * output_size(input_height, pool_size) * output_size(input_width, pool_size),
                 0, 0, 0,                        // No weights
                 activation_functions<T>::relu), // Never used, but every layer has one
        _channels(channels),
        _input_height(input_height),
        _input_width(input_width),
        _pool_size(pool_size),
        _output_height(output_size(input_height, pool_size)),
        _output_width(output_size(input_width, pool_size)),
        _winners(this->_neurons.size())
    {
    }

    std::shared_ptr<layer<T>> clone() const override {return std::make_shared<max_pool_layer<T>>(*this);}

    // The shape of the output, which is what the next layer needs to know about its input.
    // The number of channels stays the same.
    size_t output_height() const {return _output_height;}
    size_t output_width() const {return _output_width;}

    // FORWARD: find the largest input in each block.
    //
    // We also write down WHERE we found it, in _winners. The output doesn't need that, but the backward
    // pass does.
    void forward(const std::vector<T>& inputs) override
    {
        if (inputs.size() != _channels * _input_height * _input_width)
            throw std::runtime_error("max_pool_layer got an input of the wrong size.");

        this->_inputs = inputs;

        // Every output has its own block, so go over the outputs...
        for (size_t channel = 0; channel < _channels; ++channel)
        for (size_t out_y = 0; out_y < _output_height; ++out_y)
        for (size_t out_x = 0; out_x < _output_width; ++out_x)
        {
            // ...and find the top left corner of the block. Here is the difference with a convolutional
            // layer: when out_x goes up by 1 the block moves by its whole size, not by 1 pixel.
            size_t block_y = out_y * _pool_size;
            size_t block_x = out_x * _pool_size;

            // Look for the largest input, starting with the one in the top left corner as the best so far.
            size_t winner = input_index(channel, block_y, block_x);
            for (size_t y = 0; y < _pool_size; ++y)
            for (size_t x = 0; x < _pool_size; ++x)
            {
                size_t candidate = input_index(channel, block_y + y, block_x + x);
                if (inputs[candidate] > inputs[winner])
                    winner = candidate;
            }

            size_t output = (channel * _output_height + out_y) * _output_width + out_x;
            this->_neurons[output] = inputs[winner];
            _winners[output] = winner;
        }
    }

    // BACKWARD: pass the gradient on to the inputs that won.
    //
    // As always the question is: if I nudge this input a little, what happens to the loss?
    //
    //   - The winner of a block IS the output. Nudge it and the output moves by the same amount, so it
    //     gets the output's gradient, unchanged.
    //   - The others were thrown away. Nudge one a little and it still isn't the largest, so the output
    //     doesn't change and neither does the loss. Their gradient is 0.
    //
    // With the example above, and made up gradients for the 4 outputs:
    //
    //     output gradient        input gradient
    //
    //                             0    0  | 0.2   0
    //       0.1   0.2            0.1   0  |  0    0
    //       0.3   0.4            ---------+---------
    //                             0   0.3 | 0.4   0
    //                             0    0  |  0    0
    //
    // So the layer before this one is only corrected for the values that made it through. That is fair,
    // because the others had no influence on the answer this time. With another image, other positions
    // win and get their turn.
    std::vector<T> calculate_errors(const std::vector<T>& output_gradient) override
    {
        // There is no activation function, so there is no derivative to apply here.
        this->_errors = output_gradient;

        std::vector<T> input_gradient(this->_inputs.size(), T(0)); // Everyone starts as a loser
        for (size_t output = 0; output < _winners.size(); ++output)
            input_gradient[_winners[output]] = this->_errors[output];
        return input_gradient;
    }

    // No weights, so there is nothing to do. The optimizers skip this layer for the same reason.
    void calculate_weight_gradients() override
    {
    }

private:
    // The position in the flat input vector: channel, then row, then column.
    size_t input_index(size_t channel, size_t y, size_t x) const
    {
        return (channel * _input_height + y) * _input_width + x;
    }

    // How many whole blocks fit along one side of the image. Integer division drops the leftovers.
    static size_t output_size(size_t input_size, size_t pool_size)
    {
        if (pool_size == 0 || pool_size > input_size)
            throw std::runtime_error("The blocks of a max_pool_layer have to fit in its input.");
        return input_size / pool_size;
    }

    size_t _channels;
    size_t _input_height;
    size_t _input_width;
    size_t _pool_size;
    size_t _output_height;
    size_t _output_width;
    std::vector<size_t> _winners; // For each output, the index of the input it came from
};

// Something to learn from: an input, and the output we would like the network to give for it.
template<typename T>
struct training_example
{
    std::vector<T> inputs;
    std::vector<T> targets;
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
        return forward(_layers, inputs);
    }

    // Does the same as forward(), but works on a copy of the layers. The network itself doesn't change, so
    // this can safely be called from several threads at once.
    std::vector<T> predict(const std::vector<T>& inputs) const
    {
        return forward(clone_layers(), inputs);
    }

    T compute_loss(const std::vector<T>& outputs, const std::vector<T>& targets) const
    {
        return _loss_function.compute_loss(outputs, targets);
    }

    void backpropagate(const std::vector<T>& inputs, const std::vector<T>& targets)
    {
        calculate_gradients(_layers, targets);

        // Update weights using the optimizer
        _optimizer->update_weights(_layers, _learning_rate);
    }

    // Trains on a mini-batch: all training_examples from first up to last. Returns their average loss.
    //
    // WHY BATCHES?
    //
    // backpropagate() changes the weights after every single example. That works, but one example is a poor
    // guide. After a photo of a red car every weight moves a little towards "red things are cars", and the
    // next photo has to undo it. Here we ask every example in the batch how it would like the weights to
    // change, and take one step in the average direction. The quirks of single examples mostly cancel out,
    // and what they have in common remains.
    //
    // It is also a chance to go faster. Within a batch the weights don't change, so no example has to wait
    // for another one, and they can all be done at the same time.
    //
    // HOW THE THREADS WORK
    //
    // There are none to be seen! std::transform calls a function on every element of a range and stores the
    // results. Since C++17 you can pass it std::execution::par, which means "the calls don't depend on each
    // other, so feel free to do them in parallel". The standard library takes care of the threads.
    //
    // It is up to us that the calls really are independent. A layer remembers things between forward and
    // backward (_inputs, _neurons, _errors), so two threads can't share one. That is why every example gets
    // its own copy of the layers. Copying sounds slow, but it is little work compared to the training.
    //
    // (std::transform_reduce could do both steps below at once. In fact it is the parallel version of
    // std::inner_product. But it may add things up in any order, and with floating point numbers the order
    // changes the rounding. Then every run would give slightly different results.)
    template<typename Iterator>
    T train_batch(Iterator first, Iterator last)
    {
        // Step 1, in parallel: calculate the gradients for every example.
        std::vector<example_result> results(std::distance(first, last));
        if (results.empty())
            return T(0);

        auto process = [this](const training_example<T>& example) {return process_example(example);};
#ifdef __cpp_lib_execution
        std::transform(std::execution::par, first, last, results.begin(), process);
#else
        std::transform(first, last, results.begin(), process); // This standard library has no parallel version
#endif

        // Step 2: average them. The optimizer can't tell the result from the gradients of a single example.
        T total_loss = 0;
        for (const auto& result : results)
            total_loss += result.loss;

        for (size_t l = 0; l < _layers.size(); ++l)
        {
            auto& average = _layers[l]->_weight_gradients;
            for (size_t i = 0; i < average.size(); ++i)
            {
                std::fill(average[i].begin(), average[i].end(), T(0));
                for (const auto& result : results)
                    std::transform(average[i].begin(), average[i].end(), result.gradients[l][i].begin(), average[i].begin(), std::plus<T>());
                for (auto& gradient : average[i])
                    gradient /= results.size();
            }
        }

        // Step 3: one step for the whole batch.
        _optimizer->update_weights(_layers, _learning_rate);

        return total_loss / results.size();
    }

    // Compares the gradients from backpropagation with gradients measured by nudging each weight and
    // watching the loss. Returns the worst relative error, which should be tiny (use T = double).
    // The weights are left unchanged.
    T check_gradients(const std::vector<T>& inputs, const std::vector<T>& targets, T nudge = T(1e-6))
    {
        forward(inputs);
        calculate_gradients(_layers, targets);

        T worst = 0;
        for (auto& layer : _layers)
        {
            for (size_t i = 0; i < layer->_weights.size(); ++i)
            {
                for (size_t j = 0; j < layer->_weights[i].size(); ++j)
                {
                    T& weight = layer->_weights[i][j];
                    const T original = weight;

                    weight = original + nudge;
                    T loss_up = compute_loss(forward(inputs), targets);
                    weight = original - nudge;
                    T loss_down = compute_loss(forward(inputs), targets);
                    weight = original;

                    T measured = (loss_up - loss_down) / (2 * nudge);
                    T backprop = layer->_weight_gradients[i][j];

                    // The floor keeps rounding noise in near-zero gradients from looking like a big error
                    T scale = std::max(std::abs(measured) + std::abs(backprop), T(1e-3));
                    worst = std::max(worst, std::abs(measured - backprop) / scale);
                }
            }
        }

        return worst;
    }

    // Writes all weights to a text file, so that a trained network can be used again later. Go ahead and open
    // it in an editor! The file looks like this:
    //
    //     dim-nn-weights 1         the kind of file, and the version of the format
    //     5                        the number of layers
    //     16 28                    layer 1 has 16 rows of 28 weights (the last one in a row is the bias)
    //     0.0123 -0.456 ...        the 16 rows
    //     0 0                      layer 2 has no weights, it must be a pooling layer
    //     ...
    //
    // Only the weights are saved. The code that loads them has to add the same layers first.
    void save(const std::string& path) const
    {
        // Write to a temporary file and rename it at the end. If something goes wrong halfway, like a full
        // disk, the previous file is still there.
        const std::string temp_path = path + ".tmp";
        {
            std::ofstream file(temp_path);

            // max_digits10 is the number of digits needed to get exactly the same number back when reading
            file.precision(std::numeric_limits<T>::max_digits10);

            file << "dim-nn-weights 1\n" << _layers.size() << "\n";
            for (const auto& layer : _layers)
            {
                const auto& weights = layer->_weights;
                file << weights.size() << " " << (weights.empty() ? 0 : weights[0].size()) << "\n";
                for (const auto& row : weights)
                {
                    // An ostream_iterator makes a file look like a container, so std::copy can write to it
                    std::copy(row.begin(), row.end(), std::ostream_iterator<T>(file, " "));
                    file << "\n";
                }
            }

            file.close(); // Writes what is still in memory, which can fail too
            if (!file)
                throw std::runtime_error("Unable to write " + temp_path);
        }
        std::filesystem::rename(temp_path, path);
    }

    // Reads weights written by save(). The network must have the same layers as the one that was saved. If
    // anything is wrong with the file this throws, and the network keeps the weights it had.
    //
    // You can continue training afterwards, but the optimizer starts fresh: Adam's running averages are not
    // in the file.
    void load(const std::string& path)
    {
        std::ifstream file(path);
        if (!file)
            throw std::runtime_error("Unable to open " + path);

        std::string kind;
        int version = 0;
        size_t num_layers = 0;
        file >> kind >> version >> num_layers;
        if (!file || kind != "dim-nn-weights" || version != 1)
            throw std::runtime_error(path + " is not a dim-nn weights file.");
        if (num_layers != _layers.size())
            throw std::runtime_error(path + " is for a network with a different number of layers.");

        std::vector<std::vector<std::vector<T>>> loaded;
        for (const auto& layer : _layers)
        {
            auto weights = layer->_weights; // The right shape, the values are replaced below

            size_t num_rows = 0, row_size = 0;
            file >> num_rows >> row_size;
            if (file && (num_rows != weights.size() || row_size != (weights.empty() ? 0 : weights[0].size())))
                throw std::runtime_error(path + " is for a network with different layers.");

            // Not std::copy_n with an istream_iterator, tempting as it is: that isn't allowed to read past the
            // end, so it can crash on a file that was cut short. After a failure >> simply does nothing.
            for (auto& row : weights)
                for (auto& weight : row)
                    file >> weight;

            if (!file)
                throw std::runtime_error(path + " is damaged or incomplete.");
            loaded.push_back(std::move(weights));
        }

        // Everything was fine, so now it is safe to change the network
        for (size_t l = 0; l < _layers.size(); ++l)
            _layers[l]->_weights = std::move(loaded[l]);
    }

private:
    using layer_list = std::vector<std::shared_ptr<layer<T>>>;

    // What train_batch() needs to know about one example
    struct example_result
    {
        T loss = 0;
        std::vector<std::vector<std::vector<T>>> gradients; // The _weight_gradients of every layer
    };

    // Runs on several threads at once, so it must not change the network. The const makes sure of that.
    example_result process_example(const training_example<T>& example) const
    {
        layer_list layers = clone_layers();

        example_result result;
        result.loss = compute_loss(forward(layers, example.inputs), example.targets);

        calculate_gradients(layers, example.targets);
        for (auto& layer : layers)
            result.gradients.push_back(std::move(layer->_weight_gradients));

        return result;
    }

    layer_list clone_layers() const
    {
        layer_list copies;
        for (const auto& layer : _layers)
            copies.push_back(layer->clone());
        return copies;
    }

    static std::vector<T> forward(const layer_list& layers, const std::vector<T>& inputs)
    {
        std::vector<T> layer_input = inputs;
        for (auto& layer : layers)
        {
            layer->forward(layer_input);
            layer_input = layer->_neurons; // Output of current layer is input to next
        }
        return layer_input; // Output of last layer
    }

    void calculate_gradients(const layer_list& layers, const std::vector<T>& targets) const
    {
        // Start with the gradient of the loss, then let each layer pass it back to the one before it
        std::vector<T> gradient = _loss_function.derivative(layers.back()->_neurons, targets);
        for (size_t i = layers.size(); i-- > 0;)
        {
            gradient = layers[i]->calculate_errors(gradient);
            layers[i]->calculate_weight_gradients();
        }
    }

    float _learning_rate;
    std::vector<std::shared_ptr<layer<T>>> _layers;
    loss_function<T> _loss_function;
    std::unique_ptr<optimizer<T>> _optimizer;
};

// Checks backpropagation for a network with 3 outputs. Returns true if the gradients are right.
bool check_network(const char* name, neural_network<double>& nn, const std::vector<double>& inputs)
{
    double worst = 0;
    for (size_t species = 0; species < 3; ++species)
    {
        std::vector<double> targets(3, 0.0);
        targets[species] = 1.0;
        worst = std::max(worst, nn.check_gradients(inputs, targets));
    }

    bool passed = worst < 1e-5;
    printf("%s: %s, worst relative error: %g\n", passed ? "passed" : "FAILED", name, worst);
    return passed;
}

bool check_dense_network(const char* name, activation_function<double> hidden, activation_function<double> output, loss_function<double> loss)
{
    neural_network<double> nn(0.01f, loss);
    nn.add_layer(std::make_shared<dense_layer<double>>(10, 4, hidden));
    nn.add_layer(std::make_shared<dense_layer<double>>(10, 10, hidden));
    nn.add_layer(std::make_shared<dense_layer<double>>(3, 10, output));
    return check_network(name, nn, {0.2, 0.6, 0.4, 0.9});
}

// Two convolutional layers, one with padding and one without, on a small 2 channel image. The image isn't
// square, so that mixing up the width and height somewhere would be noticed.
bool check_conv_network(const char* name, activation_function<double> hidden)
{
    auto conv1 = std::make_shared<conv_layer<double>>(2, 5, 4, 3, 3, 1, hidden);
    auto conv2 = std::make_shared<conv_layer<double>>(3, conv1->output_height(), conv1->output_width(), 2, 3, 0, hidden);
    auto output = std::make_shared<dense_layer<double>>(3, conv2->_neurons.size(), activation_functions<double>::softmax);

    neural_network<double> nn(0.01f, loss_functions<double>::cross_entropy);
    nn.add_layer(conv1);
    nn.add_layer(conv2);
    nn.add_layer(output);

    std::vector<double> image(2 * 5 * 4);
    for (size_t i = 0; i < image.size(); ++i)
        image[i] = std::sin(double(i + 1)); // Any values will do, as long as they are all different

    return check_network(name, nn, image);
}

// Max pooling between two convolutional layers. It has no weights to check itself, but the weights of the
// first layer only get the right gradients if the pooling layer passes them back correctly. The 7x4 image
// has a row left over after pooling, to check that as well.
bool check_pool_network(const char* name, activation_function<double> hidden)
{
    auto conv1 = std::make_shared<conv_layer<double>>(2, 7, 4, 3, 3, 1, hidden);
    auto pool = std::make_shared<max_pool_layer<double>>(3, conv1->output_height(), conv1->output_width());
    // Plenty of filters, because with only a few relu can output nothing but zeros. Then no gradient would get
    // through to the pooling layer and the check would pass without testing it.
    auto conv2 = std::make_shared<conv_layer<double>>(3, pool->output_height(), pool->output_width(), 8, 2, 0, hidden);
    auto output = std::make_shared<dense_layer<double>>(3, conv2->_neurons.size(), activation_functions<double>::softmax);

    neural_network<double> nn(0.01f, loss_functions<double>::cross_entropy);
    nn.add_layer(conv1);
    nn.add_layer(pool);
    nn.add_layer(conv2);
    nn.add_layer(output);

    std::vector<double> image(2 * 7 * 4);
    for (size_t i = 0; i < image.size(); ++i)
        image[i] = std::sin(double(i + 1));

    return check_network(name, nn, image);
}

bool run_gradient_check()
{
    using act = activation_functions<double>;
    using loss = loss_functions<double>;

    bool passed = true;
    passed &= check_dense_network("leaky_relu, softmax, cross_entropy", act::leaky_relu, act::softmax, loss::cross_entropy);
    passed &= check_dense_network("relu, softmax, cross_entropy", act::relu, act::softmax, loss::cross_entropy);
    passed &= check_dense_network("relu, relu, mse", act::relu, act::relu, loss::mse);
    passed &= check_dense_network("leaky_relu, leaky_relu, mse", act::leaky_relu, act::leaky_relu, loss::mse);
    passed &= check_dense_network("leaky_relu, softmax, mse", act::leaky_relu, act::softmax, loss::mse);
    passed &= check_conv_network("conv with leaky_relu, softmax, cross_entropy", act::leaky_relu);
    passed &= check_conv_network("conv with relu, softmax, cross_entropy", act::relu);
    passed &= check_pool_network("conv and max pooling with leaky_relu, softmax, cross_entropy", act::leaky_relu);
    passed &= check_pool_network("conv and max pooling with relu, softmax, cross_entropy", act::relu);
    return passed;
}

// Adds the first images of a CIFAR-10 file to images, until there are max_images in total.
void load_cifar10(const std::string& path, size_t max_images, std::vector<training_example<float>>& images)
{
    const size_t images_per_file = 10000;
    const size_t pixels_per_image = 3 * 32 * 32;

    fil file(path, "rb");
    r_memory_map mm(file.fd(), 0, images_per_file * (1 + pixels_per_image), r_memory_map::RMM_PROT_READ,
                    r_memory_map::RMM_TYPE_FILE | r_memory_map::RMM_SHARED);

    for (size_t i = 0; i < images_per_file && images.size() < max_images; ++i)
    {
        auto [label, bytes] = get_image(mm, (uint32_t)i);

        training_example<float> image;
        image.targets.resize(10, 0.0f);
        image.targets[label] = 1.0f;
        image.inputs.resize(pixels_per_image); // 3 channels of 32x32, the layout conv_layer expects

        // Go from 0..255 to -1..1. Networks learn best from small numbers centered around 0.
        for (size_t p = 0; p < pixels_per_image; ++p)
            image.inputs[p] = bytes[p] / 127.5f - 1.0f;

        images.push_back(std::move(image));
    }
}

// The percentage of images the network gets right. Its answer is the class with the highest probability.
float cifar10_accuracy(const neural_network<float>& nn, const std::vector<training_example<float>>& images)
{
    auto is_correct = [&nn](const training_example<float>& image) {
        auto outputs = nn.predict(image.inputs);
        auto answer = std::max_element(outputs.begin(), outputs.end()) - outputs.begin();
        return image.targets[answer] == 1.0f;
    };
#ifdef __cpp_lib_execution
    auto correct = std::count_if(std::execution::par, images.begin(), images.end(), is_correct);
#else
    auto correct = std::count_if(images.begin(), images.end(), is_correct);
#endif
    return 100.0f * correct / images.size();
}

// A small convolutional network that recognizes what is in a photo.
neural_network<float> make_cifar10_network()
{
    // The image gets smaller while the number of channels grows: from a few channels that say what color
    // is at an exact position, to many that say which patterns are in a general area.
    auto relu = activation_functions<float>::leaky_relu;
    neural_network<float> nn(0.002f, loss_functions<float>::cross_entropy, std::make_unique<adam_optimizer<float>>());
    nn.add_layer(std::make_shared<conv_layer<float>>(3, 32, 32, 16, 3, 1, relu));  //  3x32x32 -> 16x32x32
    nn.add_layer(std::make_shared<max_pool_layer<float>>(16, 32, 32));             // 16x32x32 -> 16x16x16
    nn.add_layer(std::make_shared<conv_layer<float>>(16, 16, 16, 32, 3, 1, relu)); // 16x16x16 -> 32x16x16
    nn.add_layer(std::make_shared<max_pool_layer<float>>(32, 16, 16));             // 32x16x16 -> 32x8x8
    nn.add_layer(std::make_shared<dense_layer<float>>(10, 32 * 8 * 8, activation_functions<float>::softmax));
    return nn;
}

// Trains the network to recognize photos.
//
// With few images it will learn them by heart: the accuracy on the training images goes up to 100%, while
// the accuracy on test images, which it never trains on, stays low. That is a good test of the code,
// because a network that can't even memorize a few images has a bug. To get better at the test images,
// give it more images to train on.
//
// If weights_path isn't empty the weights are saved there after every epoch, so you can stop at any time. If
// the file already exists, training continues from those weights.
void run_cifar10_demo(size_t num_images, int num_epochs, size_t batch_size, const std::string& weights_path)
{
    std::vector<training_example<float>> train_images, test_images;
    for (int i = 1; i <= 5 && train_images.size() < num_images; ++i)
        load_cifar10("data/data_batch_" + std::to_string(i) + ".bin", num_images, train_images);
    load_cifar10("data/test_batch.bin", 1000, test_images);

    auto nn = make_cifar10_network();
    if (!weights_path.empty() && std::filesystem::exists(weights_path))
    {
        nn.load(weights_path);
        printf("Continuing with the weights in %s\n", weights_path.c_str());
    }

    printf("Training on %zu images, testing on %zu others. Guessing would get about 10%% right.\n",
           train_images.size(), test_images.size());

    std::default_random_engine rng(42);
    for (int epoch = 1; epoch <= num_epochs; ++epoch)
    {
        auto start = std::chrono::steady_clock::now();
        std::shuffle(train_images.begin(), train_images.end(), rng);

        float total_loss = 0;
        for (size_t i = 0; i < train_images.size(); i += batch_size)
        {
            size_t count = std::min(batch_size, train_images.size() - i); // The last batch can be smaller
            auto first = train_images.begin() + i;
            total_loss += nn.train_batch(first, first + count) * count;
        }

        std::chrono::duration<float> seconds = std::chrono::steady_clock::now() - start;
        printf("Epoch: %d, Loss: %.4f, Training images: %.1f%%, Test images: %.1f%%, Training time: %.1fs\n", epoch,
               total_loss / train_images.size(), cifar10_accuracy(nn, train_images), cifar10_accuracy(nn, test_images), seconds.count());
        fflush(stdout);

        if (!weights_path.empty())
            nn.save(weights_path);
    }
}

// Tries a network that was trained and saved earlier on all 10000 test images, and shows some of its answers.
void run_cifar10_test(const std::string& weights_path)
{
    const char* names[] = {"airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"};

    auto nn = make_cifar10_network();
    nn.load(weights_path);

    std::vector<training_example<float>> images;
    load_cifar10("data/test_batch.bin", 10000, images);

    for (size_t i = 0; i < 10; ++i)
    {
        auto outputs = nn.predict(images[i].inputs);
        auto answer = std::max_element(outputs.begin(), outputs.end()) - outputs.begin();
        auto truth = std::max_element(images[i].targets.begin(), images[i].targets.end()) - images[i].targets.begin();
        printf("%-10s  I think it's: %-10s (%.0f%% sure)%s\n", names[truth], names[answer], 100 * outputs[answer],
               answer == truth ? "" : "  <- wrong");
    }

    printf("Right on %.1f%% of %zu test images.\n", cifar10_accuracy(nn, images), images.size());
}

int main(int argc, char* argv[])
{
    // "dim_nn --check-gradients" verifies backpropagation instead of training
    if (argc > 1 && std::strcmp(argv[1], "--check-gradients") == 0)
        return run_gradient_check() ? 0 : 1;

    // "dim_nn --cifar10 [images] [epochs] [batch size] [weights file]" trains on photos instead of irises
    if (argc > 1 && std::strcmp(argv[1], "--cifar10") == 0)
    {
        int num_images = argc > 2 ? std::atoi(argv[2]) : 500;
        int num_epochs = argc > 3 ? std::atoi(argv[3]) : 15;
        int batch_size = argc > 4 ? std::atoi(argv[4]) : 32;
        if (num_images < 1 || num_epochs < 1 || batch_size < 1)
        {
            printf("Usage: dim_nn --cifar10 [images] [epochs] [batch size] [weights file]\n");
            return 1;
        }

        try
        {
            run_cifar10_demo(num_images, num_epochs, batch_size, argc > 5 ? argv[5] : "");
        }
        catch (const std::exception& e)
        {
            printf("%s\nIf photos are missing, run get_cifar10.py first and start dim_nn from the directory that contains \"data\".\n", e.what());
            return 1;
        }
        return 0;
    }

    // "dim_nn --cifar10-test <weights file>" shows what a network trained with the command above has learned
    if (argc > 2 && std::strcmp(argv[1], "--cifar10-test") == 0)
    {
        try
        {
            run_cifar10_test(argv[2]);
        }
        catch (const std::exception& e)
        {
            printf("%s\n", e.what());
            return 1;
        }
        return 0;
    }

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
