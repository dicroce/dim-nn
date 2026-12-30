# dim-nn

**A neural network in plain C++17 that you can actually read.**

![C++17](https://img.shields.io/badge/C%2B%2B-17-blue) ![Dependencies: none](https://img.shields.io/badge/dependencies-none-brightgreen) ![Brightness: dim](https://img.shields.io/badge/brightness-dim-yellow)

#### Q: Why is it dim?
#### A: Because it's not that bright.

#### Q: What is it good for?
#### A: Learning about neural networks and backpropagation.

#### Q: What is it not good for?
#### A: Anything else.

#### Q: Will it ever be good for anything else?
#### A: This used to say "Probably not. If I ever learn enough about them I would like to implement a convolutional layer." Well, it has one now, and it recognizes photos. Sometimes.

## It recognizes photos (sometimes)

After looking at 50,000 small photos once, which takes about a minute and a half on a desktop CPU, dim-nn gets **62%** of photos it has never seen right. There are 10 kinds of things in them, from airplanes to frogs, so guessing would get 10%.

```
$ dim_nn --cifar10 50000 1
Training on 50000 images, testing on 1000 others. Guessing would get about 10% right.
Epoch: 1, Loss: 1.3010, Training images: 65.0%, Test images: 62.0%, Training time: 72.1s
```

This is the whole network:

```mermaid
flowchart LR
    A["photo<br/>3 x 32 x 32"] --> B["convolution<br/>16 filters"] --> C["max pooling<br/>16 x 16 x 16"] --> D["convolution<br/>32 filters"] --> E["max pooling<br/>32 x 8 x 8"] --> F["dense<br/>+ softmax"] --> G["it's a frog!<br/>(probably)"]
```

## What's inside

Everything that matters is in one file, [dim_nn.cpp](dim_nn.cpp), and it's meant to be read:

- **Layers:** dense, convolutional and max pooling
- **Activation functions:** relu, leaky relu and softmax
- **Loss functions:** mean squared error and cross-entropy
- **Optimizers:** gradient descent and Adam
- **Mini-batches**, trained on all your CPU cores
- **A gradient checker** that tests whether the backpropagation is right

New to convolutional networks? Start with the comment above `conv_layer`. It explains filters, channels and padding with an example small enough to work out by hand. `max_pool_layer` comes right after it.

## The standard library does the work

dim-nn started partly as an excuse to use `std::inner_product`, which is the heart of what a neuron does:

```cpp
std::inner_product(inputs.begin(), inputs.end(), weights.begin(), T(0));
```

And there is no thread code anywhere, because this is all it takes to train on a batch in parallel:

```cpp
std::transform(std::execution::par, first, last, results.begin(), process);
```

## Try it

You need CMake and a C++17 compiler.

```
cmake -B build
cmake --build build --config Release
```

| Command | What it does |
|---|---|
| `dim_nn` | Learns to tell 3 species of iris apart |
| `dim_nn --cifar10 [images] [epochs] [batch size] [weights file]` | Learns to recognize photos (500 images, 15 epochs and batches of 32 by default) |
| `dim_nn --cifar10-test <weights file>` | Shows what a trained network makes of photos it has never seen |
| `dim_nn --check-gradients` | Checks that backpropagation is right |

The program ends up in `build`, or in `build\Release` with Visual Studio. For the photos, first run `python get_cifar10.py` to download [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) (about 170 MB), then start `dim_nn` from this directory.

Give it a weights file to keep what it learned. Run the same command again to continue training where it left off:

```
dim_nn --cifar10 50000 1 32 photos.weights
dim_nn --cifar10-test photos.weights
```

> **On Linux:** GCC needs TBB to use more than one core (`libtbb-dev` on Debian and Ubuntu). Without it everything still works, just slower.

## Your first network

XOR is the classic first problem, because a network without a hidden layer can't learn it. Put this in `main()`:

```cpp
neural_network<float> nn(0.001f, loss_functions<float>::mse, std::make_unique<adam_optimizer<float>>());

auto leaky_relu = activation_functions<float>::leaky_relu;
nn.add_layer(std::make_shared<dense_layer<float>>(4, 2, leaky_relu)); // 4 neurons, 2 inputs
nn.add_layer(std::make_shared<dense_layer<float>>(4, 4, leaky_relu));
nn.add_layer(std::make_shared<dense_layer<float>>(1, 4, leaky_relu)); // 1 output

for (int i = 0; i < 50000; ++i)
{
    std::vector<float> inputs = {(float)(rand() % 2), (float)(rand() % 2)};
    std::vector<float> expected = {(float)(inputs[0] != inputs[1])};

    nn.forward(inputs);
    nn.backpropagate(inputs, expected);
}

for (float a : {0.0f, 1.0f})
    for (float b : {0.0f, 1.0f})
        printf("%.0f xor %.0f = %.2f\n", a, b, nn.forward({a, b})[0]);
```

## Is the backpropagation right?

Backpropagation bugs are sneaky: the network often still learns, just not as well. This one had such a bug for a while, and the input weights of its first layer never changed. So now there is a check. It nudges every weight a little, measures what that does to the loss, and compares the answer with what backpropagation says:

```
$ dim_nn --check-gradients
passed: leaky_relu, softmax, cross_entropy, worst relative error: 2.07871e-07
passed: relu, softmax, cross_entropy, worst relative error: 8.2686e-08
...
```

If you add a layer of your own, add it to the check first. It will save you a lot of head scratching.

## License

[BSD 2-Clause](LICENSE)
