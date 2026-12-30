# dim-nn
## A super short neural network written in C++.

#### Q: Why is it dim?
#### A: Because it's not that bright.

#### Q: What is it good for?
#### A: Learning about neural networks and backpropagation.

#### Q: What is it not good for?
#### A: Anything else.

#### Q: Will it ever be good for anything else?
#### A: Probably not. If I ever learn enough about them I would like to implement a convolutional layer.

Here is an example that shows dim-nn learning the XOR function:
```
    // Learn the XOR function

    // Train a neural network to learn the XOR function
    neural_network<float> nn(0.001, loss_functions<float>::mse, std::make_unique<adam_optimizer<float>>());

    auto hiddenLayer1 = std::make_shared<dense_layer<float>>(4, 2, activation_functions<float>::leaky_relu);
    auto hiddenLayer2 = std::make_shared<dense_layer<float>>(4, 4, activation_functions<float>::leaky_relu);
    auto outputLayer = std::make_shared<dense_layer<float>>(1, 4, activation_functions<float>::leaky_relu);

    nn.add_layer(std::dynamic_pointer_cast<layer<float>>(hiddenLayer1));
    nn.add_layer(std::dynamic_pointer_cast<layer<float>>(hiddenLayer2));
    nn.add_layer(std::dynamic_pointer_cast<layer<float>>(outputLayer));

    for(int i = 0; i < 500000; ++i)
    {
        vector<float> inputs = {(float)(rand() % 2), (float)(rand() % 2)};
        vector<float> expected = {(float)(inputs[0] != inputs[1])};

        auto output_layer = nn.forward(inputs);
        auto loss = nn.compute_loss(output_layer, expected);

        if (i % 1000 == 0)
            printf("Iteration: %d, Loss: %f\n", i, loss);

        nn.backpropagate(inputs, expected);
    }
```

## Building and running
```
cmake -B build
cmake --build build --config Release
```

| Command | What it does |
|---|---|
| `dim_nn` | Learns to tell 3 species of iris apart |
| `dim_nn --cifar10 [images] [epochs] [batch size]` | Trains a convolutional network on photos (500 images, 15 epochs and batches of 32 by default) |
| `dim_nn --check-gradients` | Checks that backpropagation is correct |

For CIFAR-10, download the photos first with `python get_cifar10.py`, and run `dim_nn` from this directory.

Batches are spread over all CPU cores with C++17's `std::execution::par`. GCC needs TBB for that (`libtbb-dev` on
Debian and Ubuntu), without it everything still works but on one core.
