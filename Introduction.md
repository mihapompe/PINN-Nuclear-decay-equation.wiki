# Introduction
Nuclear waste comprises up to thousands of different nuclides, whose concentrations constantly change due to nuclear reactions. For purposes of safe nuclear waste disposal it is important to know how these concentrations change over time, so that we can avoid e.g. overheating the waste. Fast and accurate knowledge of concentrations is also needed in simulations of nuclear cores. The goal of this project is to develop and evaluate a novel method for calculating the time evolution of concentrations.

The time evolution of the nuclide concentration is governed by the decay equation, given some initial conditions:
```math
        \frac{d\mathbf{N}(t)}{dt} = A \mathbf{N}(t) \,,\qquad \text{with} \quad \mathbf{N}(t=0) = \mathbf{N}_0 \,,
```
where $`\mathbf{N}(t) \in \mathbb{R}^n`$ is the vector of concentrations at time $`t`$, $`n \in \mathbb{N}`$ is the number of nuclides, and $`A \in \mathbb{R}^{n \times n}`$ is the decay matrix. The diagonal elements of the $`A`$ matrix are inversely proportional to the lifetime of one nuclide decaying into another one.

The complexity of this problem arises from the stiffness and size of the decay matrix. It is common that the number of nuclides ranges from $`n = 2000`$ to $`n = 4000`$, and that the stiffness of $`A`$ matrix goes up to $`\kappa(A) \approx 10^{20}`$. Stiffness is defined as the ratio between the biggest and the smallest eigenvalue of the matrix, $`\kappa(A) = \frac{|\Re(\lambda_{max})|}{|\Re(\lambda_{min})|}`$, with $`|\lambda_{max}| \geq |\lambda_i| \geq |\lambda_{min}|`$ for $`i = 1, 2, \dots, n`$.

In this project we propose a novel approach to solving the nuclear decay equation using physics-informed neural networks (PINNs) with a mathematics-informed architecture.

## Decay equation solution
Given a radioactive nuclide one can show experimentally that the sample activity $`a`$ is proportional to the number $`N`$ of nuclides in the sample, $`a = \lambda N`$. Activity is defined as the number of decays per second, $`a\Delta t = N(t) - N(t+\Delta t)`$, which in the limit of small $`\Delta t`$ becomes $`a = - \frac{dN}{dt}`$. If we combine the above equations we get to the decay equation for one nuclide and it's solution:
```math
-\frac{dN}{dt} = \lambda N, \quad N(t) = N(0)e^{-\lambda t},
```
where we can define $`\lambda = \frac{1}{\tau}`$, where $`\tau`$ is the lifetime of the nuclide.

Instead of examining the decay on just one nuclide, we are usually interested in the decay chain of a nuclide. When a radioactive decay of a nuclide feeds the decay of another nuclide we call this a decay chain:
```math
    \mathcal{A} \xrightarrow{\lambda_{1}} \mathcal{B} \xrightarrow{\lambda_{2}} \dots \xrightarrow{\lambda_{n-1}} \mathcal{Z}.
```
To solve this problem we reformulate it into differential equations. The resulting system of ordinary differential equations is defined as Bateman equation. The Bateman equation is a model describing how the concentrations in a decay chain vary as function of time, given decay rates and initial abundances:
```math
    \frac{dN_{1}}{dt} = - \lambda_{1} N_{1}  \,,\\
```
```math
    \frac{dN_{i}}{dt} = \lambda_{i-1} N_{i-1} - \lambda_{i} N_{i}\,,\\
```
```math
    \frac{dN_{n}}{dt} = \lambda_{n-1} N_{n-1},
```
where $`i \in [1, n]`$, $`N_i(t)`$ is the concentration of nuclide $`i`$ at time $`t`$, $`\lambda_i`$ is the decay constant for the decay of nuclide $`N_i`$ into $`N_{i+1}`$. Assuming $`N_1(0) \neq 0`$ and $`N_i(0) = 0`$ for $`i > 1`$, a general solution can be found by employing the Laplace transform:
```math
    N_i(t) = N_1(0) \left(\prod_{j=1}^{i-1}\lambda_j\right) \sum_{j=1}^i \frac{e^{-\lambda_j t}}{\prod^i_{k=1, k\neq j} (\lambda_k-\lambda_j)}.
```
We can rewrite the problem above in a more general form by using the matrix $`A`$ as defined in equation. In general we are interested in solving a problem with multiple decay chains in which case the $`A`$ matrix can be permuted to a triangular matrix, with real eigenvalues. We will call this the decay problem. For cases that include loops in the decay chains the $`A`$ matrix cannot be permuted to a triangular matrix and can have complex eigenvalues. Such a matrix is called a burnup matrix. The diagonal matrix elements correspond to the total loss rates, whereas the off-diagonal elements correspond to production rates.

The general solution to equation is:
```math
    \mathbf{N}(t) = e^{At}\mathbf{N}(0),
```
where the exponential of the matrix is defined as a power series:
```math
    e^{At} = \sum_{n=0}^\infty \frac{1}{n!}(At)^n,
```
with an additional constraint that $`A^0 = I`$. Numerous numerical methods exist that compute the solution by calculating the exponent of the matrix, some of which will be covered in the next section.

The general solution can be written as a linear combination of functions of the form:
```math
    \mathbf{N}(t) = \sum_{i=1}^n \mathbf{a}_i\cos(\Im(\lambda_i)t)e^{\Re(\lambda_i)t}+\mathbf{b}_i\sin(\Im(\lambda_i)t)e^{\Re(\lambda_i)t},
```
where $`\mathbf{a}_i, \mathbf{b}_i \in \mathbb{R}^n`$ and $`\lambda_i`$ is the $`i`$-th eigenvalue of the $`A`$ matrix, $`\lambda_i \in \mathbb{C}`$. This solution is applicable to problems with distinct eigenvalues, $`\lambda_i \neq \lambda_j`$ for $`i \neq j`$. For $`A`$ matrices with repeated eigenvalues power factors of time to the algebraic multiplicity have to be added. If we restrict ourselves to decay matrices which only contain real eigenvalues the solution is a linear combination of exponential functions:
```math
    \mathbf{N}(t) = \sum_{i=1}^n \mathbf{a}_i e^{\lambda_i t},
```
which again is applicable only to problems with distinct eigenvalues. 

## Existing methods for solving the decay equation
There are several numerical methods that can be used to solve the decay equation, including Chebyshev rational approximation method (CRAM), Pad\'e approximation, and Runge-Kutta methods. Each of these methods has its own advantages and drawbacks.

CRAM is a type of rational approximation method that uses Chebyshev polynomials to approximate the exponential function. The method is known for its accuracy and stability, making it a popular choice for solving stiff systems of equations. One advantage of CRAM is that it can be applied to a wide range of decay rates and initial conditions. However, the method can be computationally expensive and may require more terms to achieve convergence. CRAM can achieve very high accuracy as long as the eigenvalues of the A matrix are all close to the real negative axis. The method becomes less reliable for matrices with more complex eigenvalues.

Pad\'e method is another type of rational approximation method that uses a rational function to approximate the exponential function. The method is known for its simplicity and can be computationally efficient, especially for long-term simulations. However, the accuracy of Pad\'e method may suffer when the decay constant is large, leading to numerical instability.

Runge-Kutta method is a type of explicit or implicit method that uses a series of intermediate values to approximate the solution to the differential equation. The method is known for its accuracy and versatility, making it a popular choice for solving a wide range of differential equations. However, Runge-Kutta method can be computationally expensive, especially for high order methods and very stiff problems, since we have to increase the number of time steps. Pad\'e and Runge-Kutta can both solve problems, with both real and complex eigenvalues.

## Neural networks
Neural networks are a type of machine learning model that are inspired by the structure and function of the human brain. They are composed of multiple interconnected layers of artificial neurons that process and transmit information. 

The architecture of a neural network can vary depending on the problem it is trying to solve. However, a common type of neural network architecture is the feed-forward neural network. In this architecture, the neurons are organized into layers, with each layer having connections to the next layer. The first layer is called the input layer, the last layer is called the output layer, and the layers in between are called hidden layers. The number of neurons in the input layer depends on the number of features in the input data, while the number of neurons in the output layer depends on the type of problem being solved.

The activation function ($`\sigma(\mathbf{z})`$) is a non-linear function applied to the output of each neuron. The purpose of the activation function is to introduce non-linearity into the network, allowing it to learn more complex patterns in the data. Some common activation functions include the sigmoid function, the ReLU function, and the tanh function:
```math
S(z) = \frac{1}{1 + e^{-z}},\quad\text{ReLU}(z) = \text{max}(0,z),\quad\text{tanh}(z) = \frac{e^z - e^{-z}}{e^z + e^{-z}},
```
where $`z`$ is the weighted sum of inputs to the neuron.

The loss function is used to evaluate how well the neural network is performing. It compares the predicted output of the network with the true output and produces a scalar value that represents the difference between the two. The goal of the training process is to minimize this loss function. Some common loss functions include the mean squared error (MSE) and the cross-entropy loss. The MSE loss is given by:
```math
\text{MSE} = \frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2,
```
where $`n`$ is the number of data points, $`y_i`$ is the true output, and $`\hat{y}_i`$ is the predicted output. The cross-entropy loss is given by:
```math
\text{CE} = -\frac{1}{n} \sum_{i=1}^{n} y_i \log{\hat{y}_i} + (1 - y_i) \log{(1 - \hat{y}_i)},
```
where $`n`$ is the number of data points, $`y_i`$ is the true output, and $`\hat{y}_i`$ is the predicted output.

The weights and biases are the parameters of the neural network that are adjusted during the training process. The weights ($`w_i`$) are used to scale the input values, while the biases ($`\mathbf{b_i}`$) are used to shift the activation function. The weights and biases are initialized randomly to avoid bias towards a certain direction. Common methods of initialization include normal distribution and uniform distribution. The output ($`\mathbf{z}`$) of the layer $`i+1`$ would therefore be:
```math
\mathbf{z}_{i+1} = \sigma(w_i \mathbf{z}_i + \mathbf{b}_i),\quad\text{where } 0 \leq i < L,
```
whereas the output of the output layer typically does not include the activation function, $`\mathbf{z}_{L+1} = w_L \mathbf{z}_
L + \mathbf{b}_L`$.

The process of training a neural network involves adjusting the weights and biases to minimize the loss function. This is typically done using backpropagation, a technique that involves calculating the gradient of the loss function with respect to the weights and biases. The gradient is then used to update the weights and biases through an optimization algorithm, such as stochastic gradient descent (SGD). During training, the network is presented with a set of input data and the corresponding target outputs. The input data is fed forward through the network to produce a predicted output. The difference between the predicted output and the true output is calculated using the loss function, and the weights and biases are updated through backpropagation. This process is repeated for multiple epochs until the network converges to a solution with a low enough loss. The hyperparameters of the network, such as the learning rate and number of epochs, can be tuned to optimize the training process.

## Physics-informed neural networks (PINNs)
Physics-informed neural networks (PINNs) are a type of neural network that incorporate physics-based constraints into their architecture, allowing for more accurate and efficient predictions. The architecture of a PINN typically consists of two parts: a neural network and a physics-based loss function. The neural network is responsible for mapping the input variables to the output variables, while the physics-based loss function enforces the physical constraints on the system.

The neural network component of a PINN for the decay equation can be any type of neural network, such as a feed-forward neural network or a convolutional neural network, but in this work we will focus on the former. It consists of layers of neurons that take in the input variables (such as the time) and output a predicted value (the concentration of nuclides at a given time). Each layer consists of a set of neurons, which are connected to the neurons in the previous layer through weighted connections.

The physics-based loss function is what sets PINNs apart from traditional neural networks. It is designed to enforce physical constraints on the system being modeled. For the decay equation, we can use the original differential equation as the physics-based loss function:
```math
    \mathcal{L}_{ODE} = \left|\left|\frac{d\mathbf{N}(t)}{dt} - A \mathbf{N}(t)\right|\right|^2.
```
In our case we also want the solution to obey the initial conditions, which we can enforce by adding another loss function:
```math
    \mathcal{L}_{IC} = \left|\left|\mathbf{N}(0) - \mathbf{N}_0\right|\right|^2,
```
where $`\mathbf{N}(0)`$ is the model prediction at time $`t = 0`$ and $`\mathbf{N}_0`$ is the initial concentration of nuclides.

The physics-based loss function is added to the overall loss function of the network, and the weights of the network are adjusted to minimize both the prediction error and the physics-based loss. In this work we will use only the physics loss function to train the model.

Training a PINN involves two steps: generating training data and optimizing the network parameters. The training data is generated by randomly sampling the input variables and calculating the corresponding output variables using the physics-based constraints. For the decay equation, we can use numerical methods to generate the training data. In our case data generation will not be employed as we will only rely on the physics-based loss function. The network parameters are optimized using an optimization algorithm, which adjusts the weights and biases of the network to minimize the overall loss function.

The use of PINNs for solving the decay equation has already been studied in, where they used a general purpose neural network with loss functions as described in equations and. They studied the effect of different activation functions, number of layers and number of neurons on the performance of the network. 