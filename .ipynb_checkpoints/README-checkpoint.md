Code to reproduce the experiments in *High-Dimensional Private Linear Regression with Optimal Rates* from https://arxiv.org/abs/2505.16329v2

The file main_heatmaps.py is set to reproduce the hyper-parameter heatmaps in Figure 4. Run the script with

python main_heatmaps.py --i 0 --run_algorithm

The argument i changes the save file name, and can be used to run multiple trials in parallel. Do not use any other argument to reproduce the experiments in the paper. The additional arguments

no_clip
no_noise
no_label_noise

can be technically used, if you are interested in settings where gradient clipping is not used, no private noise is added, or there is no label noise in the data distribution. If you do not use the argument --run_algorithm, the algorithm does not run gradient descent on Gaussian data, but just simulates the system of ODEs.


The file uses utils_new.py, which contains some useful functions to run the script.


For the experiments on the learning rate schedules, use

python main_schedules.py --i 0 --run_algorithm

This script includes the option to run an Harmonic schedule, setting alpha = -1.


For the experiments on scaling laws, use

python main_scaling_laws.py --i 0

Do not run the algorithm for these experiments if you wish to obtain points for large values of $\gamma^{-1}$ as in the paper, as the experiments become quickly computationally very expensive. The script is set so that the learning rate is optimized over a grid of values for different values of i (i from 0 to 19 to explore the full default grid). This optimization is done aware of the optimal values of $c \tilde \eta(0)$ given by Theorem 4, so in the script there is a block that centers the grid around the correct scaling for each case.


For the experiments on real data, use

python main_real.py --i 0 --run_algorithm --california

change the last argument in --mnist if you wish to use the mnist dataset as indicated in the paper. The script uses the file utils_real.py to load the data from existing .npz files. Use

```
import numpy as np
from sklearn.datasets import fetch_california_housing

housing = fetch_california_housing()

np.savez_compressed(
    "california_housing_scikit.npz",
    X=housing.data.astype(float),
    y=housing.target.astype(float),
    feature_names=np.array(housing.feature_names, dtype=object),
)


from torchvision.datasets import MNIST

root = "./mnist_data"

train_set = MNIST(root=root, train=True, download=True)
test_set = MNIST(root=root, train=False, download=True)

X_train = train_set.data.numpy().reshape(len(train_set), -1).astype(float)
y_train = train_set.targets.numpy().astype(int)

X_test = test_set.data.numpy().reshape(len(test_set), -1).astype(float)
y_test = test_set.targets.numpy().astype(int)

np.savez_compressed(
    "mnist.npz",
    X_train=X_train,
    y_train=y_train,
    X_test=X_test,
    y_test=y_test,
)
```

to create such files.