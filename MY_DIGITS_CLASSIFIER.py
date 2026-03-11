# %%
from sklearn.datasets import load_digits
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import math

# %% [markdown]
# OK So we've loaded our digits dataset which is a 8x8 grid Matrix.
# We would like to visualize it using pandas quickly.

# %%
digits = load_digits()
dir(digits)

# %%
df = pd.DataFrame(digits.data, columns=digits.feature_names)
df['target'] = pd.Series(digits.target)
df

# %% [markdown]
# We can see we have all input vectors on the row of our dataframe which would mean we would need to transpose it, to get our data on the columns as a size 64 input shape

# %%
for i in range(3):
    plt.Figure(figsize=(1,2))
    plt.imshow(digits.data[i+23].reshape(8,8), cmap='grey')
    plt.show()

# %%
X = np.array(digits.data)
y = np.array(digits.target)
n = X.shape[0]
m = y.shape[0]
n_train = int(n*0.8)
n_test = int(n*0.2)
m_train = int(m*0.8)
m_test = int(m*0.2)

X_train = X[:n_train, :].T
X_test = X[n_train:, :]
y_train = y[:m_train]
y_test = y[m_train:]
X_train.shape, X_test.shape, y_train.shape, y_test.shape

# %%
def softmax(z):
    exp_z = np.exp(z - np.max(z, axis=0, keepdims=True))
    return exp_z / np.sum(exp_z, axis=0, keepdims=True)



# %%
def ReLU(z):
    return np.maximum(0, z)


# %%
def get_minibatches(X, Y, batch_size=64, shuffle=True):
    m = X.shape[1]
    indices = np.arange(m)
    if shuffle:
        np.random.shuffle(indices)
    num_batches = math.ceil(m / batch_size)
    for i in range(num_batches):
        start = i * batch_size
        end = min(start + batch_size, m)
        batch_idx = indices[start:end]
        yield X[:, batch_idx], Y[batch_idx] 

# %%
def compute_loss(y, y_true):
    # y (ndarray(n,m)) : matrix of probabilities with row n represent probability of vector i
    # y_true (ndarray(n,)) :  column vector each column i represent value for true class 
    m, n = y.shape
    loss = 0
    
    for i in range(m):
            loss += - np.sum(np.log2(y[i, y_true[i]]))
    return loss


# %%
def init_params():
    np.random.seed(432)
    W1 = np.random.randn(64, 64) * 0.01  # small random init helps too
    W2 = np.random.randn(16, 64) * 0.01
    W3 = np.random.randn(10, 16) * 0.01
    b1 = np.random.randn(64, 1)
    b2 = np.random.randn(16, 1)
    b3 = np.random.randn(10, 1)
    
    return W1, b1, W2, b2, W3, b3

# %%
def forward_propagation(X, W1, b1, W2, b2, W3, b3):

    Z1 = W1 @ X + b1
    A1 = ReLU(Z1)
    Z2 = W2 @ A1 + b2
    A2 = ReLU(Z2)
    Z3 = W3 @ A2 + b3
    A3 = softmax(Z3)
    
    return Z1, A1, Z2, A2, Z3, A3

# %% [markdown]
# 
# computing back prop over many epochs and updating the params
# We transpose our input dataset from each sample being a 8x8 matrix to a 64 d vector bfore passing through the network

# %%
def one_hot(Y, num_classes=10):
    Y = np.array(Y).flatten().astype(int)
    oh = np.zeros((Y.size, num_classes))
    oh[np.arange(Y.size), Y] = 1
    return oh.T  # (n_classes, m)

# %% [markdown]
# I FEAR NOT THE CODE THAT BREAKS, BUT HE THAT WORKETH YET DOES NOT CARRY OUT THE TASK HE SHOULD, MAKING DEBUGGING A NIGHTMARE
# 
# <h1> BACKPROPAGATION
# 
# <h5>bit.ly/47nNOC3<h5>

# %%
def back_propagation(Z1, A1, Z2, A2, Z3, A3, W1, W2, W3, X, Y): #Y is target train
    m = A3.shape[1]
    Y_oh = one_hot(Y, num_classes=10)
    dZ3 = A3 - Y_oh          # (10, m)
    dW3 = (1/m) * dZ3 @ A2.T    # (10,16)
    db3 = (1/m) * np.sum(dZ3, axis=1, keepdims=True)  # (10,1)
    
    dA2 = W3.T @ dZ3            # (16, m)
    dZ2 = dA2 * (Z2 > 0)        # (16, m)  ReLU derivative
    dW2 = (1/m) * dZ2 @ A1.T    # (16,64)
    db2 = (1/m) * np.sum(dZ2, axis=1, keepdims=True)  # (16,1)
    
    dA1 = W2.T @ dZ2            # (64, m)
    dZ1 = dA1 * (Z1 > 0)        # (64, m)
    dW1 = (1/m) * dZ1 @ X.T     # (64,1437)
    db1 = (1/m) * np.sum(dZ1, axis=1, keepdims=True)  # (64,1)
    
    return dW3, db3, dW2, db2, dW1, db1
    
    

# %%
def update_params(W1, b1, W2, b2, W3, b3, dW3, db3, dW2, db2, dW1, db1, alpha):
    W3 = W3 - alpha* dW3
    b3 = b3 -alpha*db3
    W2 = W2 - alpha*dW2
    b2 = b2 - alpha*db2
    W1 = W1 - alpha* dW1
    b1 = b1 -alpha*db1
    
    return W1, b1, W2, b2, W3,b3

# %%
def get_predictions(A3):
    return  np.argmax(A3,axis=0)
    
def get_accuracy(predictions, y):
    return np.sum(predictions == y) / y.size


# %%
def train(X, Y, epochs=100, batch_size=64, alpha=0.01):
    W1, b1, W2, b2, W3, b3 = init_params()
    for epoch in range(epochs):
        for Xb, Yb in get_minibatches(X, Y, batch_size):
            Z1,A1,Z2,A2,Z3,A3 = forward_propagation(Xb, W1, b1, W2, b2, W3, b3)
            dW3, db3, dW2, db2, dW1, db1 = back_propagation(Z1, A1, Z2, A2, Z3, A3, W1, W2, W3, Xb, Yb)
            W1, b1, W2, b2, W3,b3 = update_params(W1, b1, W2, b2, W3, b3, dW3, db3, dW2, db2, dW1, db1, alpha)
        print(f"Epoch {epoch+1} |  Accuracy: {get_accuracy(get_predictions(A3), Yb)*100:.2f}%, loss: {compute_loss(A3.T, Yb.flatten())}")

    return W1, b1, W2, b2, W3, b3

# %%
W1_final, b1_final, W2_final, b2_final, W3_final, b3_final = train(X_train, y_train, alpha=0.01)

# %%
def test(X_test, y_test):
    idx = np.random.randint(1,360, size=64)
    X = X_test[idx]
    y = y_test[idx]
    Z1,A1,Z2,A2,Z3,A3 = forward_propagation(X.T, W1_final, b1_final, W2_final, b2_final, W3_final, b3_final)
    print(f"Accuracy: {get_accuracy(get_predictions(A3), y):.3f}")
    return X, y, A3
    

# %%
X, y, A3 = test(X_test, y_test)

rd1 = np.random.randint(0,64)
rd2 = np.random.randint(0,64)
print(X[rd1])
plt.imshow(X[rd1].reshape(8,8), cmap='grey')
true_value = y[rd1]
prediction = np.argmax(A3[:,rd1])
print(f"from the image above the handwritten digit is '{true_value}' and our neural network predicted its '{prediction}'")
# when i do the matrix multiplcation dont forget A3 is a 10 x 64 matrix

# %% [markdown]
# <h4>So we can see from our random testing data that we got a 95% accuracy, which is quite alright for a 3 layer Neural Network using the ReLU and softmax activation built with our derived gradients which we used the chain rule to derive that patterns can arise out of chaos, therefore we have sufficiently proved by virtue that our input function which is a grid of pixels which each value follows a non-linear relationship with each other and the target itself that an Artificial Neural Network is a Universal Function approximator<h4>
# 
# 

# %%



