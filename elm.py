import torch 
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class ELM(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, lambda_reg=1.0):
        super(ELM, self).__init__()
        self.hidden_dim = hidden_dim
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.lambda_reg = lambda_reg

        # Randomly initialize the weights for the hidden layer
        torch.manual_seed(42)
        scale = 1.0 / np.sqrt(input_dim)
        self.W = nn.Parameter(torch.randn(input_dim, hidden_dim)*scale, requires_grad=False)
        self.b = nn.Parameter(torch.randn(hidden_dim)*scale, requires_grad=False)
        
        # Initialize the weights for the output layer
        self.V = nn.Linear(hidden_dim, output_dim, bias = True)

    def _get_H(self, X):
        # Compute the hidden layer output
        H = F.relu(X @ self.W + self.b)
        return H

    def fit(self, X, y):
        # Compute the hidden layer output
        H = self._get_H(X)
        HtH = H.T @ H
        lambda_I = self.lambda_reg * torch.eye(HtH.size(0))

        # Compute the output weights using least squares
        W_out = torch.linalg.pinv(HtH + lambda_I) @ (H.T @ y)
        self.V.weight.data = W_out[:-1, :] 
        self.V.bias.data = W_out[-1, :]     

    def predict(self, X):
        # Compute the hidden layer output
        H = self._get_H(X)
        # H_b = torch.cat([H, torch.ones(H.size(0), 1)], dim=1)
        V = torch.cat([self.V.weight.data, self.V.bias.data.unsqueeze(0)], dim=0)
        # Compute the output
        y_pred = H @ V
        return y_pred


class ELMRegressor():
    def __init__(self, n_hidden_units):
        self.n_hidden_units = n_hidden_units

    def fit(self, X, labels):
        X = np.column_stack([X, np.ones([X.shape[0], 1])])
        self.random_weights = np.random.randn(X.shape[1], self.n_hidden_units)
        G = np.tanh(X.dot(self.random_weights))
        self.w_elm = np.linalg.pinv(G).dot(labels)

    def predict(self, X):
        X = np.column_stack([X, np.ones([X.shape[0], 1])])
        G = np.tanh(X.dot(self.random_weights))
        return G.dot(self.w_elm)


class KernelELM(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, lambda_reg=1.0):
        super(KernelELM, self).__init__()
        self.hidden_dim = hidden_dim
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.lambda_reg = lambda_reg

    def _get_H(self, X):

        H = F.relu(X @ self.W)
        return H
    
    def fit(self, X, y):
        n_samples, n_lags = X.shape

        k_array = torch.arange(n_lags).reshape(-1, 1)
        lambdas = torch.rand(1, self.hidden_dim) * (0.5 - 0.001) + 0.001

        self.W = torch.exp(-lambdas * k_array)
        self.W = self.W / self.W.sum(axis=0, keepdims=True)

        H = self._get_H(X)
        H_mean = H.mean(axis=0, keepdims=True)
        y_mean = y.mean(axis=0, keepdims=True)
        
        H_c = H - H_mean
        y_c = y - y_mean
        
        reg = self.lambda_reg * torch.eye(H_c.shape[1])
        self.w_out = torch.linalg.solve(H_c.T @ H_c + reg, H_c.T @ y_c)
        self.bias_out = y_mean - H_mean @ self.w_out

    def predict(self, X):
        H = self._get_H(X)
        return H @ self.w_out + self.bias_out


class DualKernelELM():
    def __init__(self, n_hidden_ret=128, n_hidden_sq=128, alpha=50.0):
        self.n_hidden_ret = n_hidden_ret  # Nodes for Return Kernel (W1)
        self.n_hidden_sq = n_hidden_sq    # Nodes for Squared Return Kernel (W2)
        self.alpha = alpha                # Ridge regularization parameter

    def _generate_kernel_weights(self, n_lags, n_nodes):
        """Generates weights W where each column is an exponential decay curve exp(-lambda * k)"""
        k_array = np.arange(n_lags).reshape(-1, 1) # Lags [0, 1, ..., L-1]
        
        # Randomly sample decay parameters
        # lambdas = np.random.uniform(low=0.001, high=0.5, size=(1, n_nodes))
        #set all values of lambdas to 0.1 for testing
        lambdas = np.full((1, n_nodes), 0.1)
        
        # Exponential decay
        W = np.exp(-lambdas * k_array)
        
        # Normalize 
        W = W / W.sum(axis=0, keepdims=True)
        return W

    def fit(self, R1, R2, y):
        n_samples, n_lags = R1.shape
        
        self.W1 = self._generate_kernel_weights(n_lags, self.n_hidden_ret)
        self.W2 = self._generate_kernel_weights(n_lags, self.n_hidden_sq)
        
        self.b1 = np.random.randn(1, self.n_hidden_ret) * 0.1
        self.b2 = np.random.randn(1, self.n_hidden_sq) * 0.1

        # Activation function
        H1 = np.tanh(R1.dot(self.W1) + self.b1)
        H2 = np.tanh(R2.dot(self.W2) + self.b2)
        
        H = np.column_stack([H1, H2])

        self.H_mean = H.mean(axis=0, keepdims=True)
        self.y_mean = y.mean(axis=0, keepdims=True)

        H_centered = H - self.H_mean
        y_centered = y - self.y_mean

        # Regression
        # \beta = (H^T * H + alpha * I)^(-1) * H^T * Y
        dim = H_centered.shape[1]
        reg = self.alpha * np.eye(dim)
        
        # Solves for beta1 and beta2 simultaneously
        self.beta = np.linalg.solve(H_centered.T.dot(H_centered) + reg, H_centered.T.dot(y_centered))
        
        # \beta_0 = mean(y) - mean(H) * \beta
        self.beta0 = self.y_mean - self.H_mean.dot(self.beta)

    def predict(self, R1, R2):
        H1 = np.tanh(R1.dot(self.W1) + self.b1)
        H2 = np.tanh(R2.dot(self.W2) + self.b2)
        
        H = np.column_stack([H1, H2])
        
        return self.beta0 + H.dot(self.beta)

class LargeKernelELM(nn.Module):
    def __init__(self, X, y):
        n_samples, n_lags = X.shape

        self.W = np.random.randn(n_lags, n_samples)
        self.b = np.random.randn(1, n_lags)

        H = np.tanh(self.W.dot(X) + self.b)
        
