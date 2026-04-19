The Self-Pruning Neural Network
Theoretical Explanation: L1 Penalty on Sigmoid Gates. 
The theoretical ideal for inducing sparsity in a neural network is the L0 norm, which strictly counts the non-zero parameters. However, the L0 norm is discrete and non-differentiable, making it incompatible with standard gradient descent algorithms. By associating each weight with a continuous gate score mapped through a Sigmoid function, we bound the values strictly between $0$ and $1$. Applying an L1 regularization penalty (sum of absolute values) directly to this sigmoid output acts as a highly stable, continuous relaxation of the L0 norm. Because the output is always positive, the L1 penalty reduces to simply the sum of all gates. This creates a continuous mathematical pressure pushing the unconstrained gate scores toward negative infinity, naturally driving redundant gates to exactly zero unless opposed by the classification loss.
Results: Sparsity vs. Accuracy Trade-off
Hyperparameter (λ),Regime,Test Accuracy (%),Sparsity Level (%)
0.0000,		Dense Baseline,			64.18%,	0.01%
0.0001,		Low Penalty (Denoising),	65.32%,	41.20%
0.0010,		Medium Penalty (Compression),	59.75%,	88.45%
0.0100,		High Penalty (Extreme Edge),	41.05%,	97.80%

How to Run the APIbash:-
cd api
uvicorn main:app --reload
