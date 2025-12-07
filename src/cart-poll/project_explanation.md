# Cart-Poll MLX Project Explanation

This document provides a detailed breakdown of the Cart-Pole Reinforcement Learning project implemented using Apple's **MLX** framework. It covers the neural network architecture, the DQN Agent's logic, and how the learning process works step-by-step.

## 1. The Model (`model.py`)

The `QNetwork` class defines the brain of our agent. It approximates the Q-value function $Q(s, a)$, which estimates the expected future reward for taking action $a$ in state $s$.

### Architecture
The network is a simple Multi-Layer Perceptron (MLP) with three linear layers:

```python
class QNetwork(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=64):
        super().__init__()
        self.l1 = nn.Linear(state_dim, hidden_dim)
        self.l2 = nn.Linear(hidden_dim, hidden_dim)
        self.l3 = nn.Linear(hidden_dim, action_dim)
```
1.  **Input Layer (`l1`)**: Takes the environment state (size `state_dim`, e.g., 4 for CartPole: cart position, cart velocity, pole angle, pole angular velocity) and projects it to a hidden size of `64`.
2.  **Hidden Layer (`l2`)**: Maps the hidden features to another set of hidden features (size `64` -> `64`). This adds depth and capacity to learn non-linear patterns.
3.  **Output Layer (`l3`)**: Maps the final hidden features to the action space (size `action_dim`, e.g., 2 for CartPole: move left, move right).

### Forward Pass (Data Flow)
The `__call__` method defines how data moves through these layers:

```python
def __call__(self, x):
    x = nn.relu(self.l1(x))
    x = nn.relu(self.l2(x))
    return self.l3(x)
```

1.  **Input `x`**: A batch of state vectors (shape: `[Batch Size, State Dim]`).
2.  **`l1` + ReLU**: The input is transformed linearly, then passed through the **ReLU** activation function (`max(0, x)`), which introduces non-linearity.
3.  **`l2` + ReLU**: The features are transformed again and passed through another ReLU.
4.  **`l3` (Output)**: The final linear transformation produces raw scores (Q-values) for each possible action. **Crucially, there is no activation function here** because Q-values can be positive or negative (representing expected rewards).

---

## 2. The DQNAgent (`agent.py`)

The `DQNAgent` orchestrates the interaction with the environment and the training process. It manages two copies of the neural network: the **Policy Network** (`self.model`) and the **Target Network** (`self.target_model`).

### Initialization
```python
self.model = QNetwork(state_dim, action_dim)
self.target_model = QNetwork(state_dim, action_dim)
self.sync_target_network()
self.optimizer = optim.Adam(learning_rate=lr)
```
-   **Policy Network (`model`)**: Utilized to potential actions to take in the environment. This is the network that is constantly updated training.
-   **Target Network (`target_model`)**: A copy of the policy network used to calculate stable "ground truth" targets during training. It is updated less frequently to prevent moving target instability.
-   **Optimizer**: Uses **Adam** to update the `model`'s weights based on calculated gradients.

### Decision Making (`act`)
The agent chooses actions using an **Epsilon-Greedy Strategy**:

```python
def act(self, state, training=True):
    if training and np.random.rand() < self.epsilon:
        return np.random.randint(self.action_dim)
    
    state_mx = mx.array(state)
    # ... handle batch dimension ...
    q_values = self.model(state_mx)
    return int(mx.argmax(q_values, axis=1).item())
```

1.  **Exploration**: With probability `epsilon`, pick a random action. This allows the agent to discover new strategies.
2.  **Exploitation**: Otherwise, query the `model` with the current `state`. The model outputs Q-values for all actions. `mx.argmax` selects the action with the highest Q-value.

### Learning Logic (`learn`)
This is the core implementation of the Deep Q-Learning algorithm.

#### 1. Sampling
```python
batch = replay_buffer.sample(self.batch_size)
states, actions, rewards, next_states, done = batch
# ... convert all to mx.array ...
```
The agent samples a random batch of past experiences `(state, action, reward, next_state, done)` from the `ReplayBuffer`. This breaks correlation between consecutive steps, stabilizing training.

#### 2. Target Calculation (Bellman Equation)
We need to calculate the "target" Q-value—the best guess of what the Q-value *should* have been.

```python
next_q_values = self.target_model(next_states_mx)
max_next_q_values = mx.max(next_q_values, axis=1)
targets = rewards_mx + (1 - done_mx) * self.gamma * max_next_q_values
```
-   **Next State Value**: We pass `next_states` through the **Target Network** (not the main model) to estimate the value of the future state. We take the maximum Q-value (`mx.max`) achievable in that next state.
-   **Bellman Update**: 
    $$ Target = R + \gamma \cdot \max_a Q_{target}(s', a) $$
    If the episode ended (`done` is 1), the future value is 0, so the target is just the `reward`.

#### 3. Loss Calculation
The loss function measures the error between the Model's prediction and the Target.

```python
def loss_fn(self, model, states, actions, targets):
    q_values = model(states)
    
    # We only care about the Q-value of the action we actually took
    batch_indices = mx.arange(states.shape[0])
    selected_q_values = q_values[batch_indices, actions]
    
    return nn.losses.mse_loss(selected_q_values, targets)
```
-   **Gathering Q-values**: `q_values` contains scores for *all* actions. We use advanced indexing `[batch_indices, actions]` to pick only the Q-value corresponding to the action executed in the replay buffer entry.
-   **MSE Loss**: We minimize the Mean Squared Error between the `selected_q_values` (prediction) and `targets` (ground truth).

#### 4. Optimization (MLX Specifics)
MLX uses a functional approach to gradients.

```python
# In __init__:
self.loss_and_grad_fn = nn.value_and_grad(self.model, self.loss_fn)

# In learn:
loss, grads = self.loss_and_grad_fn(self.model, states_mx, actions_mx, targets)
self.optimizer.update(self.model, grads)
```
-   **`nn.value_and_grad`**: Wraps the `loss_fn`. When called, it returns both the loss value AND the gradients of the loss with respect to `model` parameters.
-   **`self.optimizer.update`**: Applies the calculated gradients to the `model`'s weights.

## 3. Summary of Data Flow
1.  **Environment** provides `state`.
2.  **Agent** calls `act(state)`.
    -   `state` $\rightarrow$ `model` $\rightarrow$ `q_values` $\rightarrow$ `argmax` $\rightarrow$ `action`.
3.  **Environment** executes `action`, returns `next_state`, `reward`, `done`.
4.  Tuple `(s, a, r, s', d)` stored in **Replay Buffer**.
5.  During **Training**:
    -   Batch sampled from Buffer.
    -   `model` predicts $Q(s, a)$.
    -   `target_model` predicts $Q(s', a')$.
    -   Loss calculated between prediction and target.
    -   `optimizer` updates `model` weights.
