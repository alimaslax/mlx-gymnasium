# Q-Learning with MLX for CartPole-v1

This repository contains a Deep Q-Network (DQN) implementation for the CartPole-v1 environment using Apple's MLX framework.

## Requirements

- Python 3
- `mlx`
- `gymnasium`
- `numpy`

Install dependencies:
```bash
uv pip install -r requirements.txt
```

## Weights & Biases Setup

This project uses Weights & Biases (WandB) for experiment tracking. Before running the training script, you need to log in to your WandB account:
```bash
wandb login
```
If you don't have an account, you can sign up at [wandb.ai](https://wandb.ai/site).

## How to Run

To train the agent:
```bash
python train.py
```

## Model Saving and Loading

The agent's model weights are saved in the `./model` directory relative to the script.

- **Solved Model**: When the agent achieves a reward of 475 or higher (solving CartPole-v1), the model is saved to `./model/cartpole_model.safetensors`.
- **Final Model**: At the end of the training loop (500 episodes by default), the model is saved to `./model/cartpole_final.safetensors`.

To load the model, you can use the `agent.load(path)` method in your scripts (example not currently provided in `train.py` but available in `DQNAgent` class).


```bash
Episode: 940, Reward: 500.0, Epsilon: 0.01, Loss: 9.1493
Episode: 950, Reward: 246.0, Epsilon: 0.01, Loss: 12.2182
Episode: 960, Reward: 500.0, Epsilon: 0.01, Loss: 9.5834
Episode: 970, Reward: 500.0, Epsilon: 0.01, Loss: 9.3703
Episode: 980, Reward: 500.0, Epsilon: 0.01, Loss: 10.5986
Episode: 990, Reward: 18.0, Epsilon: 0.01, Loss: 4.8445
Episode: 1000, Reward: 500.0, Epsilon: 0.01, Loss: 12.1018
Model saved to ./model/cartpole_1000.safetensors
Episode: 1010, Reward: 500.0, Epsilon: 0.01, Loss: 10.3774
Episode: 1020, Reward: 500.0, Epsilon: 0.01, Loss: 9.4943
Episode: 1030, Reward: 500.0, Epsilon: 0.01, Loss: 10.5660
```