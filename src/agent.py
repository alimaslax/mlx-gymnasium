import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
import random
from model import QNetwork

class DQNAgent:
    def __init__(self, state_dim, action_dim, lr=1e-3, gamma=0.99, batch_size=64, epsilon_start=1.0, epsilon_end=0.01, epsilon_decay=0.995):
        self.action_dim = action_dim
        self.gamma = gamma
        self.batch_size = batch_size
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay

        self.model = QNetwork(state_dim, action_dim)
        self.target_model = QNetwork(state_dim, action_dim)
        
        # Initialize target model weights to match model
        self.sync_target_network()
        
        self.optimizer = optim.Adam(learning_rate=lr)

        # Loss function state
        self.loss_and_grad_fn = nn.value_and_grad(self.model, self.loss_fn)

    def sync_target_network(self):
        # Access parameters and update target
        # MLX requires explicit parameter updating or loading
        # We can just copy the weights
        # Actually in MLX, models are updated by updating their parameters.
        # We can iterate and copy.
        self.target_model.update(self.model.parameters())

    def act(self, state, training=True):
        if training and np.random.rand() < self.epsilon:
            return np.random.randint(self.action_dim)
        
        # Determine action using model
        # state is numpy, convert to mx
        state_mx = mx.array(state)
        # Add batch dimension if single state
        if len(state_mx.shape) == 1:
            state_mx = mx.expand_dims(state_mx, 0)
            
        q_values = self.model(state_mx)
        return int(mx.argmax(q_values, axis=1).item())

    def loss_fn(self, model, states, actions, targets):
        q_values = model(states)
        # Select Q-values for the specific actions taken
        # Create an index array
        batch_indices = mx.arange(states.shape[0])
        # actions is (batch,), indices is (batch,)
        # We need to gather (batch, action_dim)
        
        # MLX indexing: q_values[mx.arange(batch), actions]
        # But mlx indexing might be slightly different for advanced indexing compared to pytorch/numpy in some versions, 
        # but modern MLX supports this.
        
        # q_values is [Batch, ActionDim]
        # actions is [Batch]
        
        selected_q_values = q_values[batch_indices, actions]
        
        return nn.losses.mse_loss(selected_q_values, targets)

    def learn(self, replay_buffer):
        if replay_buffer.size < self.batch_size:
            return None

        batch = replay_buffer.sample(self.batch_size)
        states, actions, rewards, next_states, done = batch

        states_mx = mx.array(states)
        actions_mx = mx.array(actions)
        rewards_mx = mx.array(rewards)
        next_states_mx = mx.array(next_states)
        done_mx = mx.array(done)

        # Compute targets using target network
        # Detach not strictly needed in MLX as gradients are functional, but good to remember we don't differentiate through target
        next_q_values = self.target_model(next_states_mx)
        max_next_q_values = mx.max(next_q_values, axis=1)
        targets = rewards_mx + (1 - done_mx) * self.gamma * max_next_q_values

        # Compute loss and gradients
        loss, grads = self.loss_and_grad_fn(self.model, states_mx, actions_mx, targets)
        
        # Update model
        self.optimizer.update(self.model, grads)

        return loss.item()

    def update_epsilon(self):
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

    def save(self, path):
        self.model.save_weights(path)
        
    def load(self, path):
        self.model.load_weights(path)
        self.sync_target_network()
