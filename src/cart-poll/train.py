import gymnasium as gym
import numpy as np
import wandb
from agent import DQNAgent
from replay_buffer import ReplayBuffer
import itertools
import os

def train():
    # Initialize wandb
    wandb.init(project="cartpole-dqn", name="mlx-dqn-run")
    
    env = gym.make('CartPole-v1')
    
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    
    agent = DQNAgent(state_dim, action_dim)
    buffer = ReplayBuffer(10000, state_dim, action_dim)
    
    target_update_freq = 10
    
    if not os.path.exists("./model"):
        os.makedirs("./model")

    # Infinite loop
    for episode in itertools.count():
        state, _ = env.reset()
        total_reward = 0
        done = False
        episode_loss = 0
        steps = 0
        
        while not done:
            action = agent.act(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            buffer.add(state, action, reward, next_state, done)
            
            loss = agent.learn(buffer)
            if loss is not None:
                episode_loss += loss
                steps += 1
            
            state = next_state
            total_reward += reward
            
        agent.update_epsilon()
        
        avg_loss = episode_loss / steps if steps > 0 else 0
        
        # Log metrics to wandb
        wandb.log({
            "episode": episode,
            "reward": total_reward,
            "epsilon": agent.epsilon,
            "loss": avg_loss
        })
        
        if episode % target_update_freq == 0:
            agent.sync_target_network()
            
        if episode % 10 == 0:
            print(f"Episode: {episode}, Reward: {total_reward}, Epsilon: {agent.epsilon:.2f}, Loss: {avg_loss:.4f}")
            
        # Save model every 500 episodes
        if episode > 0 and episode % 500 == 0:
            save_path = f"./model/cartpole_{episode}.safetensors"
            agent.save(save_path)
            print(f"Model saved to {save_path}")
            # Also overwrite the 'final' or 'latest' model for easy access
            agent.save("./model/cartpole_latest.safetensors")

if __name__ == "__main__":
    train()
