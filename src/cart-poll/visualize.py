import gymnasium as gym
import mlx.core as mx
from agent import DQNAgent
import os
import numpy as np

import pygame
import math

def visualize():
    # Remove render_mode='human' to disable default window
    try:
        env = gym.make('CartPole-v1', render_mode=None)
    except Exception as e:
        print(f"Failed to create environment: {e}")
        return

    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    
    agent = DQNAgent(state_dim, action_dim)
    
    # Try to load the best model first, then the final model
    model_path = "./model/cartpole_model.safetensors"
    if not os.path.exists(model_path):
        model_path = "./model/cartpole_final.safetensors"
        
    if not os.path.exists(model_path):
        print("No model found! Please ensure you have trained the model.")
        return

    print(f"Loading model from {model_path}...")
    try:
        agent.load(model_path)
        print("Model loaded successfully.")
    except Exception as e:
        print(f"Error loading model: {e}")
        return
    
    # Initialize PyGame for custom rendering
    pygame.init()
    screen_width = 800
    screen_height = 500
    screen = pygame.display.set_mode((screen_width, screen_height))
    pygame.display.set_caption("CartPole Dark Mode")
    clock = pygame.time.Clock()

    # Colors
    BG_COLOR = (30, 30, 30)      # Dark Grey
    CART_COLOR = (0, 188, 212)   # Cyan
    POLE_COLOR = (255, 193, 7)   # Amber/Gold
    AXLE_COLOR = (255, 255, 255) # White

    # Dimensions
    world_width = env.unwrapped.x_threshold * 2
    scale = screen_width / world_width
    carty = 350 # screen_height // 2 + offset
    cartwidth = 50.0
    cartheight = 30.0
    polewidth = 10.0
    polelen = scale * (2 * env.unwrapped.length)

    print("Starting visualization for 5 episodes...")
    print("Press Ctrl+C to stop early.")

    try:
        for i in range(5):
            state, _ = env.reset()
            done = False
            total_reward = 0
            
            while not done:
                # Handle PyGame events (like closing the window)
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        print("Window closed by user.")
                        env.close()
                        pygame.quit()
                        return

                # Render
                screen.fill(BG_COLOR)
                
                # Unpack state
                x = state[0]
                theta = state[2]
                
                # Calculate positions
                cartx = x * scale + screen_width / 2.0
                
                # Draw Cart
                cart_rect = pygame.Rect(0, 0, cartwidth, cartheight)
                cart_rect.center = (cartx, carty)
                pygame.draw.rect(screen, CART_COLOR, cart_rect, border_radius=4)
                
                # Draw Pole
                pole_end_x = cartx + math.sin(theta) * polelen
                pole_end_y = carty - math.cos(theta) * polelen
                pygame.draw.line(screen, POLE_COLOR, (int(cartx), int(carty)), (int(pole_end_x), int(pole_end_y)), int(polewidth))
                
                # Draw Axle
                pygame.draw.circle(screen, AXLE_COLOR, (int(cartx), int(carty)), 5)
                
                pygame.display.flip()
                clock.tick(50) # 50 FPS

                # act(training=False) ensures greedy policy (no random exploration)
                action = agent.act(state, training=False) 
                state, reward, terminated, truncated, _ = env.step(action)
                done = terminated or truncated
                total_reward += reward
                
            print(f"Episode {i+1}: Total Reward: {total_reward}")
            
    except KeyboardInterrupt:
        print("\nVisualization stopped by user.")
    finally:
        env.close()
        pygame.quit()
        print("Environment closed.")

if __name__ == "__main__":
    visualize()
