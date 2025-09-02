import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from collections import deque
import random
import json
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import os

# Paths to JSON files (replace with actual paths if needed)
ROOM_LAYOUT_PATH = 'room-layout (4).json'
CONSTRAINTS_PATH = 'enhanced_barrier_free_constraints.json'

# Load JSON from files
with open(ROOM_LAYOUT_PATH, 'r') as f:
    room_layout = json.load(f)

with open(CONSTRAINTS_PATH, 'r') as f:
    constraints = json.load(f)

# Model file path
MODEL_PATH = 'furniture_dqn_multi.pth'  # New model path for multi-item

# Updated: Multiple furniture items (example: add Bed and Coffee Table)
# In practice, load from room_layout['furniture'], but for demo, hardcode extras

FURNITURE_ITEMS = room_layout['furniture']  # Uncomment to load from JSON directly 

NUM_ITEMS = len(FURNITURE_ITEMS)

# Environment class (updated for multiple items)
class FurnitureArrangementEnv:
    def __init__(self):
        self.room_width = room_layout['room']['width']
        self.room_height = room_layout['room']['height']
        self.translate_step = constraints['llm_integration']['action_space']['translate_step_cm']
        self.rotation_angles = constraints['llm_integration']['action_space']['rotate_angles']
        self.num_rotations = len(self.rotation_angles)
        self.wall_clearance = constraints['clearance_requirements']['general_clearance']
        self.door_x_start = room_layout['openings'][0]['position']
        self.door_x_end = self.door_x_start + room_layout['openings'][0]['size']
        self.door_y = 0
        self.door_size = room_layout['openings'][0]['size']
        self.max_steps = 500  # Increase for more complexity
        
        # Per-item clearances from constraints
        self.front_clearances = {
            item['name']: constraints['furniture_specific_clearances'].get(item['name'], {}).get('front_clearance', 150)
            for item in FURNITURE_ITEMS
        }
        
        # Pairwise relationships (example from constraints; expand as needed)
        self.pairwise_min_dist = {"Sofa-Coffee Table": 40, "Coffee Table-Sofa": 40}  # From furniture_relationships
        self.pairwise_max_dist = {"Sofa-Coffee Table": 120, "Coffee Table-Sofa": 120}
        
        self.state_size = 3 * NUM_ITEMS  # [norm_x, norm_y, norm_rot] per item
        self.action_size = 6 * NUM_ITEMS  # 6 actions per item (left, right, up, down, rotate cw, ccw)
        
        self.reset()

    def reset(self):
        self.positions = np.array([[item['x'], item['y'], 0] for item in FURNITURE_ITEMS])  # [x, y, rot_index]
        self.steps = 0
        return self.get_state()

    def get_state(self):
        norm_state = np.zeros(self.state_size, dtype=np.float32)
        for i in range(NUM_ITEMS):
            norm_state[3*i] = self.positions[i, 0] / self.room_width
            norm_state[3*i + 1] = self.positions[i, 1] / self.room_height
            norm_state[3*i + 2] = self.positions[i, 2] / self.num_rotations
        return norm_state

    def get_dimensions(self, item_idx):
        item = FURNITURE_ITEMS[item_idx]
        angle = self.rotation_angles[int(self.positions[item_idx, 2])]
        w, d = item['width'], item['height']
        if angle % 180 == 90:
            return d, w
        return w, d

    def get_bounding_box(self, item_idx):
        x, y, _ = self.positions[item_idx]
        w, d = self.get_dimensions(item_idx)
        half_w, half_d = w / 2, d / 2
        return x - half_w, y - half_d, x + half_w, y + half_d

    def check_wall_collision(self, item_idx):
        min_x, min_y, max_x, max_y = self.get_bounding_box(item_idx)
        return min_x < 0 or max_x > self.room_width or min_y < 0 or max_y > self.room_height

    def check_door_block(self, item_idx):
        min_x, min_y, max_x, max_y = self.get_bounding_box(item_idx)
        door_area_max_y = self.door_y + self.door_size
        return min_y < door_area_max_y and max_y > self.door_y and max(min_x, self.door_x_start) < min(max_x, self.door_x_end)

    def check_front_clearance(self, item_idx):
        angle_idx = int(self.positions[item_idx, 2])
        angle = self.rotation_angles[angle_idx]
        min_x, min_y, max_x, max_y = self.get_bounding_box(item_idx)
        clearance = self.front_clearances[FURNITURE_ITEMS[item_idx]['name']]
        
        if angle == 0: return min_y - clearance >= 0
        elif angle == 90: return max_x + clearance <= self.room_width
        elif angle == 180: return max_y + clearance <= self.room_height
        elif angle == 270: return min_x - clearance >= 0
        return False

    def check_wall_clearance(self, item_idx):
        min_x, min_y, max_x, max_y = self.get_bounding_box(item_idx)
        return (min_x >= self.wall_clearance and self.room_width - max_x >= self.wall_clearance and
                min_y >= self.wall_clearance and self.room_height - max_y >= self.wall_clearance)

    def check_overlap(self, idx1, idx2):
        if idx1 == idx2: return False
        min_x1, min_y1, max_x1, max_y1 = self.get_bounding_box(idx1)
        min_x2, min_y2, max_x2, max_y2 = self.get_bounding_box(idx2)
        return not (max_x1 <= min_x2 or max_x2 <= min_x1 or max_y1 <= min_y2 or max_y2 <= min_y1)

    def check_pairwise_distances(self):
        for i in range(NUM_ITEMS):
            for j in range(i+1, NUM_ITEMS):
                name1, name2 = FURNITURE_ITEMS[i]['name'], FURNITURE_ITEMS[j]['name']
                pair_key = f"{name1}-{name2}"
                if pair_key in self.pairwise_min_dist:
                    dist = np.linalg.norm(self.positions[i, :2] - self.positions[j, :2])
                    min_d = self.pairwise_min_dist.get(pair_key, 0)
                    max_d = self.pairwise_max_dist.get(pair_key, float('inf'))
                    if dist < min_d or dist > max_d:
                        return False
        return True

    def is_valid_position(self):
        for i in range(NUM_ITEMS):
            if self.check_wall_collision(i) or self.check_door_block(i) or not self.check_front_clearance(i) or not self.check_wall_clearance(i):
                return False
            for j in range(i+1, NUM_ITEMS):
                if self.check_overlap(i, j):
                    return False
        return self.check_pairwise_distances()

    def step(self, action):
        self.steps += 1
        done = False
        reward = -1

        # Decode action: item_idx = action // 6, sub_action = action % 6
        item_idx = action // 6
        sub_action = action % 6

        if sub_action == 0: self.positions[item_idx, 0] -= self.translate_step
        elif sub_action == 1: self.positions[item_idx, 0] += self.translate_step
        elif sub_action == 2: self.positions[item_idx, 1] += self.translate_step
        elif sub_action == 3: self.positions[item_idx, 1] -= self.translate_step
        elif sub_action == 4: self.positions[item_idx, 2] = (self.positions[item_idx, 2] + 1) % self.num_rotations
        elif sub_action == 5: self.positions[item_idx, 2] = (self.positions[item_idx, 2] - 1) % self.num_rotations

        self.positions[:, 0] = np.clip(self.positions[:, 0], 0, self.room_width)
        self.positions[:, 1] = np.clip(self.positions[:, 1], 0, self.room_height)

        # Penalties
        overlap_penalty = 0
        for i in range(NUM_ITEMS):
            if self.check_wall_collision(i) or self.check_door_block(i):
                reward -= 50
            if not self.check_front_clearance(i):
                reward -= 20
            if not self.check_wall_clearance(i):
                reward -= 10
            for j in range(i+1, NUM_ITEMS):
                if self.check_overlap(i, j):
                    overlap_penalty -= 30

        reward += overlap_penalty

        if not self.check_pairwise_distances():
            reward -= 15

        if self.is_valid_position():
            reward += 100 * NUM_ITEMS  # Scale reward for multi-item
            done = True
        if self.steps >= self.max_steps:
            done = True

        return self.get_state(), reward, done

# DQN Model (input size updated)
class DQN(nn.Module):
    def __init__(self, state_size, action_size):
        super(DQN, self).__init__()
        self.fc1 = nn.Linear(state_size, 128)  # Increase hidden size for complexity
        self.fc2 = nn.Linear(128, 128)
        self.fc3 = nn.Linear(128, action_size)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)

# Training function (increase episodes if needed)
def train_model(env):
    state_size = env.state_size
    action_size = env.action_size

    policy_net = DQN(state_size, action_size)
    target_net = DQN(state_size, action_size)
    target_net.load_state_dict(policy_net.state_dict())
    target_net.eval()

    optimizer = optim.Adam(policy_net.parameters(), lr=0.001)
    memory = deque(maxlen=20000)  # Increase memory
    eps = 1.0
    EPS_END = 0.01
    EPS_DECAY = 0.995
    BATCH_SIZE = 64
    GAMMA = 0.99
    TARGET_UPDATE = 10
    EPISODES = 1000  # Increase for multi-item complexity

    for episode in range(EPISODES):
        state = env.reset()
        total_reward = 0
        done = False

        while not done:
            state_tensor = torch.from_numpy(state).unsqueeze(0)
            if random.random() < eps:
                action = random.randint(0, action_size - 1)
            else:
                with torch.no_grad():
                    action = policy_net(state_tensor).argmax().item()

            next_state, reward, done = env.step(action)
            memory.append((state, action, reward, next_state, done))
            state = next_state
            total_reward += reward

            if len(memory) >= BATCH_SIZE:
                batch = random.sample(memory, BATCH_SIZE)
                states, actions, rewards, next_states, dones = zip(*batch)

                states = torch.from_numpy(np.array(states))
                actions = torch.tensor(actions)
                rewards = torch.tensor(rewards)
                next_states = torch.from_numpy(np.array(next_states))
                dones = torch.tensor(dones)

                q_values = policy_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)
                next_q_values = target_net(next_states).max(1)[0]
                expected = rewards + GAMMA * next_q_values * (~dones)

                loss = F.mse_loss(q_values, expected)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        eps = max(EPS_END, eps * EPS_DECAY)

        if episode % TARGET_UPDATE == 0:
            target_net.load_state_dict(policy_net.state_dict())

        print(f"Episode {episode + 1}/{EPISODES}, Reward: {total_reward}, Eps: {eps:.4f}")

    torch.save(policy_net.state_dict(), MODEL_PATH)
    return policy_net

# Updated Visualization function
def visualize_room(env):
    fig, ax = plt.subplots()
    ax.set_xlim(0, env.room_width)
    ax.set_ylim(0, env.room_height)
    ax.set_aspect('equal')
    ax.set_title('Optimized Furniture Placement (Multi-Item)')

    # Draw room, door, windows (same as before)
    room = patches.Rectangle((0, 0), env.room_width, env.room_height, linewidth=2, edgecolor='black', facecolor='none')
    ax.add_patch(room)

    door = patches.Rectangle((env.door_x_start, env.door_y), env.door_x_end - env.door_x_start, 10, facecolor='blue', label='Door')
    ax.add_patch(door)

    for opening in room_layout['openings'][1:3]:
        win_y_start = opening['position']
        win_y_end = win_y_start + opening['size']
        win = patches.Rectangle((0, win_y_start), 10, win_y_end - win_y_start, facecolor='green', label='Window' if 'Window' not in [p.get_label() for p in ax.patches] else '')
        ax.add_patch(win)

    for opening in room_layout['openings'][3:5]:
        win_y_start = opening['position']
        win_y_end = win_y_start + opening['size']
        win = patches.Rectangle((env.room_width - 10, win_y_start), 10, win_y_end - win_y_start, facecolor='green')
        ax.add_patch(win)

    # Draw all furniture
    colors = ['red', 'purple', 'orange']  # Per item
    for i in range(NUM_ITEMS):
        min_x, min_y, max_x, max_y = env.get_bounding_box(i)
        w = max_x - min_x
        h = max_y - min_y
        item = patches.Rectangle((min_x, min_y), w, h, facecolor=colors[i], label=FURNITURE_ITEMS[i]['name'])
        ax.add_patch(item)
        ax.text(env.positions[i, 0], env.positions[i, 1], f'Rot: {env.rotation_angles[int(env.positions[i, 2])]}°', ha='center', va='center', color='white')

    plt.legend()
    plt.show()

# Evaluation function (updated for multi-item; same logic)
def evaluate_model(env, policy_net, num_episodes=100):
    policy_net.eval()
    episode_rewards = []
    successes = []
    steps_to_success = []
    
    for _ in range(num_episodes):
        state = env.reset()
        total_reward = 0
        done = False
        steps = 0
        
        while not done and steps < env.max_steps:
            state_tensor = torch.from_numpy(state).unsqueeze(0)
            action = policy_net(state_tensor).argmax().item()
            state, reward, done = env.step(action)
            total_reward += reward
            steps += 1
        
        episode_rewards.append(total_reward)
        is_success = env.is_valid_position()
        successes.append(is_success)
        if is_success:
            steps_to_success.append(steps)
    
    avg_reward = np.mean(episode_rewards)
    success_rate = np.mean(successes) * 100
    avg_steps = np.mean(steps_to_success) if steps_to_success else float('inf')
    max_reward = np.max(episode_rewards)
    
    print("\nModel Performance Metrics:")
    print(f"- Average Episode Reward: {avg_reward:.2f}")
    print(f"- Success Rate: {success_rate:.2f}%")
    print(f"- Average Steps to Success: {avg_steps:.2f}" if steps_to_success else "- Average Steps to Success: N/A (no successes)")
    print(f"- Max Reward Achieved: {max_reward:.2f}")
    
    plt.hist(episode_rewards, bins=20)
    plt.title('Episode Reward Distribution')
    plt.xlabel('Reward')
    plt.ylabel('Frequency')
    plt.show()

if __name__ == "__main__":
    env = FurnitureArrangementEnv()
    state_size = env.state_size
    action_size = env.action_size

    if not os.path.exists(MODEL_PATH):
        print("Training model for multiple items...")
        policy_net = train_model(env)
    else:
        print("Loading existing multi-item model...")
        policy_net = DQN(state_size, action_size)
        policy_net.load_state_dict(torch.load(MODEL_PATH))

    evaluate_model(env, policy_net)

    policy_net.eval()
    state = env.reset()
    done = False
    steps = 0
    while not done and steps < env.max_steps:
        state_tensor = torch.from_numpy(state).unsqueeze(0)
        action = policy_net(state_tensor).argmax().item()
        state, _, done = env.step(action)
        steps += 1

    print(f"\nExample Optimized Positions:")
    for i in range(NUM_ITEMS):
        print(f"{FURNITURE_ITEMS[i]['name']}: ({env.positions[i, 0]}, {env.positions[i, 1]}), Rotation: {env.rotation_angles[int(env.positions[i, 2])]} degrees")
    visualize_room(env)