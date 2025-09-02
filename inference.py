import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import json

# Load the room layout (hardcoded as before)
ROOM_LAYOUT_JSON = '''
{
  "room": {
    "width": 800,
    "height": 600
  },
  "furniture": [
    {
      "name": "Sofa",
      "x": 314,
      "y": 398,
      "width": 200,
      "height": 90,
      "zHeight": "85",
      "rotation": 0
    }
  ],
  "openings": [
    {
      "type": "door",
      "wall": "bottom",
      "position": 360,
      "size": 90,
      "openingHeight": "210"
    },
    {
      "type": "window",
      "wall": "left",
      "position": 33,
      "size": 120,
      "openingHeight": "100",
      "heightFromGround": "90"
    },
    {
      "type": "window",
      "wall": "left",
      "position": 452,
      "size": 120,
      "openingHeight": "100",
      "heightFromGround": "90"
    },
    {
      "type": "window",
      "wall": "right",
      "position": 21,
      "size": 120,
      "openingHeight": "100",
      "heightFromGround": "90"
    },
    {
      "type": "window",
      "wall": "right",
      "position": 437,
      "size": 120,
      "openingHeight": "100",
      "heightFromGround": "90"
    }
  ]
}
'''

room_layout = json.loads(ROOM_LAYOUT_JSON)

# Environment class (same as in training script)
class FurnitureArrangementEnv:
    def __init__(self):
        self.room_width = room_layout['room']['width']
        self.room_height = room_layout['room']['height']
        self.sofa_base_width = room_layout['furniture'][0]['width']
        self.sofa_base_depth = room_layout['furniture'][0]['height']  # Depth in 2D
        self.translate_step = 5  # From constraints
        self.rotation_angles = [0, 90, 180, 270]
        self.num_rotations = len(self.rotation_angles)
        self.front_clearance = 150  # Sofa front clearance
        self.wall_clearance = 90  # General clearance
        self.door_x_start = room_layout['openings'][0]['position']
        self.door_x_end = self.door_x_start + room_layout['openings'][0]['size']
        self.door_y = 0
        self.door_size = room_layout['openings'][0]['size']
        self.max_steps = 200
        
        self.state_size = 3
        self.action_size = 6
        
        self.reset()

    def reset(self):
        self.x = room_layout['furniture'][0]['x']
        self.y = room_layout['furniture'][0]['y']
        self.rotation_index = 0
        self.steps = 0
        return self.get_state()

    def get_state(self):
        norm_x = self.x / self.room_width
        norm_y = self.y / self.room_height
        norm_rot = self.rotation_index / self.num_rotations
        return np.array([norm_x, norm_y, norm_rot], dtype=np.float32)

    def get_current_dimensions(self):
        angle = self.rotation_angles[self.rotation_index]
        if angle % 180 == 90:
            return self.sofa_base_depth, self.sofa_base_width
        else:
            return self.sofa_base_width, self.sofa_base_depth

    def get_bounding_box(self):
        w, d = self.get_current_dimensions()
        half_w = w / 2
        half_d = d / 2
        return self.x - half_w, self.y - half_d, self.x + half_w, self.y + half_d

    def check_wall_collision(self):
        min_x, min_y, max_x, max_y = self.get_bounding_box()
        return min_x < 0 or max_x > self.room_width or min_y < 0 or max_y > self.room_height

    def check_door_block(self):
        min_x, min_y, max_x, max_y = self.get_bounding_box()
        door_area_max_y = self.door_y + self.door_size  # Simplified
        if min_y < door_area_max_y and max_y > self.door_y and max(min_x, self.door_x_start) < min(max_x, self.door_x_end):
            return True
        return False

    def check_front_clearance(self):
        angle = self.rotation_angles[self.rotation_index]
        min_x, min_y, max_x, max_y = self.get_bounding_box()
        
        if angle == 0:  # Front -y
            return min_y - self.front_clearance >= 0
        elif angle == 90:  # Front +x
            return max_x + self.front_clearance <= self.room_width
        elif angle == 180:  # Front +y
            return max_y + self.front_clearance <= self.room_height
        elif angle == 270:  # Front -x
            return min_x - self.front_clearance >= 0
        return False

    def check_wall_clearance(self):
        min_x, min_y, max_x, max_y = self.get_bounding_box()
        return (min_x >= self.wall_clearance and self.room_width - max_x >= self.wall_clearance and
                min_y >= self.wall_clearance and self.room_height - max_y >= self.wall_clearance)

    def is_valid_position(self):
        return not self.check_wall_collision() and not self.check_door_block() and self.check_front_clearance() and self.check_wall_clearance()

    def step(self, action):
        self.steps += 1
        done = False
        reward = -1

        if action == 0: self.x -= self.translate_step
        elif action == 1: self.x += self.translate_step
        elif action == 2: self.y += self.translate_step
        elif action == 3: self.y -= self.translate_step
        elif action == 4: self.rotation_index = (self.rotation_index + 1) % self.num_rotations
        elif action == 5: self.rotation_index = (self.rotation_index - 1) % self.num_rotations

        self.x = np.clip(self.x, 0, self.room_width)
        self.y = np.clip(self.y, 0, self.room_height)

        if self.check_wall_collision() or self.check_door_block():
            reward -= 50
        if not self.check_front_clearance():
            reward -= 20
        if not self.check_wall_clearance():
            reward -= 10
        if self.is_valid_position():
            reward += 100
            done = True
        if self.steps >= self.max_steps:
            done = True

        return self.get_state(), reward, done

# DQN class (same as training)
class DQN(nn.Module):
    def __init__(self, state_size, action_size):
        super(DQN, self).__init__()
        self.fc1 = nn.Linear(state_size, 64)
        self.fc2 = nn.Linear(64, 64)
        self.fc3 = nn.Linear(64, action_size)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)

# Function to visualize
def visualize_room(env):
    fig, ax = plt.subplots()
    ax.set_xlim(0, env.room_width)
    ax.set_ylim(0, env.room_height)
    ax.set_aspect('equal')
    ax.set_title('Optimized Furniture Placement')

    # Draw room
    room = patches.Rectangle((0, 0), env.room_width, env.room_height, linewidth=2, edgecolor='black', facecolor='none')
    ax.add_patch(room)

    # Draw door (bottom wall)
    door = patches.Rectangle((env.door_x_start, env.door_y), env.door_x_end - env.door_x_start, 10, facecolor='blue', label='Door')
    ax.add_patch(door)

    # Draw windows
    # Left wall windows
    for opening in room_layout['openings'][1:3]:  # Left windows
        win_y_start = opening['position']
        win_y_end = win_y_start + opening['size']
        win = patches.Rectangle((0, win_y_start), 10, win_y_end - win_y_start, facecolor='green', label='Window' if 'label' not in ax.patches else None)
        ax.add_patch(win)

    # Right wall windows
    for opening in room_layout['openings'][3:5]:  # Right windows
        win_y_start = opening['position']
        win_y_end = win_y_start + opening['size']
        win = patches.Rectangle((env.room_width - 10, win_y_start), 10, win_y_end - win_y_start, facecolor='green')
        ax.add_patch(win)

    # Draw sofa
    min_x, min_y, max_x, max_y = env.get_bounding_box()
    sofa_width = max_x - min_x
    sofa_height = max_y - min_y
    sofa = patches.Rectangle((min_x, min_y), sofa_width, sofa_height, facecolor='red', label='Sofa')
    ax.add_patch(sofa)

    # Indicate rotation with an arrow or text
    ax.text(env.x, env.y, f'Rot: {env.rotation_angles[env.rotation_index]}°', ha='center', va='center', color='white')

    plt.legend()
    plt.show()

if __name__ == "__main__":
    env = FurnitureArrangementEnv()
    state_size = env.state_size
    action_size = env.action_size

    policy_net = DQN(state_size, action_size)
    policy_net.load_state_dict(torch.load('furniture_dqn.pth'))
    policy_net.eval()

    state = env.reset()
    done = False
    while not done:
        state_tensor = torch.from_numpy(state).unsqueeze(0)
        action = policy_net(state_tensor).argmax().item()
        state, _, done = env.step(action)

    print(f"Optimized Position: ({env.x}, {env.y}), Rotation: {env.rotation_angles[env.rotation_index]} degrees")
    visualize_room(env)