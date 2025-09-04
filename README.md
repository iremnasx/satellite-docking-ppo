# satellite-docking-ppo
Autonomous satellite docking simulation using Reinforcement Learning (PPO).

## Overview
This project develops an autonomous satellite docking framework using **Proximal Policy Optimization (PPO)**.  
The system models both **translational** (HCW equations) and **rotational** dynamics, integrates **obstacle avoidance**, and introduces **sensor noise** to simulate realistic conditions in **Low Earth Orbit (LEO)**.

The agent learns to perform safe and fuel-efficient docking maneuvers under multiple constraints:
- Docking accuracy  
- Obstacle avoidance  
- Fuel efficiency  
- Velocity and acceleration limits  
- Robustness against disturbances  

The work was carried out within the **Control and Automation Engineering Department, Istanbul Technical University** (2024–2025).

## Project Structure
- `satellite_docking_env.py` → Custom Gymnasium environment (HCW dynamics, yaw rotation, obstacles, reward shaping).  
- `trainagent.py` → PPO training pipeline with evaluation and checkpointing (Stable-Baselines3).  
- `testAgent.py` → Simulation, animation, and detailed performance visualization.  

## Key Features
- **Physics-based environment** using HCW equations.  
- **Continuous control actions**: translational thrust (Fx, Fy) and yaw torque (τ).  
- **Reward shaping** combining progress, safety, efficiency, and alignment criteria.  
- **Robust training setup**: random initial states, dynamic obstacle placement, sensor noise.  
- **Visualization tools**: animated docking sequences, trajectory plots, reward curves, velocity and alignment diagnostics.

## Installation
```bash
# Clone repository
git clone https://github.com/iremnasx/satellite-docking-ppo.git
cd satellite-docking-ppo

# Create virtual environment (optional)
python -m venv venv
source venv/bin/activate   # Linux/macOS
venv\Scripts\activate      # Windows

# Install dependencies
pip install -r requirements.txt
