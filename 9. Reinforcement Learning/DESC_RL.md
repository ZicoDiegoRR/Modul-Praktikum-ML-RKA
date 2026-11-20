# Deep Learning Reinforcement Learning: Unitree's Go2 Robot Simulation Trained with MjLab Through MuJoCo Physics Engine

This comprehensive guide details the complete end-to-end pipeline for training a robust locomotion policy for the **Unitree Go2 quadruped robot** from scratch. By leveraging **MjLab** and the high-performance **MuJoCo physics engine**, you can train deep reinforcement learning policies and successfully deploy them to real-time interactive simulations.

---

## 1. System Overview & Hardware Requirements

Because reinforcement learning simulation relies heavily on parallel environment rollouts and neural network backpropagation, your hardware and software stack must be optimized for GPU-accelerated physics (`mujoco-warp`).

### Tested Hardware Specifications
* **CPU:** AMD Ryzen 7 8845HS
* **GPU:** NVIDIA RTX 4050 Mobile (6 GB VRAM)
* **RAM:** 16 GB DDR5 RAM

### Neural Network Architecture
The reinforcement learning agent uses Actor-Critic architectures mapped as follows:

* **Actor Model:** Processes a 47-dimensional observation vector through a multi-layer perceptron with ELU activations, utilizing empirical normalization and a Gaussian distribution for continuous action sampling.
```txt
    Actor Model: MLPModel(
      (obs_normalizer): EmpiricalNormalization()
      (distribution): GaussianDistribution()
      (mlp): MLP(
        (0): Linear(in_features=47, out_features=512, bias=True)
        (1): ELU(alpha=1.0)
        (2): Linear(in_features=512, out_features=256, bias=True)
        (3): ELU(alpha=1.0)
        (4): Linear(in_features=256, out_features=128, bias=True)
        (5): ELU(alpha=1.0)
        (6): Linear(in_features=128, out_features=12, bias=True)
      )
    )
```

* **Critic Model:** Evaluates a 74-dimensional state representation during training to estimate the value function.
```txt
    Critic Model: MLPModel(
      (obs_normalizer): EmpiricalNormalization()
      (mlp): MLP(
        (0): Linear(in_features=74, out_features=512, bias=True)
        (1): ELU(alpha=1.0)
        (2): Linear(in_features=512, out_features=256, bias=True)
        (3): ELU(alpha=1.0)
        (4): Linear(in_features=256, out_features=128, bias=True)
        (5): ELU(alpha=1.0)
        (6): Linear(in_features=128, out_features=1, bias=True)
      )
    )
```
---

## 2. Environment Setup

A **Conda environment running Python 3.11** is mandatory for compatibility with Warp, MuJoCo, and MjLab libraries.

### Step 1: Create and Activate Conda Environment

  ```bash
  conda create -n mjlab python=3.11 -y
  conda activate mjlab
  ```

### Step 2: Install MjLab Repository
Navigate into the repository directory and perform an editable installation:

  ```bash
  cd path/to/Modul-Praktikum-ML-RKA/9. Reinforcement Learning/unitree_rl_mjlab 
  pip install -e .
  ```

### Step 3: Install Parent Requirements
Return to the parent directory containing your configuration files and install the required dependencies:

  ```bash
  cd ..
  pip install -r requirements.txt
  ```

#### requirements.txt

```    
    mujoco==3.5.0
    mujoco-warp==3.5.0
    warp-lang==1.12.0
    mjlab==1.2.0
    onnxruntime==1.32.0
    torch==2.15.0
    tyro==1.0.17
    scipy==1.17.1
    tensorboard==2.21.0
```
---

## 3. Training the Policy & Training Performance

Once your environment dependencies are fully resolved, you can initiate the reinforcement learning training job using MjLab's script runner.

### Training Process & Performance Metrics
The training session was executed leveraging GPU-accelerated parallel simulation environments:
* **Number of Parallel Environments:** 2,048 environments
* **Total Iterations:** 10,000 iterations
* **Training Duration:** Approximately **2.25 hours** on the tested hardware stack (Ryzen 7 8845HS + RTX 4050 Mobile).

### Running Training
1. Ensure your current working directory is inside the Unitree repository:
    ```bash
    cd path/to/Modul-Praktikum-ML-RKA/9. Reinforcement Learning/unitree_rl_mjlab
    ```
2. Execute the training command for flat terrain locomotion:
    ```bash
    python scripts/train.py Unitree-Go2-Flat --env.scene.num-envs=2048 --agent.logger tensorboard
    ```

### Monitoring via TensorBoard
While keeping your working directory set inside the Unitree repository (`path/to/Modul-Praktikum-ML-RKA/9. Reinforcement Learning/unitree_rl_mjlab`), launch TensorBoard to track reward convergence, episode lengths, and policy losses in real time:
  ```bash 
  tensorboard --logdir logs/rsl_rl/
  ```

---

## 4. Inference and Deployment

After training completes, the model weights are exported into an ONNX graph format ready for physics-based simulation testing.

### Step 1: Locate and Copy the ONNX Model
1. Find your output directory under `logs/rsl_rl/go2_velocity/<training datetime>/`.
2. Locate the generated `policy.onnx` file.
3. Copy `policy.onnx` and place it directly inside your local `go2` deployment folder outside of the Unitree repository.

### Step 2: Run the Interactive Simulation
From your parent directory where your custom simulation script (`mujoco_sim.py`) resides, execute:
  ```bash
  python3 mujoco_sim.py
  ```

Use your keyboard arrow keys and strafe keys within the interactive MuJoCo passive viewer window to command velocities and test your newly trained reinforcement learning policy live!

## 5. Demonstration Video

[Click here to view the video.](https://youtu.be/aHbJ7XNBGFI)

## 6. Citations

- **Unitree RL MjLab:** Unitree Robotics. *unitree_rl_mjlab*. GitHub: https://github.com/unitreerobotics/unitree_rl_mjlab
- **MjLab:** *mjlab* training and execution framework built on MuJoCo.
- **MuJoCo & MuJoCo Warp:** Rigid-body physics engine and GPU-accelerated simulation interface (`mujoco`, `mujoco-warp`).
- **RSL-RL:** Reinforcement learning algorithm implementation used during policy training (`rsl_rl`).