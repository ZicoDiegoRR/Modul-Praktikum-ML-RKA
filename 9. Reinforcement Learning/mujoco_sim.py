"""
Keyboard-controlled Unitree Go2 in MuJoCo, driven by an ONNX locomotion policy
(exported from unitree_rl_mjlab, task Unitree-Go2-Flat).

Keys (click the viewer window first):
    UP / DOWN       forward / backward speed   (+/- 0.1 m/s per press)
    , / .           strafe left / right        (+/- 0.05 m/s per press)
    LEFT / RIGHT    turn left / right          (+/- 0.2 rad/s per press)
    ENTER           stop (all commands -> 0)
    Hold a key to use OS key-repeat for faster ramping.

The viewer only reports key *presses* (no releases), so commands are latched:
press to change the target velocity, ENTER to stop.
"""
import time

import mujoco
import mujoco.viewer
import numpy as np
import onnxruntime as ort
from scipy.spatial.transform import Rotation as R

XML_PATH = "go2/scene_terrain.xml"
POLICY_PATH = "go2/policy.onnx"

# ------------------------- Deploy config (from training) ---------------------
SIM_DT = 0.005          # physics step used in training (mjlab log: "Physics step-size")
STEP_DT = 0.02          # policy period: step_dt in the deploy config (4 physics steps)
GAIT_PERIOD = 0.6       # gait_phase observation period (s)
WARMUP_SEC = 2.0        # hold default pose this long (sim time) before the policy starts

LEGS = ["FR", "FL", "RR", "RL"]   # SDK / MuJoCo-actuator order used by this script

# The policy uses a different leg order (FL, FR, RL, RR) than this script
# (FR, FL, RR, RL). joint_ids_map swaps the leg blocks; it is its own inverse,
# so the same array converts script -> policy and policy -> script.
JOINT_MAP = np.array([3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8])

# Default pose from the deploy config is in POLICY order (FL, FR, RL, RR):
# left hips -0.1, right hips +0.1 (matches INIT_STATE in go2_constants.py).
DEFAULT_POS_POLICY = np.array([-0.1, 0.9, -1.8, 0.1, 0.9, -1.8,
                               -0.1, 0.9, -1.8, 0.1, 0.9, -1.8])
ACTION_OFFSET = DEFAULT_POS_POLICY[JOINT_MAP]   # same pose in script order (FR, FL, RR, RL)

# Gains / limits / scale are identical for every leg, so leg order doesn't matter.
KP = np.array([20, 20, 40, 20, 20, 40, 20, 20, 40, 20, 20, 40], dtype=np.float64)
KD = np.array([1, 1, 2, 1, 1, 2, 1, 1, 2, 1, 1, 2], dtype=np.float64)
EFFORT_LIMIT = np.tile([23.5, 23.5, 45.0], 4)
ACTION_SCALE = np.full(12, 0.25)
VEL_EPS = 1e-3

# Contact / actuator settings from go2_constants.py
FOOT_FRICTION = 0.6
CALF_ARMATURE = 0.02    # hip/thigh armature is 0.01 (already in the XML)

# Command ranges used in training
MAX_LIN_VEL_X = [-0.5, 1.0]
MAX_LIN_VEL_Y = [-0.5, 0.5]
MAX_ANG_VEL_Z = [-1.0, 1.0]
ACCEL_V, ACCEL_W = 1.0, 3.0   # command smoothing (m/s^2, rad/s^2)


# ------------------------------ Policy runner -------------------------------
class ReinforcementLearning:
    def __init__(self, policy_path=POLICY_PATH):
        self.session = ort.InferenceSession(policy_path, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.prev_action = np.zeros(12, dtype=np.float32)   # raw output, policy order
        self.t_start = None
        self.printed_debug = False
        self.finite_state_machine = {
            "still": np.array([
                0.0, 0.9, -1.6,  # FR
                0.0, 0.9, -1.6,  # FL
                0.0, 0.9, -1.6,  # RR
                0.0, 0.9, -1.6,  # RL
            ]),
            "walk": ACTION_OFFSET
        }

    def step(self, vx, vy, wz, data, q, dq):
        """Returns joint position targets in script (FR, FL, RR, RL) order."""
        if data.time < WARMUP_SEC or np.all(np.abs([vx, vy, wz]) < VEL_EPS):  # settle in the "still" pose
            self.prev_action = self.finite_state_machine["still"]
            return self.finite_state_machine["still"]
        if self.t_start is None:
            self.t_start = data.time

        # Gait phase always runs (time since policy start), like in training.
        phase = (data.time - self.t_start) % GAIT_PERIOD / GAIT_PERIOD
        gait_phase = np.array([np.sin(2 * np.pi * phase), np.cos(2 * np.pi * phase)])

        joint_pos = (q - ACTION_OFFSET)[JOINT_MAP]    # script -> policy order
        joint_vel = dq[JOINT_MAP]

        ang_vel = data.sensor("imu_gyro").data
        w, x, y, z = data.sensor("imu_quat").data
        projected_gravity = R.from_quat([x, y, z, w]).inv().apply([0.0, 0.0, -1.0])

        obs = np.concatenate([
            ang_vel, projected_gravity, [float(vx), float(vy), float(wz)],
            gait_phase, joint_pos, joint_vel, self.prev_action,
        ]).astype(np.float32)[None, :]

        if not self.printed_debug:                # one-time sanity check
            self.printed_debug = True
            print(f"[debug] obs shape {obs.shape} (expect (1, 47))")
            print(f"[debug] projected_gravity {np.round(projected_gravity, 3)} (standing: ~[0 0 -1])")
            print(f"[debug] joint_pos (policy order, standing: ~0) {np.round(joint_pos, 2)}")

        out = self.session.run(None, {self.input_name: obs})[0][0].astype(np.float32)
        self.prev_action = out                    # keep policy order, unscaled
        return ACTION_OFFSET + ACTION_SCALE * out[JOINT_MAP]   # policy -> script order


# ------------------------------ Keyboard ------------------------------------
class Command:
    def __init__(self):
        self.vx = self.vy = self.wz = 0.0     # targets
        self.cvx = self.cvy = self.cwz = 0.0  # smoothed values actually used

    def key_callback(self, keycode):
        c = keycode
        if c == 265:   self.vx += 0.1       # UP
        elif c == 264: self.vx -= 0.1       # DOWN
        elif c == 44:  self.vy += 0.05      # ','
        elif c == 46:  self.vy -= 0.05      # '.'
        elif c == 263: self.wz += 0.1       # LEFT
        elif c == 262: self.wz -= 0.1       # RIGHT
        elif c in (257, 335):               # ENTER / keypad ENTER
            self.vx = self.vy = self.wz = 0.0
        else:
            return
        self.vx = min(MAX_LIN_VEL_X[1], max(MAX_LIN_VEL_X[0], self.vx))
        self.vy = min(MAX_LIN_VEL_Y[1], max(MAX_LIN_VEL_Y[0], self.vy))
        self.wz = min(MAX_ANG_VEL_Z[1], max(MAX_ANG_VEL_Z[0], self.wz))
        print(f"cmd  vx={self.vx:+.4f}  vy={self.vy:+.4f}  wz={self.wz:+.4f}")

    def smooth(self, dt):
        self.cvx += np.clip(self.vx - self.cvx, -ACCEL_V * dt, ACCEL_V * dt)
        self.cvy += np.clip(self.vy - self.cvy, -ACCEL_V * dt, ACCEL_V * dt)
        self.cwz += np.clip(self.wz - self.cwz, -ACCEL_W * dt, ACCEL_W * dt)
        return self.cvx, self.cvy, self.cwz


# ------------------------------ Simulation ----------------------------------
def build_indices(model):
    """Look up qpos/dof/actuator indices by name so MJCF ordering never matters."""
    qadr, dadr, aid = [], [], []
    for leg in LEGS:
        for j in ("hip", "thigh", "calf"):
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{leg}_{j}_joint")
            qadr.append(model.jnt_qposadr[jid])
            dadr.append(model.jnt_dofadr[jid])
            aid.append(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{leg}_{j}"))
    return np.array(qadr), np.array(dadr), np.array(aid)


def match_training_physics(model, idx):
    """Copy the contact/actuator settings used in training (go2_constants.py)."""
    _, dadr, _ = idx
    for leg_i in range(4):                                  # calf armature 0.02
        model.dof_armature[dadr[3 * leg_i + 2]] = CALF_ARMATURE
    for leg in LEGS:                                        # feet: mu 0.6, condim 3
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, leg)
        if gid < 0:
            print(f"[warn] foot geom '{leg}' not found, skipping its contact settings")
            continue
        model.geom_friction[gid] = [FOOT_FRICTION, 0.005, 0.0001]
        model.geom_condim[gid] = 3
        model.geom_solimp[gid] = [0.9, 0.95, 0.023, 0.5, 2.0]
    # robot geoms only collide with the world (no self-collision), as in training
    model.geom_conaffinity[model.geom_bodyid != 0] = 0


def make_sim():
    model = mujoco.MjModel.from_xml_path(XML_PATH)
    model.opt.timestep = SIM_DT            # match training physics step
    idx = build_indices(model)
    match_training_physics(model, idx)
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    data.qpos[idx[0]] = ACTION_OFFSET      # start exactly in the training default pose
    data.qpos[2] = 0.32                    # training spawn height
    mujoco.mj_forward(model, data)
    return model, data


def control_step(model, data, idx, gait, cmd, q_des_holder, n):
    qadr, dadr, aid = idx
    decimation = max(1, round(STEP_DT / model.opt.timestep))
    q = data.qpos[qadr]
    dq = data.qvel[dadr]
    if n % decimation == 0:                   # policy runs at 1 / STEP_DT Hz
        vx, vy, wz = cmd.smooth(STEP_DT)
        q_des_holder[:] = gait.step(vx, vy, wz, data, q, dq)
    tau = KP * (q_des_holder - q) - KD * dq
    data.ctrl[aid] = np.clip(tau, -EFFORT_LIMIT, EFFORT_LIMIT)   # <motor>: ctrl is torque


def main():
    model, data = make_sim()
    idx = build_indices(model)
    gait, cmd = ReinforcementLearning(), Command()
    q_des = ACTION_OFFSET.copy()
    n = 0
    cam_follow = True

    print(__doc__)
    with mujoco.viewer.launch_passive(model, data, key_callback=cmd.key_callback) as viewer:
        while viewer.is_running():
            t0 = time.time()
            control_step(model, data, idx, gait, cmd, q_des, n)
            mujoco.mj_step(model, data)
            
            if cam_follow:
                viewer.cam.lookat[:] = data.sensor("frame_pos").data
            
            n += 1
            if n % 4 == 0:
                viewer.sync()
            spare = model.opt.timestep - (time.time() - t0)
            if spare > 0:
                time.sleep(spare)


if __name__ == "__main__":
    main()
