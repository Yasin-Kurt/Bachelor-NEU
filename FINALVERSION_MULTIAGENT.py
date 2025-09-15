import hashlib
from collections import deque, defaultdict
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import os
import json

from flatland.envs.rail_env import RailEnv, RailEnvActions, TrainState
from flatland.envs.rail_generators import sparse_rail_generator
from flatland.envs.line_generators import sparse_line_generator
from flatland.envs.observations import TreeObsForRailEnv
from flatland.envs.predictions import ShortestPathPredictorForRailEnv
from flatland.envs.malfunction_generators import ParamMalfunctionGen, MalfunctionParameters


from observation_utils import normalize_observation

# =========================================================
#                      CONFIG & FLAGS
# =========================================================
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
try:
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
except Exception:
    pass

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

WIDTH, HEIGHT = 40, 40
N_AGENTS = 5
N_ACTIONS = 5
OBS_DEPTH = 2
OBS_RADIUS = 15

MAX_STEPS = 600_000
BASE_REPLAY_PREFILL_PER_AGENT = 12_000
REPLAY_PREFILL = BASE_REPLAY_PREFILL_PER_AGENT * N_AGENTS
BATCH_SIZE = 256
DISCOUNT = 0.997
LR = 1e-4
EPS_START, EPS_END, EPS_DECAY = 1.0, 0.05, 130000
TRAIN_FREQ = 1
MAX_EPISODE_STEPS = 10000

# Target-Update
tau = 2e-3

# n-step settings
N_STEP = 3
GAMMA = DISCOUNT

# ---- Optional: Distributional DQN (C51) ----
N_ATOMS = 51
V_MIN, V_MAX = -400.0, 50.0

# -------------------- Evaluation --------------------
EVAL_INTERVAL = 5_000
VAL_EPISODES = 300
TEST_EPISODES = 300
EVAL_MAX_STEPS = 15000

ES_PATIENCE = 30
BEST_MODEL_PATH = f"N_AGENTS_{N_AGENTS}_best.pth"

# -------------------- Switches --------------------
USE_PER = True
USE_DOUBLE = True
USE_DUELING = True
TARGET_UPDATE = "soft"  # or "hard"
HARD_PERIOD = 10_000
USE_NOISYNETS = False
USE_C51 = False
USE_MALFUNCTIONS = True



# =========================================================
#                     CREATE SEEDS
# =========================================================
def make_seeds(salt: str, n: int, max_seed: int = 1_000_000):
    seeds = []
    i = 0
    while len(seeds) < n:
        h = hashlib.sha256(f"{salt}:{i}".encode()).hexdigest()
        s = int(h[:8], 16) % max_seed
        if s not in seeds:
            seeds.append(s)
        i += 1
    return seeds


def fingerprint(seeds):
    s = ",".join(map(str, seeds))
    return hashlib.sha256(s.encode()).hexdigest()


VAL_SALT = "flatland-val-v1"
TEST_SALT = "flatland-test-v1"

VAL_SEEDS = make_seeds(VAL_SALT,  VAL_EPISODES, max_seed=1_000_000)
TEST_SEEDS = make_seeds(TEST_SALT, TEST_EPISODES, max_seed=1_000_000)

VAL_FP = fingerprint(VAL_SEEDS)
TEST_FP = fingerprint(TEST_SEEDS)

print(
    f"[Eval Seeds] VAL={len(VAL_SEEDS)} fp={VAL_FP[:12]}..., TEST={len(TEST_SEEDS)} fp={TEST_FP[:12]}...")

# =========================================================
#                 NETWORKS
# =========================================================


class SimpleQNetwork(nn.Module):
    def __init__(self, state_size, action_size, h1=256, h2=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_size, h1), nn.ReLU(),
            nn.Linear(h1, h2), nn.ReLU(),
            nn.Linear(h2, action_size)
        )
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.kaiming_uniform_(m.weight, nonlinearity="relu")
            nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.net(x)


class DuelingQNetwork(nn.Module):
    """Dueling Q-network"""

    def __init__(self, state_size, action_size, hidsize1=256, hidsize2=256):
        super().__init__()
        self.fc1_val = nn.Linear(state_size, hidsize1)
        self.fc2_val = nn.Linear(hidsize1, hidsize2)
        self.fc4_val = nn.Linear(hidsize2, 1)

        self.fc1_adv = nn.Linear(state_size, hidsize1)
        self.fc2_adv = nn.Linear(hidsize1, hidsize2)
        self.fc4_adv = nn.Linear(hidsize2, action_size)

    def forward(self, x):
        val = F.relu(self.fc1_val(x))
        val = F.relu(self.fc2_val(val))
        val = self.fc4_val(val)

        adv = F.relu(self.fc1_adv(x))
        adv = F.relu(self.fc2_adv(adv))
        adv = self.fc4_adv(adv)

        return val + adv - adv.mean(dim=1, keepdim=True)


class NoisyLinear(nn.Module):
    def __init__(self, in_features, out_features, sigma0=0.5):
        super().__init__()
        self.in_features, self.out_features = in_features, out_features
        self.weight_mu = nn.Parameter(torch.empty(out_features, in_features))
        self.weight_sigma = nn.Parameter(
            torch.empty(out_features, in_features))
        self.bias_mu = nn.Parameter(torch.empty(out_features))
        self.bias_sigma = nn.Parameter(torch.empty(out_features))
        self.register_buffer(
            "weight_eps", torch.empty(out_features, in_features))
        self.register_buffer("bias_eps", torch.empty(out_features))
        self.reset_parameters(sigma0)
        self.reset_noise()

    def reset_parameters(self, sigma0):
        mu_range = 1 / np.sqrt(self.in_features)
        self.weight_mu.data.uniform_(-mu_range, mu_range)
        self.bias_mu.data.uniform_(-mu_range, mu_range)
        self.weight_sigma.data.fill_(sigma0 / np.sqrt(self.in_features))
        self.bias_sigma.data.fill_(sigma0 / np.sqrt(self.out_features))

    @staticmethod
    def _f(x):
        return x.sign() * x.abs().sqrt()

    def reset_noise(self):
        eps_in = self._f(torch.randn(self.in_features,
                         device=self.weight_mu.device))
        eps_out = self._f(torch.randn(self.out_features,
                          device=self.weight_mu.device))
        self.weight_eps.copy_(torch.ger(eps_out, eps_in))
        self.bias_eps.copy_(eps_out)

    def forward(self, x):
        if self.training:
            w = self.weight_mu + self.weight_sigma * self.weight_eps
            b = self.bias_mu + self.bias_sigma * self.bias_eps
        else:
            w, b = self.weight_mu, self.bias_mu
        return F.linear(x, w, b)


class DuelingQNetworkNoisy(nn.Module):
    def __init__(self, state_size, action_size, h1=256, h2=256):
        super().__init__()
        self.v1 = NoisyLinear(state_size, h1)
        self.v2 = NoisyLinear(h1, h2)
        self.v3 = NoisyLinear(h2, 1)
        self.a1 = NoisyLinear(state_size, h1)
        self.a2 = NoisyLinear(h1, h2)
        self.a3 = NoisyLinear(h2, action_size)

    def forward(self, x):
        v = F.relu(self.v1(x))
        v = F.relu(self.v2(v))
        v = self.v3(v)
        a = F.relu(self.a1(x))
        a = F.relu(self.a2(a))
        a = self.a3(a)
        return v + a - a.mean(dim=1, keepdim=True)

    def reset_noise(self):
        for m in self.modules():
            if isinstance(m, NoisyLinear):
                m.reset_noise()


class DuelingC51Network(nn.Module):
    def __init__(self, obs_dim, n_actions, n_atoms=51, v_min=-50.0, v_max=50.0, h1=256, h2=256):
        super().__init__()
        self.n_actions = n_actions
        self.n_atoms = n_atoms
        self.v_min = v_min
        self.v_max = v_max
        self.register_buffer("z", torch.linspace(v_min, v_max, n_atoms))
        self.fc1 = nn.Linear(obs_dim, h1)
        self.fc2 = nn.Linear(h1, h2)
        self.val_head = nn.Linear(h2, n_atoms)
        self.adv_head = nn.Linear(h2, n_actions * n_atoms)
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.kaiming_uniform_(m.weight, nonlinearity="relu")
            nn.init.zeros_(m.bias)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        V = self.val_head(x).view(-1, 1, self.n_atoms)
        A = self.adv_head(x).view(-1, self.n_actions, self.n_atoms)
        Q = V + (A - A.mean(dim=1, keepdim=True))
        probs = F.softmax(Q, dim=-1)
        return probs

    def q_values(self, x):
        probs = self.forward(x)
        q = torch.tensordot(probs, self.z, dims=([2], [0]))
        return q


def c51_projection(next_probs, rewards, dones, gamma, z):
    B, N = next_probs.size(0), z.size(0)
    v_min, v_max = float(z[0].item()), float(z[-1].item())
    delta_z = (v_max - v_min) / (N - 1)

    Tz = rewards.unsqueeze(
        1) + (1.0 - dones).unsqueeze(1) * gamma * z.unsqueeze(0)
    Tz = Tz.clamp(v_min, v_max)

    b = (Tz - v_min) / delta_z
    l = b.floor().long().clamp(0, N - 1)
    u = b.ceil().long().clamp(0, N - 1)

    w_l = (u.float() - b) + (u == l).float()
    w_u = (b - l.float())

    m = next_probs.new_zeros(B, N)
    offset = torch.arange(B, device=next_probs.device).unsqueeze(1)
    m.index_put_((offset, l), next_probs * w_l, accumulate=True)
    m.index_put_((offset, u), next_probs * w_u, accumulate=True)

    m = m.clamp(min=1e-6)
    m = m / m.sum(dim=1, keepdim=True)
    return m

# =========================================================
#          REPLAY BUFFER (Prioritized Experience replay vs normal experience replay)
# =========================================================


class CircularReplayBuffer(torch.utils.data.Dataset):
    def __init__(self, capacity, obs_shape, observation_modality, n_actions, alpha=0.6):
        self.capacity = capacity
        self.full = False
        self.i = 0
        self.alpha = alpha
        self.n_actions = n_actions

        dtype = torch.uint8 if observation_modality == 'image' else torch.float
        self.observation = torch.empty((capacity, *obs_shape), dtype=dtype)
        self.next_observation = torch.empty(
            (capacity, *obs_shape), dtype=dtype)
        self.next_masks = torch.zeros((capacity, n_actions), dtype=torch.uint8)
        self.actions = torch.empty((capacity,), dtype=torch.long)
        self.rewards = torch.empty((capacity,), dtype=torch.float)
        self.dones = torch.empty((capacity,), dtype=torch.int8)
        self.priorities = torch.ones(capacity, dtype=torch.float)

    def __len__(self):
        return self.capacity if self.full else self.i

    def __getitem__(self, j):
        return (
            self.observation[j],
            self.actions[j],
            self.rewards[j],
            self.dones[j],
            self.next_observation[j],
            self.next_masks[j]
        )

    def add(self, observations, actions, rewards, dones, next_masks):
        for k, action in enumerate(actions):
            self.observation[self.i] = observations[k]
            self.actions[self.i] = action
            self.rewards[self.i] = rewards[k]
            self.dones[self.i] = dones[k]
            self.next_observation[self.i] = observations[k + 1]
            self.next_masks[self.i] = next_masks[k]

            max_priority = self.priorities.max() if self.i > 0 or self.full else 1.0
            self.priorities[self.i] = max_priority

            self.i += 1
            if self.i >= self.capacity:
                self.i = 0
                self.full = True

    def sample(self, batch_size, beta=0.4):
        length = len(self)
        priorities = self.priorities if self.full else self.priorities[:self.i]
        probs = priorities.pow(self.alpha)
        probs /= probs.sum()

        indices = torch.multinomial(probs, batch_size, replacement=False)
        weights = (length * probs[indices]).pow(-beta)
        weights /= weights.max()

        samples = [self[i] for i in indices]
        batch = list(zip(*samples))
        return tuple(torch.stack(items) for items in batch), indices, weights

    def update_priorities(self, indices, td_errors, epsilon=1e-5):
        new_priorities = (td_errors.abs() + epsilon)
        self.priorities[indices] = new_priorities.detach()

# =========================================================
#                   ENV HELPERS & UTILS
# =========================================================


def soft_update(local_model, target_model, tau):
    for tp, lp in zip(target_model.parameters(), local_model.parameters()):
        tp.data.copy_(tau * lp.data + (1.0 - tau) * tp.data)


def epsilon(real_steps):
    frac = max(0.0, (EPS_DECAY - real_steps) / EPS_DECAY)
    eps_val = EPS_END + (EPS_START - EPS_END) * frac
    return max(EPS_END, eps_val)


def valid_actions(env, agent):
    if agent.state == TrainState.DONE:
        return [RailEnvActions.DO_NOTHING]
    if agent.position is None:
        return [RailEnvActions.DO_NOTHING, RailEnvActions.MOVE_FORWARD]
    trans = env.rail.get_transitions(*agent.position, agent.direction)
    moves = []
    for move, act in zip([-1, 0, 1],
                         [RailEnvActions.MOVE_LEFT, RailEnvActions.MOVE_FORWARD, RailEnvActions.MOVE_RIGHT]):
        if trans[(agent.direction + move) % 4]:
            moves.append(act)
    return [RailEnvActions.DO_NOTHING] + moves


def random_valid_action(env, agent):
    vals = valid_actions(env, agent)
    move_vals = [a for a in vals if a in (
        RailEnvActions.MOVE_LEFT, RailEnvActions.MOVE_FORWARD, RailEnvActions.MOVE_RIGHT)]
    if move_vals:
        return random.choice(move_vals)
    return random.choice(vals) if vals else RailEnvActions.DO_NOTHING


def valid_mask_vector(env, agent):
    allowed = set(valid_actions(env, agent))
    return torch.tensor([a in allowed for a in range(N_ACTIONS)], dtype=torch.bool)


def create_env(seed=None, n_agents=N_AGENTS):
    if seed is None:
        seed = random.randint(0, 99999)
    return RailEnv(
        width=WIDTH,
        height=HEIGHT,
        number_of_agents=n_agents,
        rail_generator=sparse_rail_generator(
            seed=seed, max_num_cities=4, max_rails_between_cities=2, max_rail_pairs_in_city=3),
        line_generator=sparse_line_generator(seed=seed),
        obs_builder_object=TreeObsForRailEnv(
            max_depth=OBS_DEPTH, predictor=ShortestPathPredictorForRailEnv(30)),
        malfunction_generator=ParamMalfunctionGen(
            MalfunctionParameters(1/500, min_duration=10, max_duration=50)) if USE_MALFUNCTIONS else None,
        remove_agents_at_target=True,
    )


def prime_env_for_obs(env, prime_steps=5):
    obs_dict, _ = env.reset()
    done = {**{a: False for a in range(len(env.agents))}, "__all__": False}
    for _ in range(prime_steps):
        if done["__all__"]:
            break
        action_dict = {
            a: RailEnvActions.DO_NOTHING for a in range(len(env.agents))}
        obs_dict, _, done, _ = env.step(action_dict)
    return obs_dict, done


def obs_for_all(env, obs_dict):
    obs_vecs = {}
    for a in range(len(env.agents)):
        agent = env.agents[a]
        obs_vecs[a] = normalize_observation(
            observation=obs_dict.get(a, None),
            tree_depth=OBS_DEPTH,
            observation_radius=OBS_RADIUS,
            agent_position=agent.position,
            target_position=agent.target,
            agent_direction=agent.direction,
            max_agents=N_AGENTS
        )
    return obs_vecs

# =========================================================
#                         N-STEP
# =========================================================


class NStepBuffer:
    def __init__(self, n, gamma):
        self.n = n
        self.gamma = gamma
        self.q = deque()  # (s, a, r, done, next_s, next_mask)

    def push(self, s, a, r, done, next_s, next_mask):
        self.q.append((s, a, r, done, next_s, next_mask))
        if len(self.q) < self.n:
            return None
        R, disc, done_n = 0.0, 1.0, False
        s_tn, m_tn = self.q[-1][4], self.q[-1][5]
        for (_s, _a, r_i, d_i, ns_i, nm_i) in self.q:
            R += disc * r_i
            disc *= self.gamma
            if d_i:
                done_n = True
                s_tn, m_tn = ns_i, nm_i
                break
        s0, a0 = self.q[0][0], self.q[0][1]
        self.q.popleft()
        return (s0, a0, float(R), done_n, s_tn, m_tn)

    def flush_all(self, add_fn):
        while self.q:
            R, disc, done_n = 0.0, 1.0, False
            s_tn, m_tn = self.q[-1][4], self.q[-1][5]
            for (_s, _a, r_i, d_i, ns_i, nm_i) in self.q:
                R += disc * r_i
                disc *= self.gamma
                if d_i:
                    done_n = True
                    s_tn, m_tn = ns_i, nm_i
                    break
            s0, a0 = self.q[0][0], self.q[0][1]
            add_fn(s0, a0, float(R), done_n, s_tn, m_tn)
            self.q.popleft()


# =========================================================
#                         BUILD NETWORKS
# =========================================================
# Bestimme obs_dim dynamisch
_tmp_env = RailEnv(
    width=WIDTH, height=HEIGHT, number_of_agents=N_AGENTS,
    rail_generator=sparse_rail_generator(seed=SEED),
    line_generator=sparse_line_generator(seed=SEED),
    obs_builder_object=TreeObsForRailEnv(
        max_depth=OBS_DEPTH, predictor=ShortestPathPredictorForRailEnv(30)),
    malfunction_generator=ParamMalfunctionGen(MalfunctionParameters(0., 0, 0)),
    remove_agents_at_target=True
)
_tmp_obs_dict, _ = _tmp_env.reset()
_tmp_agent = _tmp_env.agents[0]
_tmp_obs_vec = normalize_observation(
    observation=_tmp_obs_dict.get(0, None),
    tree_depth=OBS_DEPTH,
    observation_radius=OBS_RADIUS,
    agent_position=_tmp_agent.position,
    target_position=_tmp_agent.target,
    agent_direction=_tmp_agent.direction,
    max_agents=N_AGENTS
)
obs_dim = _tmp_obs_vec.shape[0]


def make_q_net():
    if USE_C51:
        return DuelingC51Network(obs_dim, N_ACTIONS, N_ATOMS, V_MIN, V_MAX).to(device)
    if USE_NOISYNETS and USE_DUELING:
        return DuelingQNetworkNoisy(obs_dim, N_ACTIONS).to(device)
    if USE_DUELING:
        return DuelingQNetwork(obs_dim, N_ACTIONS, hidsize1=256, hidsize2=256).to(device)
    return SimpleQNetwork(obs_dim, N_ACTIONS, h1=256, h2=256).to(device)


q_net = make_q_net()
target_net = make_q_net()
ema_net = make_q_net()

target_net.load_state_dict(q_net.state_dict())
target_net.eval()
ema_net.load_state_dict(q_net.state_dict())
ema_decay = 0.999

optimizer = optim.Adam(q_net.parameters(), lr=LR)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='max', factor=0.5, patience=3, threshold=1e-3, min_lr=3e-5
)

replay_alpha = 0.6 if USE_PER else 0.0
replay = CircularReplayBuffer(
    500_000, (obs_dim,), 'features', N_ACTIONS, alpha=replay_alpha)

# =========================================================
#                       PREFILL
# =========================================================
print("🔄 Prefill Replay Buffer…")
transitions_added = 0
while transitions_added < REPLAY_PREFILL:
    env = create_env()
    obs_dict, done = prime_env_for_obs(env)
    obs_vecs = obs_for_all(env, obs_dict)

    prefill_nbuffers = {a: NStepBuffer(N_STEP, DISCOUNT)
                        for a in range(N_AGENTS)}
    steps_in_ep = 0

    while (not done["__all__"]) and steps_in_ep < MAX_EPISODE_STEPS and transitions_added < REPLAY_PREFILL:
        action_dict = {a: random_valid_action(
            env, env.agents[a]) for a in range(N_AGENTS)}
        next_obs_dict, rew, done, _ = env.step(action_dict)
        next_obs_vecs = obs_for_all(env, next_obs_dict)

        for a in range(N_AGENTS):
            r_t = float(rew.get(a, 0.0))
            d_t = bool(done.get(a, False))
            ns_t = next_obs_vecs[a]
            nm_t = valid_mask_vector(env, env.agents[a])

            out = prefill_nbuffers[a].push(
                obs_vecs[a], action_dict[a], r_t, d_t, ns_t, nm_t)
            if out is not None:
                s0, a0, Rn, dn, s_tn, m_tn = out
                replay.add([torch.tensor(s0), torch.tensor(s_tn)],
                           [a0], [Rn], [dn], [m_tn])
                transitions_added += 1

        obs_vecs = next_obs_vecs
        steps_in_ep += 1

    for a in range(N_AGENTS):
        prefill_nbuffers[a].flush_all(
            lambda s0, a0, Rn, dn, ns, nm: replay.add(
                [torch.tensor(s0), torch.tensor(ns)], [a0], [Rn], [dn], [nm]
            )
        )
print(f"✅ Prefill abgeschlossen: {len(replay)} Samples")

# =========================================================
#                 Helpers
# =========================================================


def select_action_train(obs_vec, env, agent, real_steps):
    if not USE_NOISYNETS:
        eps = epsilon(real_steps)
        if random.random() < eps:
            return random_valid_action(env, agent), eps
    else:
        eps = 0.0

    with torch.no_grad():
        inp = torch.tensor(obs_vec, dtype=torch.float32,
                           device=device).unsqueeze(0)
        q_vals = (q_net.q_values(inp) if USE_C51 else q_net(inp)).squeeze()
        mask = torch.tensor([a in valid_actions(env, agent)
                            for a in range(N_ACTIONS)], device=device)
        q_vals[~mask] = -1e9
        return int(q_vals.argmax().item()), eps


def maybe_train(real_steps):
    if len(replay) < max(REPLAY_PREFILL, BATCH_SIZE):
        return None
    beta = (0.4 + 0.5 * min(1.0, real_steps / MAX_STEPS)) if USE_PER else 0.0
    (batch, indices, weights) = replay.sample(BATCH_SIZE, beta=beta)

    states, actions, rewards, dones, next_states, next_masks = batch
    states = states.to(device)
    next_states = next_states.to(device)
    actions = actions.long().view(-1).to(device)
    rewards = rewards.view(-1).float().to(device)
    dones = dones.view(-1).float().to(device)
    next_masks = next_masks.to(device).bool()
    weights = (weights.to(device).float()
               if USE_PER else torch.ones(BATCH_SIZE, device=device))

    optimizer.zero_grad()

    if not USE_C51:
        q = q_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            q_next_target = target_net(next_states)
            q_next_target[~next_masks] = -1e9

            if USE_DOUBLE:
                q_next_online = q_net(next_states)
                q_next_online[~next_masks] = -1e9
                next_a = q_next_online.argmax(dim=1, keepdim=True)
            else:
                next_a = q_next_target.argmax(dim=1, keepdim=True)

            next_q = q_next_target.gather(1, next_a).squeeze(1)
            gamma_n = DISCOUNT ** N_STEP
            target = rewards + gamma_n * (1.0 - dones) * next_q

        td_errors = q - target
        td_errors[~torch.isfinite(td_errors)] = 0.0
        loss_unreduced = F.smooth_l1_loss(q, target, reduction='none')
        loss = (weights * loss_unreduced).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(q_net.parameters(), 10.0)
        optimizer.step()

        if USE_PER:
            replay.update_priorities(
                indices, td_errors.detach().abs().cpu() + 1e-6)
    else:
        B = states.size(0)
        with torch.no_grad():
            if USE_DOUBLE:
                q_next_online = q_net.q_values(next_states)
                q_next_online[~next_masks] = -1e9
                next_a = q_next_online.argmax(dim=1)
            else:
                q_next_target_vals = target_net.q_values(next_states)
                q_next_target_vals[~next_masks] = -1e9
                next_a = q_next_target_vals.argmax(dim=1)

            next_probs_all = target_net.forward(next_states)  # [B,A,N]
            batch_idx = torch.arange(B, device=device)
            next_probs = next_probs_all[batch_idx, next_a, :]
            gamma_n = DISCOUNT ** N_STEP
            m = c51_projection(next_probs, rewards, dones,
                               gamma_n, target_net.z)

        probs_all = q_net.forward(states)  # [B,A,N]
        chosen = probs_all[batch_idx, actions, :]
        m = m.clamp(1e-6, 1.0)
        p = chosen.clamp(1e-6, 1.0)
        loss_unreduced = -(m * p.log()).sum(dim=1)
        loss = (weights * loss_unreduced).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(q_net.parameters(), 10.0)
        optimizer.step()

        if USE_PER:
            pri = loss_unreduced.detach()
            pri = (pri - pri.mean()) / (pri.std() + 1e-6)
            replay.update_priorities(indices, pri.abs().cpu() + 1e-3)

    if TARGET_UPDATE == "soft":
        soft_update(q_net, target_net, tau=tau)
    else:
        if (real_steps % HARD_PERIOD) == 0:
            target_net.load_state_dict(q_net.state_dict())

    with torch.no_grad():
        for ema_p, p in zip(ema_net.parameters(), q_net.parameters()):
            ema_p.copy_(ema_decay * ema_p + (1.0 - ema_decay) * p)

    if USE_NOISYNETS and not USE_C51:
        if hasattr(q_net, "reset_noise"):
            q_net.reset_noise()
        if hasattr(target_net, "reset_noise"):
            target_net.reset_noise()

    return float(loss.item())


def run_eval(seeds):
    ema_net.eval()
    completed_total = 0
    counted_total = 0
    timeouts_total = 0
    eval_rewards = []
    per_seed_completed = defaultdict(int)

    for s in seeds:
        eval_env = create_env(seed=s)
        eval_obs_dict, done_eval = prime_env_for_obs(eval_env)
        eval_obs_vecs = obs_for_all(eval_env, eval_obs_dict)
        steps = 0
        per_agent_reward = defaultdict(float)

        while not done_eval["__all__"] and steps < EVAL_MAX_STEPS:
            action_dict = {}
            with torch.no_grad():
                for a in range(N_AGENTS):
                    agent = eval_env.agents[a]
                    q_inp = torch.tensor(
                        eval_obs_vecs[a], dtype=torch.float32, device=device).unsqueeze(0)
                    q_vals = (ema_net.q_values(q_inp)
                              if USE_C51 else ema_net(q_inp)).squeeze()
                    mask = torch.tensor([aa in valid_actions(
                        eval_env, agent) for aa in range(N_ACTIONS)], device=device)
                    q_vals[~mask] = -1e9
                    action_dict[a] = int(q_vals.argmax().item())

            next_obs_dict, reward_dict, done_eval, _ = eval_env.step(
                action_dict)
            for a in range(N_AGENTS):
                per_agent_reward[a] += float(reward_dict.get(a, 0.0))
            eval_obs_vecs = obs_for_all(eval_env, next_obs_dict)
            steps += 1

        finished_agents = 0
        for a in range(N_AGENTS):
            agent = eval_env.agents[a]
            finished = (agent.state ==
                        TrainState.DONE and agent.position is None)
            if finished:
                finished_agents += 1
                completed_total += 1
            else:
                timeouts_total += 1
            counted_total += 1

        per_seed_completed[s] = finished_agents / N_AGENTS
        eval_rewards.append(sum(per_agent_reward.values()))

    comps = np.array(list(per_seed_completed.values()), dtype=float)
    avg_reward = float(np.mean(eval_rewards)) if eval_rewards else float('nan')
    completion_rate = 100.0 * completed_total / \
        counted_total if counted_total > 0 else 0.0
    timeout_rate = 100.0 * timeouts_total / \
        counted_total if counted_total > 0 else 0.0

    hardest = sorted(per_seed_completed.items(), key=lambda kv: kv[1])[:10]
    easiest = sorted(per_seed_completed.items(),
                     key=lambda kv: kv[1], reverse=True)[:10]

    summary = {
        "avg_reward_sum": avg_reward,
        "completion_rate": completion_rate,
        "timeout_rate": timeout_rate,
        "episodes_agents": counted_total,
        "per_seed": {int(k): float(v) for k, v in per_seed_completed.items()},
        "percentiles": {p: float(np.percentile(comps, p)) for p in [10, 25, 50, 75, 90]},
        "hardest":  [(int(s), float(c)) for s, c in hardest],
        "easiest":  [(int(s), float(c)) for s, c in easiest],
    }
    return summary


# =========================================================
#                     TRAINING LOOP
# =========================================================
real_steps = 0
episode_idx = 0
best_completion = -1.0
since_best = 0

while real_steps < MAX_STEPS:
    env = create_env()
    obs_dict, done = prime_env_for_obs(env)
    obs_vecs = obs_for_all(env, obs_dict)
    episode_idx += 1
    episode_step = 0
    prev_dist = {a: None for a in range(N_AGENTS)}
    nstep_buffers = {a: NStepBuffer(N_STEP, DISCOUNT) for a in range(N_AGENTS)}

    while not done["__all__"] and episode_step < MAX_EPISODE_STEPS and real_steps < MAX_STEPS:
        action_dict = {}
        eps_now = epsilon(real_steps)

        for a in range(N_AGENTS):
            agent = env.agents[a]
            action, _ = select_action_train(
                obs_vecs[a], env, agent, real_steps)
            action_dict[a] = action

        next_obs_dict, rew, done, _ = env.step(action_dict)
        next_obs_vecs = obs_for_all(env, next_obs_dict)

        shaped_rewards = {}
        for a in range(N_AGENTS):
            agent = env.agents[a]
            r = float(rew.get(a, 0.0))
            try:
                if agent.position:
                    distance = env.distance_map.get(
                    )[agent.handle][agent.position][agent.direction]
                    if not np.isfinite(distance):
                        distance = 100.0
                else:
                    distance = 100.0
            except Exception:
                distance = 100.0
            if agent.position is not None and prev_dist[a] is not None:
                r += 0.05 * float(prev_dist[a] - distance)
            if agent.position is not None:
                prev_dist[a] = distance
            if done.get(a, False):
                if agent.state == TrainState.DONE:
                    r += 1.0
                else:
                    r -= 1.0
                prev_dist[a] = None
            shaped_rewards[a] = r

        for a in range(N_AGENTS):
            s_t = obs_vecs[a]
            a_t = action_dict[a]
            r_t = shaped_rewards[a]
            d_t = bool(done.get(a, False))
            ns_t = next_obs_vecs[a]
            nm_t = valid_mask_vector(env, env.agents[a])

            out = nstep_buffers[a].push(s_t, a_t, r_t, d_t, ns_t, nm_t)
            if out is not None:
                s0, a0, Rn, done_n, s_tn, mask_tn = out
                replay.add([torch.tensor(s0), torch.tensor(s_tn)],
                           [a0], [Rn], [done_n], [mask_tn])

        real_steps += 1
        episode_step += 1
        obs_vecs = next_obs_vecs

        if (real_steps % TRAIN_FREQ == 0) and (len(replay) >= max(REPLAY_PREFILL, BATCH_SIZE)):
            maybe_train(real_steps)

        if (real_steps % EVAL_INTERVAL == 0) and (real_steps >= 5_000):
            val_summary = run_eval(VAL_SEEDS)
            avg_reward = val_summary["avg_reward_sum"]
            completion = val_summary["completion_rate"]
            timeout_rate = val_summary["timeout_rate"]
            counted = val_summary["episodes_agents"]

            print(f"[VAL @ {real_steps}] "
                  f"AvgReward(sum): {float(avg_reward):.2f} | "
                  f"Completion: {float(completion):.1f}% | "
                  f"Timeouts: {float(timeout_rate):.1f}% | "
                  f"Episodes*Agents: {counted} | "
                  f"Epsilon(train): {eps_now:.3f}")

            h = val_summary["hardest"][:3]
            e = val_summary["easiest"][:3]
            print("  Hardest (seed, comp):", h, " | Easiest:", e)

            scheduler.step(completion)

            if completion > best_completion + 1e-6:
                best_completion = completion
                since_best = 0
                torch.save(q_net.state_dict(), BEST_MODEL_PATH)
                meta = {
                    "FLAGS": {
                        "USE_PER": USE_PER, "USE_DOUBLE": USE_DOUBLE, "USE_DUELING": USE_DUELING,
                        "TARGET_UPDATE": TARGET_UPDATE, "HARD_PERIOD": HARD_PERIOD,
                        "USE_NOISYNETS": USE_NOISYNETS, "N_STEP": N_STEP, "USE_C51": USE_C51
                    },
                    "VAL_SALT": VAL_SALT, "TEST_SALT": TEST_SALT,
                    "VAL_FP": VAL_FP, "TEST_FP": TEST_FP,
                    "real_steps": real_steps,
                    "val_summary": val_summary,
                }
                with open(BEST_MODEL_PATH + ".meta.json", "w") as f:
                    json.dump(meta, f, indent=2)
            else:
                since_best += 1
                if since_best >= ES_PATIENCE:
                    print(
                        f"Early stopping at {real_steps} steps. Best completion on VAL: {best_completion:.1f}%")
                    real_steps = MAX_STEPS
                    break

    for a in range(N_AGENTS):
        nstep_buffers[a].flush_all(
            lambda s0, a0, Rn, dn, ns, nm: replay.add(
                [torch.tensor(s0), torch.tensor(ns)], [a0], [Rn], [dn], [nm]
            )
        )

# =========================================================
#                  FINAL EVALUATION
# =========================================================
final_path = f"dqn_checkpoint_N{N_AGENTS}.pth"
torch.save(q_net.state_dict(), final_path)

print("✅ Training abgeschlossen.")
print("🔎 Lade bestes Modell und führe finale TEST-Evaluation aus…")

if os.path.exists(BEST_MODEL_PATH):
    q_net.load_state_dict(torch.load(BEST_MODEL_PATH, map_location=device))
    ema_net.load_state_dict(q_net.state_dict())
else:
    print("Warnung: BEST_MODEL_PATH nicht gefunden, verwende aktuelles Netz.")

test_summary = run_eval(TEST_SEEDS)
print(
    f"[TEST] AvgReward(sum): {test_summary['avg_reward_sum']:.2f} | "
    f"Completion: {test_summary['completion_rate']:.1f}% | "
    f"Timeouts: {test_summary['timeout_rate']:.1f}% | "
    f"Episodes*Agents: {test_summary['episodes_agents']}"
)
print("  TEST percentiles:", test_summary["percentiles"])
print("  TEST hardest:", test_summary["hardest"]
      [:5], "| easiest:", test_summary["easiest"][:5])

with open(f"TEST_report_N{N_AGENTS}.json", "w") as f:
    json.dump({
        "VAL_SALT": VAL_SALT, "TEST_SALT": TEST_SALT,
        "VAL_FP": VAL_FP, "TEST_FP": TEST_FP,
        "FLAGS": {
            "USE_PER": USE_PER, "USE_DOUBLE": USE_DOUBLE, "USE_DUELING": USE_DUELING,
            "TARGET_UPDATE": TARGET_UPDATE, "HARD_PERIOD": HARD_PERIOD,
            "USE_NOISYNETS": USE_NOISYNETS, "N_STEP": N_STEP, "USE_C51": USE_C51
        },
        "test_summary": test_summary
    }, f, indent=2)

print(
    f"📝 Reports gespeichert: {final_path}, {BEST_MODEL_PATH}, {BEST_MODEL_PATH}.meta.json, TEST_report_N{N_AGENTS}.json")
