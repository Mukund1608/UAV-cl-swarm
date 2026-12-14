"""
MAPPO (Multi-Agent PPO) with continual learning for the UAV swarm.

- Shared actor  pi_theta(a_i | o_i): one network for all UAVs (parameter sharing), 4 action heads
- Central critic V(s): sees all UAVs' observations (training only) -> CTDE
- Continual learning:
    EWC     (lambda/2) * sum_j F_j (theta_j - theta*_j)^2
    Replay  beta * KL(pi_old || pi_theta) on stored observations from past conditions
    CUSUM change detector on observed jamming / lost neighbours -> triggers consolidation
"""
import collections
import numpy as np
import tensorflow as tf
from env import UAVSwarmEnv, N_UAV, N_MOVE, N_RELAY, N_CH, N_PWR, T_EP

HEADS = [N_MOVE, N_RELAY, N_CH, N_PWR]
SPLITS = np.cumsum([0] + HEADS)
OBS = UAVSwarmEnv.obs_dim


def build_actor():
    x = tf.keras.Input((OBS,))
    h = tf.keras.layers.Dense(128, "tanh")(x)
    h = tf.keras.layers.Dense(128, "tanh")(h)
    out = tf.keras.layers.Dense(sum(HEADS), kernel_initializer=tf.keras.initializers.Orthogonal(0.01))(h)
    return tf.keras.Model(x, out)


def build_critic():
    x = tf.keras.Input((N_UAV * OBS,))
    h = tf.keras.layers.Dense(256, "tanh")(x)
    h = tf.keras.layers.Dense(256, "tanh")(h)
    return tf.keras.Model(x, tf.keras.layers.Dense(1)(h))


def masked_logits(logits, rmask):
    """Mask invalid relay targets (self, failed UAVs)."""
    lo = logits[:, SPLITS[1]:SPLITS[2]]
    lo = tf.where(rmask, lo, -1e9 * tf.ones_like(lo))
    return tf.concat([logits[:, :SPLITS[1]], lo, logits[:, SPLITS[2]:]], 1)


def head_logp(logits, acts):
    """Sum of log-probs over the 4 heads, plus summed entropy."""
    lp, ent = 0.0, 0.0
    for k in range(4):
        l = logits[:, SPLITS[k]:SPLITS[k + 1]]
        logp_all = tf.nn.log_softmax(l)
        lp += tf.gather(logp_all, acts[:, k], batch_dims=1)
        p = tf.exp(logp_all)
        ent += -tf.reduce_sum(p * tf.where(p > 0, logp_all, 0.0), 1)
    return lp, ent


def head_kl(old_logits, new_logits):
    kl = 0.0
    for k in range(4):
        po = tf.nn.log_softmax(old_logits[:, SPLITS[k]:SPLITS[k + 1]])
        pn = tf.nn.log_softmax(new_logits[:, SPLITS[k]:SPLITS[k + 1]])
        kl += tf.reduce_sum(tf.exp(po) * (po - pn), 1)
    return kl


class ContinualMAPPO:
    def __init__(self, seed=0, ewc=False, replay=False, detect=False,
                 lr=3e-4, ewc_lambda=50.0, replay_beta=2.0, replay_size=4000):
        tf.random.set_seed(seed)
        self.rng = np.random.RandomState(seed)
        self.actor, self.critic = build_actor(), build_critic()
        self.a_opt = tf.keras.optimizers.Adam(lr)
        self.c_opt = tf.keras.optimizers.Adam(1e-3)
        self.use_ewc, self.use_replay, self.use_detect = ewc, replay, detect
        self.lam, self.beta, self.replay_size = ewc_lambda, replay_beta, replay_size
        # continual-learning state
        self.fisher = None
        self.theta_star = None
        self.replay_obs = np.zeros((0, OBS), np.float32)
        self.replay_mask = np.zeros((0, N_RELAY), bool)
        self.replay_logits = np.zeros((0, sum(HEADS)), np.float32)
        self.history = collections.deque(maxlen=20)   # (weights, obs sample, masks) snapshots
        self.cusum = None
        self.detections = []

    # ------------------------------------------------------------ acting
    @tf.function(reduce_retracing=True)
    def _logits(self, obs, rmask):
        return masked_logits(self.actor(obs), rmask)

    def act(self, obs, rmask, greedy=False):
        lg = self._logits(tf.constant(obs), tf.constant(rmask)).numpy()
        acts, lp = np.zeros((len(obs), 4), int), np.zeros(len(obs))
        for k in range(4):
            l = lg[:, SPLITS[k]:SPLITS[k + 1]]
            l = l - l.max(1, keepdims=True)
            p = np.exp(l); p /= p.sum(1, keepdims=True)
            if greedy:
                a = p.argmax(1)
            else:
                a = (p.cumsum(1) > self.rng.rand(len(p), 1)).argmax(1)
            acts[:, k] = a
            lp += np.log(p[np.arange(len(p)), a] + 1e-12)
        return acts, lp

    # ------------------------------------------------------------ rollout
    def rollout(self, cond, n_envs=8, seed=0):
        envs = [UAVSwarmEnv(cond, seed=seed * 1000 + e) for e in range(n_envs)]
        obs = np.stack([e.obs() for e in envs])
        B = dict(obs=[], act=[], logp=[], mask=[], alive=[], rew=[], val=[])
        stats = collections.defaultdict(float)
        for t in range(T_EP):
            rm = np.stack([e.relay_mask() for e in envs])
            al = np.stack([e.alive.copy() for e in envs])
            a, lp = self.act(obs.reshape(-1, OBS), rm.reshape(-1, N_RELAY))
            v = self.critic(obs.reshape(n_envs, -1)).numpy()[:, 0]
            a = a.reshape(n_envs, N_UAV, 4)
            nobs, rews = [], []
            for k, e in enumerate(envs):
                o, r, _, info = e.step(a[k])
                nobs.append(o); rews.append(r)
                for key in ("gen", "delivered", "energy", "risk", "jam_obs", "frac_dead",
                            "ctrl_bits", "data_bits"):
                    stats[key] += info[key]
                if info["delivered"] > 0:
                    stats["delay_w"] += info["delay_slots"] * info["delivered"]
            B["obs"].append(obs); B["act"].append(a); B["logp"].append(lp.reshape(n_envs, N_UAV))
            B["mask"].append(rm); B["alive"].append(al); B["rew"].append(rews); B["val"].append(v)
            obs = np.stack(nobs)
        B = {k: np.array(v) for k, v in B.items()}
        n = T_EP * n_envs
        summary = dict(pdr=stats["delivered"] / max(stats["gen"], 1),
                       ret=B["rew"].sum(0).mean(),
                       delay=stats["delay_w"] / max(stats["delivered"], 1e-9),
                       energy_per_pkt=stats["energy"] / max(stats["delivered"], 1e-9),
                       risk=stats["risk"] / n,
                       comm_overhead=stats["ctrl_bits"] / max(stats["ctrl_bits"] + stats["data_bits"], 1e-9),
                       detect_stat=stats["jam_obs"] / n + 3.0 * stats["frac_dead"] / n)
        return B, summary

    # ------------------------------------------------------------ change detection
    def check_change(self, x, it, k=0.15, h=0.6):
        """Two-sided CUSUM on the per-iteration disruption statistic. Returns True on alarm."""
        if self.cusum is None:
            self.cusum = dict(mean=x, n=1, gp=0.0, gn=0.0)
            return False
        c = self.cusum
        c["gp"] = max(0.0, c["gp"] + x - c["mean"] - k)
        c["gn"] = max(0.0, c["gn"] - x + c["mean"] - k)
        if c["gp"] > h or c["gn"] > h:
            self.detections.append(it)
            self.cusum = dict(mean=x, n=1, gp=0.0, gn=0.0)
            return True
        c["n"] += 1
        c["mean"] += (x - c["mean"]) / c["n"]
        return False

    # ------------------------------------------------------------ consolidation (EWC + replay)
    def consolidate(self, steps_back=15):
        """Protect the policy as it was BEFORE the detected change.

        CUSUM has detection lag (observed 1-4 iterations in practice): check_change
        only returns True a few iterations after the real change, so steps_back=1
        (the old default) grabbed a snapshot already a little into the NEW condition,
        not the clean end-of-previous-condition weights. That snapshot is what EWC's
        Fisher info and the replay buffer get built from, so a mistimed anchor means
        a stronger penalty just locks in a half-corrupted state harder, not a cleaner
        one -- this was silently masked before because B/C didn't conflict enough for
        it to matter. steps_back=15 (with history's maxlen raised to 20) reaches back
        comfortably past the lag while staying within the previous condition's own
        training window (conditions run 40-60 iterations each)."""
        if len(self.history) < steps_back + 1:
            return
        weights, obs, mask = self.history[-(steps_back + 1)]
        cur = self.actor.get_weights()
        self.actor.set_weights(weights)
        logits = self._logits(tf.constant(obs), tf.constant(mask)).numpy()
        if self.use_replay:
            self.replay_obs = np.concatenate([self.replay_obs, obs])
            self.replay_mask = np.concatenate([self.replay_mask, mask])
            self.replay_logits = np.concatenate([self.replay_logits, logits])
            if len(self.replay_obs) > self.replay_size:       # keep a uniform sample over tasks
                keep = self.rng.choice(len(self.replay_obs), self.replay_size, replace=False)
                self.replay_obs, self.replay_mask = self.replay_obs[keep], self.replay_mask[keep]
                self.replay_logits = self.replay_logits[keep]
        if self.use_ewc:
            F = [np.zeros_like(w) for w in self.actor.trainable_variables]
            idx = self.rng.choice(len(obs), min(512, len(obs)), replace=False)
            chunks = np.array_split(idx, 32)
            for ch in chunks:
                o, m = tf.constant(obs[ch]), tf.constant(mask[ch])
                a, _ = self.act(obs[ch], mask[ch])
                with tf.GradientTape() as tape:
                    lp, _ = head_logp(masked_logits(self.actor(o), m), tf.constant(a))
                    l = tf.reduce_mean(lp)
                g = tape.gradient(l, self.actor.trainable_variables)
                for j, gj in enumerate(g):
                    F[j] += (gj.numpy() ** 2) * len(ch) / len(chunks)
            mean_f = np.mean(np.concatenate([f.ravel() for f in F]))
            F = [f / (mean_f + 1e-12) for f in F]
            self.fisher = F if self.fisher is None else [a + b for a, b in zip(self.fisher, F)]
            self.theta_star = [w.numpy().copy() for w in self.actor.trainable_variables]
        self.actor.set_weights(cur)

    # ------------------------------------------------------------ PPO update
    def update(self, B, gamma=0.95, lam=0.95, epochs=4, n_mb=4, clip=0.2, ent_coef=0.01):
        T, E = B["rew"].shape
        adv = np.zeros((T, E)); last = 0.0
        vals = np.concatenate([B["val"], np.zeros((1, E))])
        for t in reversed(range(T)):
            d = B["rew"][t] + gamma * vals[t + 1] * (t < T - 1) - vals[t]
            last = d + gamma * lam * last * (t < T - 1)
            adv[t] = last
        ret = adv + B["val"]
        gobs = B["obs"].reshape(T * E, -1).astype(np.float32)
        ret_f = ret.reshape(-1).astype(np.float32)
        # agent-level samples
        obs = B["obs"].reshape(-1, OBS).astype(np.float32)
        act = B["act"].reshape(-1, 4)
        olp = B["logp"].reshape(-1).astype(np.float32)
        msk = B["mask"].reshape(-1, N_RELAY)
        alive = B["alive"].reshape(-1)
        a_adv = np.repeat(adv.reshape(-1), N_UAV)
        a_adv = ((a_adv - a_adv.mean()) / (a_adv.std() + 1e-8)).astype(np.float32)
        keep = np.where(alive)[0]
        # store snapshot for possible later consolidation
        snap = self.rng.choice(keep, min(1000, len(keep)), replace=False)
        self.history.append(([w.copy() for w in self.actor.get_weights()], obs[snap], msk[snap]))
        for _ in range(epochs):
            perm = self.rng.permutation(keep)
            for mb in np.array_split(perm, n_mb):
                self._actor_step(obs[mb], msk[mb], act[mb], olp[mb], a_adv[mb])
            gp = self.rng.permutation(len(gobs))
            for mb in np.array_split(gp, n_mb):
                self._critic_step(gobs[mb], ret_f[mb])

    def _actor_step(self, o, m, a, olp, adv):
        has_rep = self.use_replay and len(self.replay_obs) > 0
        if has_rep:
            r = self.rng.choice(len(self.replay_obs), min(256, len(self.replay_obs)), replace=False)
        with tf.GradientTape() as tape:
            lg = masked_logits(self.actor(o), m)
            lp, ent = head_logp(lg, tf.constant(a))
            ratio = tf.exp(lp - olp)
            loss = -tf.reduce_mean(tf.minimum(ratio * adv, tf.clip_by_value(ratio, 1 - 0.2, 1 + 0.2) * adv))
            loss -= 0.01 * tf.reduce_mean(ent)
            if self.use_ewc and self.fisher is not None:
                pen = tf.add_n([tf.reduce_sum(f * tf.square(w - ws)) for f, w, ws in
                                zip(self.fisher, self.actor.trainable_variables, self.theta_star)])
                loss += 0.5 * self.lam * pen / 1e4
            if has_rep:
                nl = masked_logits(self.actor(self.replay_obs[r]), self.replay_mask[r])
                loss += self.beta * tf.reduce_mean(head_kl(self.replay_logits[r], nl))
        g = tape.gradient(loss, self.actor.trainable_variables)
        g, _ = tf.clip_by_global_norm(g, 0.5)
        self.a_opt.apply_gradients(zip(g, self.actor.trainable_variables))

    def _critic_step(self, o, r):
        with tf.GradientTape() as tape:
            v = self.critic(o)[:, 0]
            loss = tf.reduce_mean(tf.square(v - r))
        g = tape.gradient(loss, self.critic.trainable_variables)
        g, _ = tf.clip_by_global_norm(g, 0.5)
        self.c_opt.apply_gradients(zip(g, self.critic.trainable_variables))

    # ------------------------------------------------------------ evaluation
    def evaluate(self, cond, episodes=8, comm_drop=0.0, seed=12345):
        return evaluate_policy(lambda e: self.act(e.obs(), e.relay_mask(), greedy=True)[0],
                               cond, episodes, comm_drop, seed)

    def evaluate_transition(self, cond_before, cond_after, **kw):
        return evaluate_transition(lambda e: self.act(e.obs(), e.relay_mask(), greedy=True)[0],
                                   cond_before, cond_after, **kw)


def evaluate_policy(policy, cond, episodes=8, comm_drop=0.0, seed=12345):
    s = collections.defaultdict(float)
    for ep in range(episodes):
        e = UAVSwarmEnv(cond, seed=seed + ep, comm_drop=comm_drop)
        done = False
        while not done:
            _, r, done, info = e.step(policy(e))
            s["ret"] += r
            for k in ("gen", "delivered", "energy", "risk", "ctrl_bits", "data_bits"):
                s[k] += info[k]
            if info["delivered"] > 0:
                s["delay_w"] += info["delay_slots"] * info["delivered"]
    return dict(pdr=s["delivered"] / max(s["gen"], 1), ret=s["ret"] / episodes,
                delay=s["delay_w"] / max(s["delivered"], 1e-9),
                energy_per_pkt=s["energy"] / max(s["delivered"], 1e-9),
                risk=s["risk"] / (episodes * T_EP),
                comm_overhead=s["ctrl_bits"] / max(s["ctrl_bits"] + s["data_bits"], 1e-9))


# ------------------------------------------------------------ M3: in-mission recovery
def evaluate_transition(policy, cond_before, cond_after, switch_slot=100, total_slots=200,
                         episodes=4, window=10, eps=0.1, recover_slots=10, comm_drop=0.0,
                         seed=30000):
    """Measure delivery ratio through an in-mission condition change at `switch_slot`
    (env.set_condition, not a fresh reset), per docs/task2_metrics.md M3:
      T_rec        = first slot after the change where windowed PDR stays >= (1-eps)*PDR_pre
                     for `recover_slots` consecutive slots (None if it never recovers)
      dip_depth    = PDR_pre - min(PDR) during the post-change window
      resil_loss   = sum(max(PDR_pre - PDR(t), 0)) over the post-change window
    PDR(t) is a sliding `window`-slot delivery ratio, averaged over `episodes` runs so a
    single episode's Poisson packet-generation noise doesn't dominate the curve.
    """
    curves, mob_curves = [], []
    for ep in range(episodes):
        e = UAVSwarmEnv(cond_before, seed=seed + ep, comm_drop=comm_drop)
        gen_w, deliv_w = collections.deque(maxlen=window), collections.deque(maxlen=window)
        pdr_t = np.zeros(total_slots)
        kappa_t = np.zeros(total_slots)
        for t in range(total_slots):
            if t == switch_slot:
                e.set_condition(cond_after)
            al = e.alive.copy()
            act = policy(e)
            kappa_t[t] = (act[al, 0] != 4).mean() if al.any() else 0.0   # move index 4 = hover
            _, _, _, info = e.step(act)
            gen_w.append(info["gen"]); deliv_w.append(info["delivered"])
            pdr_t[t] = sum(deliv_w) / max(sum(gen_w), 1e-9)
        curves.append(pdr_t)
        mob_curves.append(kappa_t)
    pdr_t = np.mean(curves, axis=0)
    kappa_t = np.mean(mob_curves, axis=0)
    pdr_pre = float(pdr_t[max(0, switch_slot - window):switch_slot].mean())
    post = pdr_t[switch_slot:]
    dip_depth = float(pdr_pre - post.min())
    thresh = (1 - eps) * pdr_pre
    recovered = post >= thresh
    t_rec = None
    for t in range(len(post) - recover_slots + 1):
        if recovered[t:t + recover_slots].all():
            t_rec = int(t)
            break
    resil_loss = float(np.clip(pdr_pre - post, 0, None).sum())
    # M8: mobility share (non-hover moves / all decisions) steady-state vs. during recovery
    kappa_pre = float(kappa_t[max(0, switch_slot - window):switch_slot].mean())
    kappa_recovery = float(kappa_t[switch_slot:switch_slot + recover_slots].mean())
    return dict(pdr_pre=pdr_pre, dip_depth=dip_depth, t_rec=t_rec, resil_loss=resil_loss,
                pdr_series=pdr_t.tolist(), kappa_pre=kappa_pre, kappa_recovery=kappa_recovery,
                kappa_series=kappa_t.tolist())
