"""
UAV swarm relay environment (ECE 627/527 Project 2).

6 UAVs collect packets from 20 ground sensors and relay them, hop by hop,
to a ground base station (BS). Each slot every alive UAV picks:
  move  (5): N, S, E, W, hover          -> physical action
  relay (N+1): BS or another UAV        -> network action
  chan  (M): channel index              -> network action
  power (3): transmit power level       -> network action
UAV->BS bandwidth is shared and split with the bandwidth price from HW part (a).

Conditions:
  A  nominal
  B  static broadband jammer sitting on UAV 2's slot (500,400) -- the north relay
     chain's chokepoint (UAV0 -> UAV2 -> UAV4 -> BS). Blocks every channel for
     anyone relaying INTO UAV2 (receiver-indexed jam), forcing north-origin
     traffic to detour south via UAV1/UAV3. A UAV can't see another UAV's own
     jam reading, only its position/alive flag/link strength, so this isn't
     reactively solvable from the local observation -- it has to be learned.
  C  relay failure: UAV 3 AND UAV 5 (500,600 and 250,550), the whole south relay
     chain -- the one B's detour now depends on. Failing only UAV3 left an easy
     one-hop detour straight to UAV5 (532 m, still clears the SINR threshold),
     so nothing forced a real choice; with both gone, UAV1's only viable way
     out is back through UAV2 (403 m, SINR ~15 -- confirmed no other shortcut
     exists), the exact slot B just taught the policy to avoid.
  D  UNSEEN: mobile channel-sweeping jammer + UAV 0 fails
"""
import numpy as np

N_UAV, N_SENS, N_CH, N_PWR = 6, 20, 4, 3
N_MOVE, N_RELAY = 5, N_UAV + 1          # relay index 0 = BS, k = UAV k-1
AREA, H = 1000.0, 100.0
BS_POS = np.array([0.0, 500.0])
V_MOVE = 25.0                            # m per slot
T_EP = 80                                # slots per episode
D_MAX = 8                                # packet deadline (slots)
LAMBDA = 0.25                            # packets / sensor / slot
COVER_R = 250.0                          # sensor coverage radius (m)
PWR_DBM = np.array([20.0, 15.0, 10.0])   # power levels
PWR_W = 10 ** ((PWR_DBM - 30) / 10)
B_CH = 1.0                               # MHz per channel (UAV-UAV)
B_BS = 3.0                               # MHz shared BS backhaul bandwidth
PKT = 0.5                                # Mbit per packet (fluid model: fractional packets allowed)
GAMMA_TH = 10 ** (3 / 10)                # 3 dB outage threshold
RISK_MARGIN = 10 ** (3 / 10)             # links within 3 dB of outage are "at risk"
P_HOVER, P_MOVE = 1.0, 0.5               # normalized propulsion energy per slot
W = dict(deliv=1.0, delay=0.2, energy=0.1, risk=0.2)   # objective weights w1..w4
CTRL_BITS_PER_LINK = 32.0                # header bits per active transmission (relay/chan/power id)
CTRL_BITS_BROADCAST = 16.0               # bandwidth-price broadcast, once per slot (M6 comm overhead)

MOVES = np.array([[0, 1], [0, -1], [1, 0], [-1, 0], [0, 0]], float) * V_MOVE

FORMATION = np.array([[750, 300], [750, 700], [500, 400],
                      [500, 600], [250, 450], [250, 550]], float)
rng0 = np.random.RandomState(7)
SENSORS = np.concatenate([
    rng0.normal([820, 300], 70, (8, 2)),
    rng0.normal([820, 700], 70, (8, 2)),
    np.column_stack([rng0.uniform(600, 950, 4), rng0.uniform(150, 850, 4)])]).clip(0, AREA)

FAILED = {"A": [], "B": [], "C": [3, 5], "D": [0]}


def gain_lin(d3):
    """Log-distance path loss calibrated so SNR(300 m, 20 dBm) ~ 15 dB, exponent 2.5."""
    snr_db_300 = 15.0
    return 10 ** ((snr_db_300 - 25 * np.log10(np.maximum(d3, 1.0) / 300.0)) / 10) / PWR_W[0]


class UAVSwarmEnv:
    obs_dim = 2 + 1 + 1 + 1 + N_CH + N_CH + N_UAV * 5 + N_UAV + 2

    def __init__(self, cond="A", seed=0, comm_drop=0.0):
        self.rng = np.random.RandomState(seed)
        self.cond = cond
        self.comm_drop = comm_drop          # prob. that neighbor info is missing (comm-constrained case)
        self.reset()

    # ---------------- jammer ----------------
    def jammer(self):
        if self.cond == "B":
            # 9 dB, not the 17 dB used for D: at 17 dB the jammer also blocks UAV3
            # (200 m away, the south-chain detour), collapsing the whole swarm
            # instead of just forcing a reroute. Checked numerically (not just by
            # position) that at 9 dB UAV2 stays blocked (SINR ~0.9, well under the
            # 3 dB/~2.0 threshold) while UAV3 stays usable (SINR ~5.6).
            return np.array([500.0, 400.0]), list(range(N_CH)), 10 ** (9 / 10)
        if self.cond == "D":
            ang = 2 * np.pi * self.t / 40.0
            pos = np.array([450 + 200 * np.cos(ang), 500 + 250 * np.sin(ang)])
            k = (self.t // 10) % N_CH
            return pos, [k, (k + 1) % N_CH], 10 ** (17 / 10)
        return None, [], 0.0

    def set_condition(self, cond):
        """Switch condition mid-episode (for in-mission before/during/after measurement,
        M3). Re-applies the new condition's failure set immediately; the jammer already
        reads self.cond dynamically each step."""
        self.cond = cond
        self.alive = np.ones(N_UAV, bool)
        self.alive[FAILED[cond]] = False

    def reset(self):
        self.t = 0
        self.pos = FORMATION + self.rng.uniform(-30, 30, FORMATION.shape)
        self.alive = np.ones(N_UAV, bool)
        self.alive[FAILED[self.cond]] = False
        self.queue = np.zeros((N_UAV, D_MAX + 1))      # packet counts by age
        self.energy_used = np.zeros(N_UAV)
        self.price = 0.0
        self.last_rate = np.zeros(N_UAV)
        self._compute_interference(np.zeros(N_UAV, int), np.zeros(N_UAV, int), np.zeros(N_UAV, int))
        return self.obs()

    # ---------------- channel helpers ----------------
    def _d3(self, a, b):
        return np.sqrt(((a - b) ** 2).sum(-1) + H ** 2)

    def _rx_positions(self):
        return np.vstack([BS_POS[None], self.pos])      # index 0 = BS

    def _compute_interference(self, relay, chan, pwr):
        """Jamming power at each receiver (BS + UAVs) per channel, normalized by noise."""
        jpos, jch, jp = self.jammer()
        rx = self._rx_positions()
        J = np.zeros((N_UAV + 1, N_CH))
        if jpos is not None:
            g = gain_lin(self._d3(rx, jpos[None]))
            for c in jch:
                J[:, c] = jp * g * 1e-3
        self.jam = J
        return J

    # ---------------- observation ----------------
    def obs(self):
        o = np.zeros((N_UAV, self.obs_dim), np.float32)
        tot_q = self.queue.sum(1)
        jam_db = np.clip(10 * np.log10(1 + self.jam) / 30.0, 0, 1)
        for i in range(N_UAV):
            v = [self.pos[i] / AREA, [1 - self.energy_used[i] / (T_EP * 2.0)],
                 [min(tot_q[i] / 20.0, 1.0)], [float(self.alive[i])],
                 jam_db[i + 1], jam_db[0]]
            nb = np.zeros((N_UAV, 5))
            for j in range(N_UAV):
                if j == i or (self.comm_drop > 0 and self.rng.rand() < self.comm_drop):
                    continue
                d = self._d3(self.pos[i], self.pos[j])
                nb[j] = [*(self.pos[j] - self.pos[i]) / AREA, float(self.alive[j]),
                         np.clip(10 * np.log10(PWR_W[0] * gain_lin(d)) / 30.0, -1, 1),
                         min(tot_q[j] / 20.0, 1.0)]
            dbs = self._d3(self.pos[i], BS_POS)
            v += [nb.ravel(), np.eye(N_UAV)[i],
                  [np.clip(10 * np.log10(PWR_W[0] * gain_lin(dbs)) / 30.0, -1, 1)],
                  [min(self.price, 5.0) / 5.0]]
            o[i] = np.concatenate([np.ravel(x) for x in v])
        return o

    def relay_mask(self):
        m = np.ones((N_UAV, N_RELAY), bool)
        for i in range(N_UAV):
            m[i, i + 1] = False
            m[i, 1:][~self.alive] = False
        return m

    # ---------------- step ----------------
    def step(self, act):
        """act: int array [N_UAV, 4] = (move, relay, chan, power)."""
        mv, relay, chan, pw = act[:, 0], act[:, 1], act[:, 2], act[:, 3]
        al = self.alive
        # 1) movement + energy
        newpos = (self.pos + MOVES[mv]).clip(0, AREA)
        self.pos[al] = newpos[al]
        moving = (mv != 4) & al
        e = np.where(al, P_HOVER + P_MOVE * moving + 10 * PWR_W[pw], 0.0)
        self.energy_used += e

        # 2) sensors generate packets; covered ones are collected by nearest alive UAV
        gen = self.rng.poisson(LAMBDA, N_SENS)
        n_gen = gen.sum()
        dist = np.linalg.norm(SENSORS[:, None] - self.pos[None], axis=-1)
        dist[:, ~al] = np.inf
        near = dist.argmin(1)
        covered = dist[np.arange(N_SENS), near] <= COVER_R
        for k in np.where(covered)[0]:
            self.queue[near[k], 0] += gen[k]
        lost_uncovered = gen[~covered].sum()

        # 3) link SINRs (swarm interference + jamming)
        self._compute_interference(relay, chan, pw)
        rx = self._rx_positions()
        sinr = np.zeros(N_UAV)
        for i in np.where(al)[0]:
            r = relay[i]
            if r > 0 and not al[r - 1]:
                continue
            g = gain_lin(self._d3(self.pos[i], rx[r]))
            interf = 0.0
            for k in np.where(al)[0]:
                if k != i and chan[k] == chan[i] and relay[k] != r and (r == 0 or k != r - 1):
                    interf += PWR_W[pw[k]] * gain_lin(self._d3(self.pos[k], rx[r]))
            # same receiver, same channel -> collision
            collide = any(k != i and al[k] and relay[k] == r and chan[k] == chan[i] for k in range(N_UAV))
            noise = PWR_W[0] / 10 ** (15 / 10) * gain_lin(np.array(300.0))  # so SNR(300m)=15dB
            s = PWR_W[pw[i]] * g / (noise * (1 + self.jam[r, chan[i]]) + interf)
            sinr[i] = 0.0 if collide and r > 0 else s

        # 4) bandwidth price for shared BS backhaul (HW part a, high-SNR closed form):
        #    b_i = w_i / mu, mu = sum(w) / B_BS, weights = queue backlog
        to_bs = al & (relay == 0)
        w = self.queue.sum(1) * to_bs
        self.price = w.sum() / B_BS if w.sum() > 0 else 0.0
        bw = np.where(to_bs, w / max(self.price, 1e-9), B_CH)
        rate = np.where(sinr >= GAMMA_TH, bw * np.log2(1 + sinr), 0.0)   # Mbps
        cap = rate / PKT
        self.last_rate = rate

        # 5) transmit (oldest first), packets move one hop per slot
        incoming = np.zeros((N_UAV, D_MAX + 1))
        delivered, delay_sum = 0.0, 0.0
        n_active_tx, pkts_sent_total = 0, 0.0
        for i in np.where(al)[0]:
            c = cap[i]
            sent = np.zeros(D_MAX + 1)
            for a in range(D_MAX, -1, -1):
                take = min(c, self.queue[i, a])
                sent[a] = take
                c -= take
                if c <= 0:
                    break
            self.queue[i] -= sent
            if sent.sum() > 0:
                n_active_tx += 1
                pkts_sent_total += sent.sum()
            if relay[i] == 0:
                delivered += sent.sum()
                delay_sum += (sent * (np.arange(D_MAX + 1) + 1)).sum()
            else:
                incoming[relay[i] - 1] += sent
        self.queue += incoming
        # M6 communication overhead: control bits (per-link header + the shared
        # bandwidth-price broadcast) vs. data bits actually carried this slot.
        data_bits = pkts_sent_total * PKT * 1e6
        ctrl_bits = n_active_tx * CTRL_BITS_PER_LINK + CTRL_BITS_BROADCAST
        # packets sitting at a failed UAV are lost
        self.queue[~al] = 0
        # 6) aging + deadline expiry
        expired = self.queue[:, D_MAX].sum()
        self.queue[:, 1:] = self.queue[:, :-1].copy()
        self.queue[:, 0] = 0

        # 7) objective terms
        links = al & (sinr > 0)
        risk = float(np.mean(sinr[al] < GAMMA_TH * RISK_MARGIN)) if al.any() else 0.0
        deliv = delivered / max(n_gen, 1)
        delay = (delay_sum / delivered / D_MAX) if delivered > 0 else 1.0
        energy = e[al].mean() / (P_HOVER + P_MOVE + 10 * PWR_W[0])
        reward = W["deliv"] * deliv - W["delay"] * delay - W["energy"] * energy - W["risk"] * risk

        self.t += 1
        info = dict(gen=n_gen, delivered=delivered, delay_slots=delay_sum / max(delivered, 1e-9) if delivered else np.nan,
                    energy=e.sum(), risk=risk, lost_uncovered=lost_uncovered, expired=expired,
                    jam_obs=float(np.log10(1 + self.jam[1:][al]).max(1).mean()) if al.any() else 0.0,
                    frac_dead=1 - al.mean(), price=self.price, links=int(links.sum()),
                    ctrl_bits=ctrl_bits, data_bits=data_bits)
        return self.obs(), reward, self.t >= T_EP, info


# ---------------- reactive heuristic baseline ----------------
STATIC_CH = [0, 0, 1, 2, 3, 3]   # hand-planned reuse: links 0->2 and 1->3 are far apart; BS uplinks are orthogonal


def heuristic_policy(env):
    """Static formation + reactive rules (no learning):
    - hover in place
    - relay to the nearest alive UAV that is closer to the BS (or to the BS if within reach)
    - keep the hand-planned channel unless it is jammed at the receiver; jammed UAVs hop to the
      free channel used by the fewest other UAV-UAV links
    - max power"""
    act = np.zeros((N_UAV, 4), int)
    act[:, 0] = 4
    for i in range(N_UAV):
        di = np.linalg.norm(env.pos[i] - BS_POS)
        best, bd = 0, None
        if di > 380:
            for j in range(N_UAV):
                if j != i and env.alive[j]:
                    dj = np.linalg.norm(env.pos[j] - BS_POS)
                    dij = np.linalg.norm(env.pos[i] - env.pos[j])
                    if dj < di - 50 and (bd is None or dij < bd):
                        best, bd = j + 1, dij
        act[i, 1] = best
        act[i, 2] = STATIC_CH[i]
    jammed = np.array([env.jam[act[i, 1], act[i, 2]] > 1.0 for i in range(N_UAV)])
    load = np.zeros(N_CH)
    for i in range(N_UAV):                      # pass 1: un-jammed links keep their channel
        if not jammed[i] and act[i, 1] != 0 and env.alive[i]:
            load[act[i, 2]] += 1
    for i in np.where(jammed)[0]:               # pass 2: jammed links hop
        r = act[i, 1]
        free = [k for k in range(N_CH) if env.jam[r, k] <= 1.0] or [int(env.jam[r].argmin())]
        c = min(free, key=lambda k: load[k])
        act[i, 2] = c
        if r != 0 and env.alive[i]:
            load[c] += 1
    return act
