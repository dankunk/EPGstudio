"""
Grammar- and duration-constrained decoding of frame-level waveform posteriors.

The decoder is a hidden Markov model whose states are expanded so that every
waveform has a minimum bout length: class ``k`` is a left-to-right chain of
``m_k`` states, and only the last state of the chain may loop or exit. Exits go
to the first state of another class with probabilities estimated from training
annotations, restricted to transitions allowed by the EPG grammar (or actually
observed in the training data). Network posteriors are converted to scaled
likelihoods (posterior / class prior) as in standard hybrid NN-HMM decoding.

Back-pointers are only stored for chain entry and exit decisions, so memory is
O(T x K) rather than O(T x states).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

from .epg_io import GRAMMAR, IGNORE_LABEL, NUM_CLASSES, runs

NEG = -1e30


@dataclass
class DecoderStats:
    """Transition and duration statistics learned from training annotations."""
    frame_sec: float
    transition_counts: List[List[float]]
    start_counts: List[float]
    min_dur_sec: List[float]
    mean_dur_sec: List[float]
    class_prior: List[float]
    class_present: List[bool] = field(default_factory=list)
    train_prior: List[float] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "DecoderStats":
        return DecoderStats(**{k: v for k, v in d.items() if k in DecoderStats.__dataclass_fields__})


def estimate_stats(frame_labels: Sequence[np.ndarray], frame_sec: float,
                   min_dur_percentile: float = 5.0) -> DecoderStats:
    K = NUM_CLASSES
    trans = np.zeros((K, K))
    start = np.zeros(K)
    uncensored_durs: Dict[int, List[float]] = {k: [] for k in range(K)}
    all_durs: Dict[int, List[float]] = {k: [] for k in range(K)}
    counts = np.zeros(K)
    for lab in frame_labels:
        lab = np.asarray(lab)
        valid = np.asarray(lab[lab >= 0], dtype=np.int64)
        if len(valid):
            counts += np.bincount(valid, minlength=K)[:K]
        seq = [r for r in runs(lab) if r[0] >= 0]
        if not seq:
            continue
        start[seq[0][0]] += 1
        L = len(lab)
        for i, (k, s, e) in enumerate(seq):
            dur = (e - s) * frame_sec
            all_durs[k].append(dur)
            # Exclude start/end/gap-censored bouts when estimating bout duration statistics
            if s > 0 and lab[s - 1] >= 0 and e < L and lab[e] >= 0:
                uncensored_durs[k].append(dur)
            if i + 1 < len(seq):
                nk, ns, _ = seq[i + 1]
                if ns == e and nk != k:
                    trans[k, nk] += 1
    default_min = {0: 2.0, 1: 2.0, 2: 5.0, 3: 10.0, 4: 5.0, 5: 5.0, 6: 1.0}
    default_mean = {0: 120.0, 1: 60.0, 2: 90.0, 3: 900.0, 4: 300.0, 5: 300.0, 6: 6.0}
    min_dur, mean_dur = [], []
    for k in range(K):
        durs_min = uncensored_durs[k] if len(uncensored_durs[k]) >= 3 else all_durs[k]
        if len(durs_min) >= 3:
            min_dur.append(float(np.percentile(durs_min, min_dur_percentile)))
        else:
            min_dur.append(default_min[k])
        durs_mean = all_durs[k]
        if len(durs_mean) >= 3:
            mean_dur.append(float(np.mean(durs_mean)))
        else:
            mean_dur.append(default_mean[k])
    prior = (counts + 1.0) / (counts.sum() + K)
    present = (counts > 0).tolist()
    return DecoderStats(frame_sec, trans.tolist(), start.tolist(), min_dur, mean_dur, prior.tolist(), present)


@dataclass
class DecoderConfig:
    enabled: bool = True
    duration_scale: float = 1.0      # multiplies the learned minimum bout lengths
    max_min_frames: int = 120        # cap on chain length per class
    prior_weight: float = 1.0        # 1 = full posterior/prior conversion
    allow_observed: bool = True      # also allow transitions seen in training data
    switch_penalty: float = 0.0      # extra log-penalty per waveform change


def _transition_matrix(stats: DecoderStats, cfg: DecoderConfig) -> np.ndarray:
    counts = np.asarray(stats.transition_counts, dtype=np.float64)
    allowed = GRAMMAR.copy()
    if cfg.allow_observed:
        allowed |= counts >= 2
    np.fill_diagonal(allowed, False)
    probs = np.where(allowed, counts + 0.5, 0.0)
    row = probs.sum(axis=1, keepdims=True)
    probs = np.divide(probs, row, out=np.zeros_like(probs), where=row > 0)
    with np.errstate(divide="ignore"):
        logA = np.where(probs > 0, np.log(probs), NEG)
    return logA


def _decoder_params(stats: DecoderStats, cfg: DecoderConfig, K: int):
    fs = stats.frame_sec
    m = np.array([int(np.clip(round(stats.min_dur_sec[k] * cfg.duration_scale / fs), 1, cfg.max_min_frames))
                  for k in range(K)], dtype=np.int64)
    mean_frames = np.array([max(stats.mean_dur_sec[k] / fs, m[k] + 1.0) for k in range(K)])
    tail = np.maximum(mean_frames - m + 1.0, 1.5)
    p_stay = 1.0 - 1.0 / tail
    log_stay = np.log(p_stay)
    log_exit = np.log(1.0 - p_stay) - cfg.switch_penalty
    logA = _transition_matrix(stats, cfg)
    start = np.asarray(stats.start_counts, dtype=np.float64) + 0.2
    start[0] += 1.0
    log_start = np.log(start / start.sum())
    return m, log_stay, log_exit, logA, log_start


def _core_py(emis, m, log_stay, log_exit, logA, log_start):
    """Duration-constrained Viterbi in semi-Markov form.

    ``L[k]`` is the best score of being in the open-ended tail of class k at time t
    (bout already >= m_k frames). A bout of class k entered at time s contributes
    ``E[s, k] + sum(emis[s:s+m_k, k])`` before reaching its tail. Back-pointers:
    ``stay[t, k]`` (tail looped vs. just completed its minimum), ``src[t, k]``
    (class we came from when entering k at t, -1 = start of recording)."""
    T, K = emis.shape
    cs = np.zeros((T + 1, K))
    cs[1:] = np.cumsum(emis, axis=0)
    E = np.full((T, K), NEG)
    src = np.full((T, K), -1, dtype=np.int64)
    stay = np.zeros((T, K), dtype=np.bool_)
    L = np.full(K, NEG)
    for k in range(K):
        E[0, k] = log_start[k]
        if m[k] == 1:
            L[k] = log_start[k] + emis[0, k]
    for t in range(1, T):
        ex = L + log_exit
        for l in range(K):
            best, arg = NEG, -1
            for k in range(K):
                v = ex[k] + logA[k, l]
                if v > best:
                    best, arg = v, k
            E[t, l] = best
            src[t, l] = arg
        newL = np.empty(K)
        for k in range(K):
            a = L[k] + log_stay[k] + emis[t, k]
            s0 = t - m[k] + 1
            b = E[s0, k] + cs[t + 1, k] - cs[s0, k] if s0 >= 0 else NEG
            if a >= b:
                newL[k] = a
                stay[t, k] = True
            else:
                newL[k] = b
        L = newL
    return L, E, src, stay, cs


try:  # optional JIT: ~25x faster decoding
    from numba import njit as _njit
    _core = _njit(cache=True)(_core_py)
except Exception:  # pragma: no cover - numba not installed
    _core = None

FAST_DECODER = _core is not None


def _core_fallback(emis, m, log_stay, log_exit, logA, log_start):
    """Same algorithm on Python lists (faster than numpy for 7-element vectors)."""
    T, K = emis.shape
    cs_arr = np.zeros((T + 1, K))
    cs_arr[1:] = np.cumsum(emis, axis=0)
    e = emis.tolist(); cs = cs_arr.tolist()
    A = logA.tolist(); lst = log_stay.tolist(); lex = log_exit.tolist(); mm = [int(x) for x in m]
    rk = range(K)
    E = [[NEG] * K for _ in range(T)]
    src = [[-1] * K for _ in range(T)]
    stay = [[False] * K for _ in range(T)]
    E[0] = [float(x) for x in log_start]
    L = [log_start[k] + e[0][k] if mm[k] == 1 else NEG for k in rk]
    for t in range(1, T):
        ex = [L[k] + lex[k] for k in rk]
        Et, St = E[t], src[t]
        for l in rk:
            best, arg = NEG, -1
            for k in rk:
                v = ex[k] + A[k][l]
                if v > best:
                    best, arg = v, k
            Et[l] = best; St[l] = arg
        et, cst, stt = e[t], cs[t + 1], stay[t]
        newL = [0.0] * K
        for k in rk:
            a = L[k] + lst[k] + et[k]
            s0 = t - mm[k] + 1
            b = E[s0][k] + cst[k] - cs[s0][k] if s0 >= 0 else NEG
            if a >= b:
                newL[k] = a; stt[k] = True
            else:
                newL[k] = b
        L = newL
    return (np.array(L), np.array(E), np.array(src, dtype=np.int64), np.array(stay, dtype=bool), cs_arr)


def viterbi(log_post: np.ndarray, stats: DecoderStats, cfg: Optional[DecoderConfig] = None) -> np.ndarray:
    """Decode ``log_post`` (T x K log posteriors) to a length-T label path."""
    cfg = cfg or DecoderConfig()
    T, K = log_post.shape
    if T == 0:
        return np.zeros(0, dtype=np.int64)
    if not cfg.enabled:
        return np.argmax(log_post, axis=1).astype(np.int64)

    raw_prior = stats.train_prior if (stats.train_prior and len(stats.train_prior) == K) else stats.class_prior
    prior = np.maximum(np.asarray(raw_prior, dtype=np.float64), 0.005)
    prior = prior / prior.sum()
    emis = log_post.astype(np.float64) - cfg.prior_weight * np.log(prior)[None, :]
    present = np.asarray(stats.class_present if stats.class_present else [True] * K, dtype=bool)
    emis[:, ~present] = NEG
    emis = np.ascontiguousarray(emis)
    m, log_stay, log_exit, logA, log_start = _decoder_params(stats, cfg, K)

    core = _core if _core is not None else _core_fallback
    L, E, src, stay, cs = core(emis, m, log_stay, log_exit, logA, log_start)

    # Final state: an open tail, or a bout still inside its minimum length at the end.
    best, best_k, best_s = NEG, 0, -1
    for k in range(K):
        if L[k] > best:
            best, best_k, best_s = L[k], k, -1
        for j in range(min(int(m[k]) - 1, T)):
            s0 = T - 1 - j
            v = E[s0, k] + cs[T, k] - cs[s0, k]
            if v > best:
                best, best_k, best_s = v, k, s0

    path = np.empty(T, dtype=np.int64)
    t, k = T - 1, best_k
    if best_s >= 0:              # partial final bout
        path[best_s:] = k
        prev = src[best_s, k]
        t, k = best_s - 1, prev
    while t >= 0:
        if stay[t, k] and t > 0:
            path[t] = k
            t -= 1
            continue
        s0 = t - int(m[k]) + 1
        path[max(s0, 0):t + 1] = k
        if s0 <= 0:
            break
        k = int(src[s0, k])
        t = s0 - 1
    return path


def frame_labels_from_dense(dense: np.ndarray, hop: int) -> np.ndarray:
    """Label at the centre sample of each frame (frames of ``hop`` samples)."""
    n = len(dense) // hop
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    return dense[hop // 2: n * hop: hop][:n].astype(np.int64)


def frames_to_dense(frame_path: np.ndarray, hop: int, n_samples: int) -> np.ndarray:
    dense = np.repeat(frame_path.astype(np.int64), hop)
    if len(dense) < n_samples:
        fill = dense[-1] if len(dense) else IGNORE_LABEL
        dense = np.concatenate([dense, np.full(n_samples - len(dense), fill, dtype=np.int64)])
    return dense[:n_samples]
