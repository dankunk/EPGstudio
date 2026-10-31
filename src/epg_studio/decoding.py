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
    durs: Dict[int, List[float]] = {k: [] for k in range(K)}
    counts = np.zeros(K)
    for lab in frame_labels:
        valid = lab[lab >= 0]
        counts += np.bincount(valid, minlength=K)[:K]
        seq = [r for r in runs(lab) if r[0] >= 0]
        if not seq:
            continue
        start[seq[0][0]] += 1
        for i, (k, s, e) in enumerate(seq):
            # bouts touching an unlabeled gap or the edge are censored; still informative for min
            durs[k].append((e - s) * frame_sec)
            if i + 1 < len(seq):
                nk, ns, _ = seq[i + 1]
                if ns == e and nk != k:
                    trans[k, nk] += 1
    default_min = {0: 2.0, 1: 2.0, 2: 5.0, 3: 10.0, 4: 5.0, 5: 5.0, 6: 1.0}
    default_mean = {0: 120.0, 1: 60.0, 2: 90.0, 3: 900.0, 4: 300.0, 5: 300.0, 6: 6.0}
    min_dur, mean_dur = [], []
    for k in range(K):
        if len(durs[k]) >= 3:
            min_dur.append(float(np.percentile(durs[k], min_dur_percentile)))
            mean_dur.append(float(np.mean(durs[k])))
        else:
            min_dur.append(default_min[k]); mean_dur.append(default_mean[k])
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


def viterbi(log_post: np.ndarray, stats: DecoderStats, cfg: Optional[DecoderConfig] = None) -> np.ndarray:
    """Decode ``log_post`` (T x K log posteriors) to a length-T label path."""
    cfg = cfg or DecoderConfig()
    T, K = log_post.shape
    if T == 0:
        return np.zeros(0, dtype=np.int64)
    if not cfg.enabled:
        return np.argmax(log_post, axis=1).astype(np.int64)

    prior = np.maximum(np.asarray(stats.class_prior, dtype=np.float64), 0.005)
    prior = prior / prior.sum()
    emis = log_post.astype(np.float64) - cfg.prior_weight * np.log(prior)[None, :]
    present = np.asarray(stats.class_present if stats.class_present else [True] * K, dtype=bool)
    emis[:, ~present] = NEG

    fs = stats.frame_sec
    m = np.array([int(np.clip(round(stats.min_dur_sec[k] * cfg.duration_scale / fs), 1, cfg.max_min_frames))
                  for k in range(K)])
    mean_frames = np.array([max(stats.mean_dur_sec[k] / fs, m[k] + 1.0) for k in range(K)])
    tail = np.maximum(mean_frames - m + 1.0, 1.5)
    p_stay = 1.0 - 1.0 / tail
    log_stay = np.log(p_stay)
    log_exit = np.log(1.0 - p_stay) - cfg.switch_penalty
    logA = _transition_matrix(stats, cfg)
    start = np.asarray(stats.start_counts, dtype=np.float64) + 0.2
    start[0] += 1.0
    log_start = np.log(start / start.sum())

    off = np.concatenate([[0], np.cumsum(m)[:-1]])
    first = off
    last = off + m - 1
    S = int(m.sum())
    state_cls = np.repeat(np.arange(K), m)
    internal = np.array([s for k in range(K) for s in range(off[k] + 1, off[k] + m[k] - 1)], dtype=np.int64)
    multi = m > 1
    single = ~multi

    score = np.full(S, NEG)
    score[first] = log_start + emis[0]
    from_cls = np.zeros((T, K), dtype=np.int8)     # entry source class, -1 = stayed (m==1)
    last_self = np.zeros((T, K), dtype=bool)       # last state: looped (True) or advanced

    for t in range(1, T):
        prev = score
        new = np.full(S, NEG)
        if internal.size:
            new[internal] = prev[internal - 1]
        exit_sc = prev[last] + log_exit                      # (K,)
        cand = exit_sc[:, None] + logA                       # (K_from, K_to)
        src = np.argmax(cand, axis=0)
        entry = cand[src, np.arange(K)]
        # classes with chains: entry to first, last from loop or chain
        stay_sc = prev[last] + log_stay
        adv_sc = np.where(multi, prev[np.maximum(last - 1, 0)], NEG)
        loop = stay_sc >= adv_sc
        new_last = np.where(loop, stay_sc, adv_sc)
        last_self[t] = loop
        fc = src.astype(np.int8)
        # single-state classes: first == last, choose between entry and loop
        if single.any():
            stay_single = stay_sc
            better_stay = single & (stay_single >= entry)
            entry = np.where(better_stay, stay_single, entry)
            fc = np.where(better_stay, -1, fc).astype(np.int8)
        from_cls[t] = fc
        new[last[multi]] = new_last[multi]
        new[first[multi]] = entry[multi]
        new[first[single]] = entry[single]
        new += emis[t, state_cls]
        # renormalise to avoid drift
        score = new - new.max()

    # backtrace
    path = np.empty(T, dtype=np.int64)
    s = int(np.argmax(score))
    for t in range(T - 1, -1, -1):
        k = state_cls[s]
        path[t] = k
        if t == 0:
            break
        if m[k] == 1:
            src = from_cls[t, k]
            s = last[k] if src < 0 else last[int(src)]
        elif s == first[k]:
            s = last[int(from_cls[t, k])]
        elif s == last[k]:
            s = s if last_self[t, k] else s - 1
        else:
            s = s - 1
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
