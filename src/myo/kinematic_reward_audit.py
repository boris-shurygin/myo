"""Independent finite-horizon reward/GAE accounting for diagnostic forks."""
import numpy as np


def finite_credit(rewards, values, gamma=.99, lam=.95):
    r, v = np.asarray(rewards, dtype=np.float64), np.asarray(values, dtype=np.float64)
    assert v.shape == (len(r)+1,)
    powers = (gamma*lam)**np.arange(len(r))
    delta = r+gamma*v[1:]-v[:-1]
    reward_term = float(powers@r)
    critic_term = float(-v[0]+gamma*(1-lam)*(powers[:-1]@v[1:-1])
                        +gamma*powers[-1]*v[-1])
    advantage = float(powers@delta)
    np.testing.assert_allclose(advantage, reward_term+critic_term, atol=1e-10)
    g = float(gamma**np.arange(len(r))@r)
    return dict(G=g, terminal_bootstrap=float(gamma**len(r)*v[-1]),
                A=advantage, reward_term=reward_term, critic_term=critic_term,
                V0=float(v[0]), VH=float(v[-1]))


def rollout_gae(rewards, values, starts, last_value, last_done, gamma=.99, lam=.95):
    r, v = np.asarray(rewards).ravel(), np.asarray(values).ravel()
    starts = np.asarray(starts).ravel()
    # Match the native buffer's float32 output, calculate recurrence independently.
    result = np.zeros_like(v)
    running = 0.
    for t in reversed(range(len(r))):
        live = 1-float(last_done if t == len(r)-1 else starts[t+1])
        nxt = float(last_value if t == len(r)-1 else v[t+1])
        delta = float(r[t])+gamma*live*nxt-float(v[t])
        running = delta+gamma*lam*live*running
        result[t] = running
    return result
