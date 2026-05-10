import numpy as np
import matplotlib.pyplot as plt
from hh import run_simulation


dt = 0.05
tau = 0.2 / dt
sigma = 8.0
T_noise = 500000
steps_noise = int(T_noise / dt)

raw_noise = np.random.randn(steps_noise)
I_noise = np.zeros(steps_noise)
decay = np.exp(-1/tau)
for i in range(1, steps_noise):
    I_noise[i] = decay * I_noise[i-1] + raw_noise[i]
I_noise *= sigma

# run and detect spikes (+20 mV threshold)
V, n, m, h = run_simulation(I_noise, dt=dt)

spike_indices = np.where((V[:-1] < 20) & (V[1:] >= 20))[0]
print(f"Total spikes: {len(spike_indices)}")

# STA!!! (fig 7 in paper)
window = int(40 / dt)

snippets = []
for spike in spike_indices:
    if spike > window:
        snippet = I_noise[spike - window:spike]
        snippets.append(snippet)

snippets = np.array(snippets)

STA = np.mean(snippets, axis=0)


time_axis = np.arange(-window, 0) * dt
plt.figure()
plt.plot(time_axis, STA)
plt.xlabel('time relative to spike (ms)')
plt.ylabel('current (nA)')
plt.title('Spike Triggered Average')
plt.axhline(0, color='k', linestyle='--', linewidth=0.5)
plt.savefig('sta.png')
plt.show()

C_spike = np.cov(snippets.T)

n_random = len(snippets)
random_indices = np.random.randint(window, steps_noise, n_random)
random_snippets = np.array([I_noise[i - window:i] for i in random_indices])
C_prior = np.cov(random_snippets.T)

delta_C = C_spike - C_prior

eigenvalues, eigenvectors = np.linalg.eigh(delta_C)

idx = np.argsort(np.abs(eigenvalues))[::-1]
eigenvalues = eigenvalues[idx]
eigenvectors = eigenvectors[:, idx]

plt.figure()
plt.plot(time_axis, eigenvectors[:, 0], label='mode 1')
plt.plot(time_axis, eigenvectors[:, 1], label='mode 2')
plt.xlabel('time relative to spike (ms)')
plt.ylabel('eigenvector')
plt.title('Leading spike-associated covariance modes')
plt.legend()
plt.savefig('eigenvalues.png')
plt.show()


plt.figure()
plt.plot(np.abs(eigenvalues[:20]), 'o')
plt.xlabel('rank')
plt.ylabel('|eigenvalue|')
plt.title('Eigenvalue spectrum')
plt.savefig('modes.png')
plt.show()
