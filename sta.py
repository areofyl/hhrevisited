import numpy as np
import matplotlib.pyplot as plt
from hh import run_simulation


dt = 0.05
tau = 0.2 / dt
sigma = 8.0
T_noise = 50000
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
