import numpy as np
import matplotlib.pyplot as plt
from hh import run_simulation

dt = 0.05
T = 2000
steps = int(T/dt)

currents = np.linspace(0, 20, 100)
firing_rates = []
for I in currents:
    I_input = np.ones(steps) * I
    V, n, m, h = run_simulation(I_input, dt=dt)
    spikes = np.where((V[:-1] < 20) & (V[1:] >= 20))[0]
    rate = len(spikes) / (T/1000)
    firing_rates.append(rate)

plt.plot(currents, firing_rates)
plt.xlabel('DC current (nA)')
plt.ylabel('spike frequency (Hz)')
plt.title('f-I curve (Figure 2)')
plt.savefig('fi_curve.png')
plt.show()
