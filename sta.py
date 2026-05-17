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

# twist model (section 6 of paper)

# normalize STA
STA_norm = STA / np.linalg.norm(STA)

# project every spike snippet onto the STA
projections = snippets @ STA_norm

# sort and bin by projection (8 bins as in paper)
n_bins = 8
bin_edges = np.percentile(projections, np.linspace(0, 100, n_bins + 1))

# compute conditional average and subtract STA component
conditional_averages = []
for i in range(n_bins):
    if i < n_bins - 1:
        mask = (projections >= bin_edges[i]) & (projections < bin_edges[i+1])
    else:
        mask = (projections >= bin_edges[i]) & (projections <= bin_edges[i+1])

    bin_snippets = snippets[mask]

    if len(bin_snippets) < 10:  # skip if too few spikes in bin
        continue

    avg = np.mean(bin_snippets, axis=0)

    avg_orthogonal = avg - np.dot(avg, STA_norm) * STA_norm

    # normalize to unit length
    norm = np.linalg.norm(avg_orthogonal)
    if norm > 1e-10:
        avg_orthogonal /= norm

    conditional_averages.append(avg_orthogonal)

conditional_averages = np.array(conditional_averages)

# plot the family of orthogonal curves (Figure 17 in paper)
plt.figure()
for i, ca in enumerate(conditional_averages):
    plt.plot(time_axis, ca, alpha=0.7, label=f'bin {i+1}')
plt.xlabel('time relative to spike (ms)')
plt.ylabel('orthogonal component')
plt.title('Conditional averages orthogonal to STA (Figure 17)')
plt.legend(fontsize=7)
plt.savefig('conditional_averages.png')
plt.show()

# SVD to find independent directions the ribbon sweeps through
U, singular_values, Vt = np.linalg.svd(
    conditional_averages, full_matrices=False)

# plot singular values to see how many directions are significant
plt.figure()
plt.plot(singular_values, 'o')
plt.xlabel('rank')
plt.ylabel('singular value')
plt.title('SVD of conditional averages - embedding dimension of twist')
plt.savefig('svd_singular_values.png')
plt.show()

# plot the leading SVD directions (the actual directions the ribbon sweeps through)
plt.figure()
for i in range(min(4, len(singular_values))):
    plt.plot(time_axis, Vt[i], label=f'SVD direction {i+1}')
plt.xlabel('time relative to spike (ms)')
plt.ylabel('direction')
plt.title('Leading SVD directions of the twist')
plt.legend()
plt.savefig('svd_directions.png')
plt.show()

print(f"Singular values: {singular_values}")
print(f"Number of significant directions (embedding dimension): {
      np.sum(singular_values > singular_values[0] * 0.1)}")
