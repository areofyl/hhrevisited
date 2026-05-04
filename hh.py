import numpy as np


# hh model consts

C = 1.0  # membrane capacitance (uF/cm^2)
g_K = 36.0  # max potassium conductance (mS/cm^2)
g_Na = 120.0  # max sodium conductance (mS/cm^2)
g_l = 0.3  # leak conductance (mS/cm^2)
V_K = -12.0  # potassium reversal potential (mV)
V_Na = 115.0  # sodium reversal potential (mV)
V_l = 10.613  # leak reversal potential (mV)

# voltage-dependent rate fns for vars


def alpha_n(V):
    if abs(V - 10) < 1e-7:
        return 0.1
    return (0.01*(10-V)) / (np.exp((10-V)/10) - 1)


def beta_n(V):
    return 0.125 * np.exp(-V/80)


def alpha_m(V):
    if abs(V - 25) < 1e-7:
        return 1.0
    return (0.1*(25-V)) / (np.exp((25-V)/10) - 1)


def beta_m(V):
    return 4 * np.exp(-V/18)


def alpha_h(V):
    return 0.07 * np.exp(-V/20)


def beta_h(V):
    return 1 / (np.exp((30-V)/10) + 1)

# hh derivatives (eq 4.1 & 4.2 from Aguera y Arcas et al. 2003)


def derivatives(V, n, m, h, I):
    dV = (I - g_K*n**4*(V-V_K) - g_Na*m**3*h*(V-V_Na) - g_l*(V-V_l)) / C
    dn = alpha_n(V)*(1-n) - beta_n(V)*n
    dm = alpha_m(V)*(1-m) - beta_m(V)*m
    dh = alpha_h(V)*(1-h) - beta_h(V)*h
    return dV, dn, dm, dh

# 4th order Runge-Kutta integrator (dt = 0.05ms as in the paper)


def rk4_step(V, n, m, h, I, dt):
    k1 = derivatives(V, n, m, h, I)
    k2 = derivatives(V + dt/2*k1[0], n + dt/2*k1[1],
                     m + dt/2*k1[2], h + dt/2*k1[3], I)
    k3 = derivatives(V + dt/2*k2[0], n + dt/2*k2[1],
                     m + dt/2*k2[2], h + dt/2*k2[3], I)
    k4 = derivatives(V + dt*k3[0],   n + dt*k3[1],
                     m + dt*k3[2],   h + dt*k3[3],   I)
    V_new = V + dt/6 * (k1[0] + 2*k2[0] + 2*k3[0] + k4[0])
    n_new = n + dt/6 * (k1[1] + 2*k2[1] + 2*k3[1] + k4[1])
    m_new = m + dt/6 * (k1[2] + 2*k2[2] + 2*k3[2] + k4[2])
    h_new = h + dt/6 * (k1[3] + 2*k2[3] + 2*k3[3] + k4[3])
    # clip to prevent numerical instability from large noise
    V_new = np.clip(V_new, -100, 200)
    n_new = np.clip(n_new, 0, 1)
    m_new = np.clip(m_new, 0, 1)
    h_new = np.clip(h_new, 0, 1)

    return V_new, n_new, m_new, h_new


def run_simulation(I_input, dt=0.05, V0=0, n0=0.3, m0=0.05, h0=0.6):
    T = len(I_input)
    V = np.zeros(T)
    n = np.zeros(T)
    m = np.zeros(T)
    h = np.zeros(T)
    V[0], n[0], m[0], h[0] = V0, n0, m0, h0
    for t in range(T-1):
        V[t+1], n[t+1], m[t+1], h[t +
                                  1] = rk4_step(V[t], n[t], m[t], h[t], I_input[t], dt)
    return V, n, m, h
