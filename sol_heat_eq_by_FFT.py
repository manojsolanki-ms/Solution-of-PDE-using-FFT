
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import odeint
# this is the code for the solution of heat equation using the fast 
# fourier transformation 


# ------------------------------------------------
# 1. Physical parameters
# ------------------------------------------------
a = 1.0                  # Thermal diffusivity
L = 100                  # Length of domain
N = 1000                 # Number of grid points
dx = L / N

x = np.arange(-L/2, L/2, dx)

# ------------------------------------------------
# 2. Fourier wavenumbers
# ------------------------------------------------
kappa = 2 * np.pi * np.fft.fftfreq(N, d=dx)

# ------------------------------------------------
# 3. Initial condition
# ------------------------------------------------
u0 = np.zeros_like(x)

u0[int((L/2 - L/10)/dx):
   int((L/2 + L/10)/dx)] = 1.0

# Fourier transform of initial condition
u0hat = np.fft.fft(u0)

# Split complex Fourier coefficients into
# real and imaginary parts
u0hat_ri = np.concatenate((u0hat.real, u0hat.imag))

# ------------------------------------------------
# 4. Time discretization
# ------------------------------------------------
dt = 0.1
t = np.arange(0, 10 + dt, dt)

# ------------------------------------------------
# 5. Solve ODE in Fourier space
# ------------------------------------------------
def rhsHeat(uhat_ri, t, kappa, a):

    # Reconstruct complex Fourier coefficients
    uhat = uhat_ri[:N] + 1j * uhat_ri[N:]

    # Fourier-space heat equation
    d_uhat = -a * (kappa**2) * uhat

    # Split into real and imaginary parts
    d_uhat_ri = np.concatenate(
        (d_uhat.real, d_uhat.imag)
    )

    return d_uhat_ri.astype(np.float64)


# Integrate the system
uhat_ri = odeint(rhsHeat, u0hat_ri, t, args=(kappa, a))

# ------------------------------------------------
# 6. Reconstruct Fourier solution
# ------------------------------------------------
uhat = uhat_ri[:, :N] + 1j * uhat_ri[:, N:]

# ------------------------------------------------
# 7. Inverse FFT to obtain physical solution
# ------------------------------------------------
u = np.zeros_like(uhat.real)

for j in range(len(t)):
    u[j, :] = np.fft.ifft(uhat[j, :]).real

# ------------------------------------------------
# 8. Visualization
# ------------------------------------------------
plt.figure(figsize=(10, 5))

plt.plot(x, u[0, :], label='Initial condition')
plt.plot(x, u[25, :], label='t = 2.5')
plt.plot(x, u[50, :], label='t = 5.0')
plt.plot(x, u[75, :], label='t = 7.5')
plt.plot(x, u[-1, :], label='t = 10')

plt.xlabel('x')
plt.ylabel('u(x,t)')
plt.title('1D Heat Equation: Fourier Spectral Method')
plt.legend()
plt.grid()
plt.show()

# ------------------------------------------------
# 9. Space-time visualization
# ------------------------------------------------
X, T = np.meshgrid(x, t)

fig = plt.figure(figsize=(10, 6))
ax = fig.add_subplot(111, projection='3d')

ax.plot_surface(X, T, u, cmap='viridis')

ax.set_xlabel('x')
ax.set_ylabel('Time')
ax.set_zlabel('Temperature')
ax.set_title('Numerical Solution of 1D Heat Equation')

plt.show()
