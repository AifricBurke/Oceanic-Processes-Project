#!/usr/bin/env python
# coding: utf-8

# In[3]:


# ============================================================
# 2D BAROTROPIC BETA-PLANE MODEL
# Investigating jet instability and Rossby-wave development
# ============================================================

import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# 1. MODEL PARAMETERS
# ============================================================

NX = 96
NY = 96

LX = 2 * np.pi
LY = 2 * np.pi

U0 = 1.0                 # Jet velocity
JET_WIDTH = 0.45         # Jet width
BETA = 0.5               # Beta effect
LINEAR_DAMPING = 0.01    # Linear damping
VISCOSITY = 0.0001       # Horizontal viscosity
PERTURBATION = 0.02      # Initial perturbation

DT = 0.005
FINAL_TIME = 20.0
SAVE_EVERY = 400

RANDOM_SEED = 4

# ============================================================
# 2. CREATE THE GRID
# ============================================================

dx = LX / NX
dy = LY / NY

x = np.arange(NX) * dx
y = np.arange(NY) * dy

X, Y = np.meshgrid(x, y)

kx = 2 * np.pi * np.fft.fftfreq(NX, d=dx)
ky = 2 * np.pi * np.fft.fftfreq(NY, d=dy)

KX, KY = np.meshgrid(kx, ky)

K2 = KX**2 + KY**2

# De-aliasing mask
mx = np.abs(np.fft.fftfreq(NX) * NX) <= NX / 3
my = np.abs(np.fft.fftfreq(NY) * NY) <= NY / 3

DEALIAS = my[:, None] & mx[None, :]

# ============================================================
# 3. FOURIER OPERATIONS
# ============================================================

def fft(field):
    return np.fft.fft2(field)


def ifft(field_hat):
    return np.fft.ifft2(field_hat).real


def derivatives(field):

    field_hat = fft(field)

    dfdx = ifft(1j * KX * field_hat)
    dfdy = ifft(1j * KY * field_hat)

    return dfdx, dfdy


def invert_vorticity(zeta):

    zeta_hat = fft(zeta)

    psi_hat = np.zeros_like(zeta_hat)

    nonzero = K2 > 0

    psi_hat[nonzero] = -zeta_hat[nonzero] / K2[nonzero]

    return ifft(psi_hat)


def laplacian(field):

    return ifft(-K2 * fft(field))


# ============================================================
# 4. INITIALISE THE ZONAL JET
# ============================================================

y0 = LY / 2

distance = (y - y0 + LY / 2) % LY - LY / 2

# Gaussian eastward jet
jet = U0 * np.exp(-(distance / JET_WIDTH)**2)

# Remove mean flow for periodic boundary conditions
jet -= np.mean(jet)

# Calculate initial streamfunction
jet_2d = np.repeat(jet[:, None], NX, axis=1)

jet_hat = fft(jet_2d)

psi_hat = np.zeros_like(jet_hat)

nonzero_ky = np.abs(KY) > 0

psi_hat[nonzero_ky] = (
    jet_hat[nonzero_ky] / (-1j * KY[nonzero_ky])
)

psi = ifft(psi_hat)

# ============================================================
# 5. ADD A SMALL PERTURBATION
# ============================================================

rng = np.random.default_rng(RANDOM_SEED)

noise = rng.standard_normal((NY, NX))

noise_hat = fft(noise)

noise_hat[~DEALIAS] = 0

noise = ifft(noise_hat)

noise /= np.max(np.abs(noise))

envelope = np.exp(
    -(distance[:, None] / (1.5 * JET_WIDTH))**2
)

psi += PERTURBATION * U0 * JET_WIDTH * envelope * noise

# Initial relative vorticity
zeta = laplacian(psi)

# Plot initial jet
plt.figure(figsize=(8, 4))
plt.plot(y, jet)
plt.xlabel("Meridional distance (y)")
plt.ylabel("Zonal velocity (u)")
plt.title("Initial eastward-flowing jet")
plt.grid()
plt.show()


# ============================================================
# 6. BAROTROPIC VORTICITY EQUATION
# ============================================================

def rhs(zeta_now):

    psi_now = invert_vorticity(zeta_now)

    psi_x, psi_y = derivatives(psi_now)

    zeta_x, zeta_y = derivatives(zeta_now)

    # Nonlinear advection
    jacobian = psi_x * zeta_y - psi_y * zeta_x

    # Beta effect
    beta_term = BETA * psi_x

    # De-alias nonlinear terms
    adv_hat = fft(jacobian + beta_term)

    adv_hat[~DEALIAS] = 0

    advection = ifft(adv_hat)

    # Complete vorticity tendency
    tendency = (
        -advection
        - LINEAR_DAMPING * zeta_now
        + VISCOSITY * laplacian(zeta_now)
    )

    return tendency


# ============================================================
# 7. FOURTH-ORDER RUNGE-KUTTA TIME INTEGRATION
# ============================================================

def rk4_step(zeta_now, dt):

    k1 = rhs(zeta_now)

    k2 = rhs(zeta_now + 0.5 * dt * k1)

    k3 = rhs(zeta_now + 0.5 * dt * k2)

    k4 = rhs(zeta_now + dt * k3)

    return zeta_now + (dt / 6) * (
        k1 + 2*k2 + 2*k3 + k4
    )


# ============================================================
# 8. DOMINANT ZONAL WAVENUMBER
# ============================================================

def dominant_zonal_wavenumber(zeta_now):

    spectrum = np.abs(
        np.fft.fft(zeta_now, axis=1)
    )**2

    power = spectrum.sum(axis=0)

    power[0] = 0

    positive_modes = power[:NX // 2]

    return int(np.argmax(positive_modes))


# ============================================================
# 9. RUN THE SIMULATION
# ============================================================

nsteps = int(FINAL_TIME / DT)

snapshots = []
times = []
dominant_modes = []

save_steps = set(
    range(0, nsteps + 1, SAVE_EVERY)
)

save_steps.add(nsteps)

print("Starting simulation...")
print("Grid:", NX, "x", NY)
print("Total time steps:", nsteps)

for step in range(nsteps + 1):

    if step in save_steps:

        psi_now = invert_vorticity(zeta)

        psi_x, psi_y = derivatives(psi_now)

        u_now = -psi_y
        v_now = psi_x

        snapshots.append((
            zeta.copy(),
            u_now.copy(),
            v_now.copy()
        ))

        times.append(step * DT)

        mode = dominant_zonal_wavenumber(zeta)

        dominant_modes.append(mode)

        print(
            f"Time = {step*DT:.2f} | "
            f"Max vorticity = {np.max(np.abs(zeta)):.4f} | "
            f"Dominant mode = {mode}"
        )

    if step < nsteps:

        zeta = rk4_step(zeta, DT)

print("Simulation completed!")


# ============================================================
# 10. PLOT RELATIVE VORTICITY EVOLUTION
# ============================================================

nplots = len(snapshots)

ncols = 3
nrows = int(np.ceil(nplots / ncols))

fig, axes = plt.subplots(
    nrows,
    ncols,
    figsize=(13, 4*nrows),
    constrained_layout=True,
    squeeze=False
)

axes = axes.ravel()

vmax = max(
    np.max(np.abs(snapshot[0]))
    for snapshot in snapshots
)

for i, (zeta_snap, u_snap, v_snap) in enumerate(snapshots):

    im = axes[i].pcolormesh(
        X,
        Y,
        zeta_snap,
        shading="auto",
        cmap="RdBu_r",
        vmin=-vmax,
        vmax=vmax
    )

    axes[i].set_title(
        f"Relative vorticity: t = {times[i]:.1f}"
    )

    axes[i].set_xlabel("x")
    axes[i].set_ylabel("y")
    axes[i].set_aspect("equal")

for ax in axes[nplots:]:
    ax.remove()

fig.colorbar(
    im,
    ax=axes[:nplots].tolist(),
    label="Relative vorticity"
)

plt.show()


# ============================================================
# 11. PLOT FINAL VELOCITY FIELD
# ============================================================

zeta_final, u_final, v_final = snapshots[-1]

plt.figure(figsize=(9, 7))

plt.pcolormesh(
    X,
    Y,
    zeta_final,
    shading="auto",
    cmap="RdBu_r"
)

skip = 6

plt.quiver(
    X[::skip, ::skip],
    Y[::skip, ::skip],
    u_final[::skip, ::skip],
    v_final[::skip, ::skip],
    color="black",
    scale=18
)

plt.colorbar(label="Relative vorticity")

plt.title("Final velocity field and relative vorticity")

plt.xlabel("x")
plt.ylabel("y")

plt.axis("equal")

plt.show()


# ============================================================
# 12. DOMINANT WAVENUMBER THROUGH TIME
# ============================================================

plt.figure(figsize=(8, 4))

plt.plot(
    times,
    dominant_modes,
    marker="o"
)

plt.xlabel("Time")
plt.ylabel("Dominant zonal wavenumber")

plt.title("Dominant zonal wavenumber evolution")

plt.grid()

plt.show()


# ============================================================
# 13. SUMMARY
# ============================================================

print("\nSIMULATION SUMMARY")
print("----------------------------")

print("Initial jet velocity:", U0)
print("Jet width:", JET_WIDTH)
print("Beta effect:", BETA)
print("Linear damping:", LINEAR_DAMPING)
print("Horizontal viscosity:", VISCOSITY)

print("Final dominant zonal mode:", dominant_modes[-1])

print("\nRemember: this is a Cartesian beta-plane mode,")
print("not yet a polar azimuthal wavenumber for Saturn.")


# In[4]:


import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# 1. MODEL PARAMETERS
# ============================================================

NX = 96
NY = 96

LX = 2 * np.pi
LY = 2 * np.pi

U0 = 1.0                  # Initial jet velocity
JET_WIDTH = 0.45          # Width of the jet
BETA = 0.5                # Beta effect
LINEAR_DAMPING = 0.01     # Linear damping
VISCOSITY = 0.0001        # Horizontal viscosity

PERTURBATION = 0.02       # Strength of six-wave disturbance

DT = 0.005
FINAL_TIME = 20.0
SAVE_EVERY = 400

# ============================================================
# 2. CREATE THE GRID
# ============================================================

x = np.linspace(0, LX, NX, endpoint=False)
y = np.linspace(0, LY, NY, endpoint=False)

dx = LX / NX
dy = LY / NY

X, Y = np.meshgrid(x, y)

# Fourier wavenumbers
kx = 2 * np.pi * np.fft.fftfreq(NX, d=dx)
ky = 2 * np.pi * np.fft.fftfreq(NY, d=dy)

KX, KY = np.meshgrid(kx, ky)

K2 = KX**2 + KY**2

# Avoid division by zero for the mean component
K2_safe = K2.copy()
K2_safe[0, 0] = 1.0

# ============================================================
# 3. DE-ALIASING FILTER
# ============================================================

kx_max = np.max(np.abs(kx))
ky_max = np.max(np.abs(ky))

dealias = (
    (np.abs(KX) <= (2/3) * kx_max) &
    (np.abs(KY) <= (2/3) * ky_max)
)

# ============================================================
# 4. CREATE THE INITIAL EASTWARD JET
# ============================================================

jet_centre = LY / 2

U = U0 * np.exp(
    -((Y - jet_centre) / JET_WIDTH)**2
)

# Remove the mean flow to allow a periodic velocity field
U = U - np.mean(U[0, :])

# Relative vorticity of the initial jet:
# zeta = -dU/dy

dUdy = (
    -2 * (Y - jet_centre) / JET_WIDTH**2
    * U0 * np.exp(-((Y - jet_centre) / JET_WIDTH)**2)
)

zeta_initial = -dUdy

# Convert initial vorticity into Fourier space
zeta_hat = np.fft.fft2(zeta_initial)

# Invert vorticity to obtain streamfunction
psi_hat = -zeta_hat / K2_safe
psi_hat[0, 0] = 0.0

psi_base = np.real(np.fft.ifft2(psi_hat))

# ============================================================
# 5. INTRODUCE THE SIX-WAVE PERTURBATION
# ============================================================

# Six complete waves across the periodic x direction
six_wave = (
    PERTURBATION
    * np.exp(
        -((Y - jet_centre) / (1.5 * JET_WIDTH))**2
    )
    * np.cos(6 * 2 * np.pi * X / LX)
)

# Add the six-wave disturbance to the jet
psi_initial = psi_base + six_wave

# Calculate initial relative vorticity from streamfunction
psi_initial_hat = np.fft.fft2(psi_initial)

zeta_hat = -K2 * psi_initial_hat
zeta_hat[0, 0] = 0.0

zeta = np.real(np.fft.ifft2(zeta_hat))

# ============================================================
# 6. BAROTROPIC VORTICITY EQUATION
# ============================================================

# Governing equation:
#
# d(zeta)/dt + u*d(zeta)/dx + v*d(zeta)/dy
#             + beta*d(psi)/dx
# = -r*zeta + nu*laplacian(zeta)
#
# where:
# zeta = laplacian(psi)
# u = -d(psi)/dy
# v =  d(psi)/dx

def calculate_tendency(zeta_hat):

    # Recover streamfunction
    psi_hat = -zeta_hat / K2_safe
    psi_hat[0, 0] = 0.0

    # Recover velocity
    u_hat = -1j * KY * psi_hat
    v_hat =  1j * KX * psi_hat

    u = np.real(np.fft.ifft2(u_hat))
    v = np.real(np.fft.ifft2(v_hat))

    # Vorticity gradients
    zeta_x = np.real(
        np.fft.ifft2(1j * KX * zeta_hat)
    )

    zeta_y = np.real(
        np.fft.ifft2(1j * KY * zeta_hat)
    )

    # Nonlinear advection
    advection = u * zeta_x + v * zeta_y

    # Beta effect
    beta_term = BETA * v

    # Fourier-space tendency
    tendency_hat = (
        -np.fft.fft2(advection)
        -np.fft.fft2(beta_term)
        -LINEAR_DAMPING * zeta_hat
        -VISCOSITY * K2 * zeta_hat
    )

    # Remove unresolved high-wavenumber modes
    tendency_hat *= dealias

    return tendency_hat


# ============================================================
# 7. RUN THE SIMULATION USING RK4
# ============================================================

number_of_steps = int(FINAL_TIME / DT)

zeta_snapshots = [zeta.copy()]
times = [0.0]

print("Starting six-wave simulation...")

for step in range(1, number_of_steps + 1):

    k1 = calculate_tendency(zeta_hat)

    k2 = calculate_tendency(
        zeta_hat + 0.5 * DT * k1
    )

    k3 = calculate_tendency(
        zeta_hat + 0.5 * DT * k2
    )

    k4 = calculate_tendency(
        zeta_hat + DT * k3
    )

    zeta_hat = zeta_hat + (DT / 6) * (
        k1 + 2*k2 + 2*k3 + k4
    )

    # Maintain zero mean vorticity
    zeta_hat[0, 0] = 0.0

    if step % SAVE_EVERY == 0:

        zeta_current = np.real(
            np.fft.ifft2(zeta_hat)
        )

        zeta_snapshots.append(zeta_current.copy())
        times.append(step * DT)

    if step % 1000 == 0:
        print(
            f"Time: {step * DT:.2f} / {FINAL_TIME:.2f}"
        )

print("Simulation completed!")


# ============================================================
# 8. PLOT THE INITIAL JET
# ============================================================

plt.figure(figsize=(9, 4))

plt.plot(y, U[:, 0], linewidth=2)

plt.xlabel("Y")
plt.ylabel("Eastward velocity")
plt.title("Initial eastward jet")

plt.grid()
plt.tight_layout()
plt.show()


# ============================================================
# 9. PLOT RELATIVE VORTICITY EVOLUTION
# ============================================================

fig, axes = plt.subplots(
    1, 5, figsize=(18, 4),
    constrained_layout=True
)

snapshot_indices = np.linspace(
    0, len(zeta_snapshots) - 1, 5, dtype=int
)

vmax = max(
    np.max(np.abs(zeta_snapshots[i]))
    for i in snapshot_indices
)

for ax, index in zip(axes, snapshot_indices):

    contour = ax.contourf(
        X, Y, zeta_snapshots[index],
        levels=25,
        cmap="RdBu_r",
        vmin=-vmax,
        vmax=vmax
    )

    ax.set_title(f"Time = {times[index]:.1f}")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")

fig.colorbar(
    contour, ax=axes,
    label="Relative vorticity"
)

fig.suptitle("Evolution of the six-wave perturbation")
plt.show()


# ============================================================
# 10. PLOT FINAL VELOCITY AND RELATIVE VORTICITY
# ============================================================

psi_hat_final = -zeta_hat / K2_safe
psi_hat_final[0, 0] = 0.0

u_final = np.real(
    np.fft.ifft2(-1j * KY * psi_hat_final)
)

v_final = np.real(
    np.fft.ifft2(1j * KX * psi_hat_final)
)

zeta_final = np.real(
    np.fft.ifft2(zeta_hat)
)

plt.figure(figsize=(10, 7))

contour = plt.contourf(
    X, Y, zeta_final,
    levels=30,
    cmap="RdBu_r"
)

plt.colorbar(
    contour,
    label="Relative vorticity"
)

plt.quiver(
    X[::4, ::4],
    Y[::4, ::4],
    u_final[::4, ::4],
    v_final[::4, ::4],
    color="black",
    scale=25
)

plt.xlabel("X")
plt.ylabel("Y")
plt.title("Final velocity field and relative vorticity")

plt.tight_layout()
plt.show()


# ============================================================
# 11. MEASURE THE STRENGTH OF MODE 6
# ============================================================

mode6_power = []

for snapshot in zeta_snapshots:

    spectrum = np.fft.fft(snapshot, axis=1)

    power = np.sum(
        np.abs(spectrum[:, 6])**2
    )

    mode6_power.append(power)


plt.figure(figsize=(9, 4))

plt.plot(
    times,
    mode6_power,
    marker="o",
    label="Mode 6"
)

plt.xlabel("Time")
plt.ylabel("Mode 6 spectral power")
plt.title("Evolution of the six-wave component")

plt.grid()
plt.legend()
plt.tight_layout()
plt.show()


# ============================================================
# 12. COMPARE THE FINAL FOURIER MODES
# ============================================================

final_spectrum = np.fft.fft(
    zeta_final,
    axis=1
)

mode_numbers = np.arange(1, 13)

mode_power = []

for mode in mode_numbers:

    power = np.sum(
        np.abs(final_spectrum[:, mode])**2
    )

    mode_power.append(power)

plt.figure(figsize=(9, 4))

plt.bar(mode_numbers, mode_power)

plt.xlabel("Zonal Fourier mode")
plt.ylabel("Spectral power")
plt.title("Final Fourier mode comparison")

plt.xticks(mode_numbers)
plt.grid(axis="y")
plt.tight_layout()
plt.show()


# ============================================================
# 13. SIMULATION SUMMARY
# ============================================================

dominant_mode = mode_numbers[
    np.argmax(mode_power)
]

print("\nSIMULATION SUMMARY")
print("----------------------------")

print("Initial jet velocity:", U0)
print("Jet width:", JET_WIDTH)
print("Beta effect:", BETA)
print("Linear damping:", LINEAR_DAMPING)
print("Horizontal viscosity:", VISCOSITY)

print("Imposed perturbation mode: 6")
print("Final dominant zonal mode:", dominant_mode)

print("Initial mode 6 power:", mode6_power[0])
print("Final mode 6 power:", mode6_power[-1])

print("\nSimulation duration:", FINAL_TIME)
print("Time step:", DT)

print("\nIMPORTANT:")
print("Mode 6 is imposed across a Cartesian periodic domain.")
print("It is not yet a true polar Saturn hexagon.")


# In[1]:


# Create a six-wave perturbation
sixfold_perturbation = (
    PERTURBATION
    * np.exp(-((Y - LY/2) / (1.5 * JET_WIDTH))**2)
    * np.cos(6 * 2 * np.pi * X / LX)
)

# Add the six-wave perturbation to the initial jet
psi += sixfold_perturbation

# Recalculate relative vorticity from the modified streamfunction
zeta = laplacian(psi)


# In[3]:


import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# 1. MODEL PARAMETERS
# ============================================================

N = 192
L = 12.0

U0 = 1.0                  # Peak azimuthal jet speed
R0 = 2.4                  # Radius of the annular jet
JET_WIDTH = 0.45          # Width of the annular jet

M = 6                     # Azimuthal wave number
PERTURBATION = 0.12       # Relative strength of imposed m=6 disturbance

BETA = 0.0                # Planetary vorticity gradient (baseline: zero)
DRAG = 0.005              # Linear damping
VISCOSITY = 0.0005        # Horizontal viscosity

DT = 0.001
FINAL_TIME = 12.0
SAVE_EVERY = 500

# ============================================================
# 2. CREATE CARTESIAN GRID
# ============================================================

dx = L / N

x = np.arange(N) * dx
y = np.arange(N) * dx

X, Y = np.meshgrid(x, y)

# Put the vortex in the centre of the domain
XC = L / 2
YC = L / 2

# Polar coordinates relative to the vortex centre
RX = X - XC
RY = Y - YC

R = np.sqrt(RX**2 + RY**2)
THETA = np.arctan2(RY, RX)

# ============================================================
# 3. FOURIER GRID
# ============================================================

k = 2 * np.pi * np.fft.fftfreq(N, d=dx)

KX, KY = np.meshgrid(k, k)

K2 = KX**2 + KY**2

K2_safe = K2.copy()
K2_safe[0, 0] = 1.0

# Two-thirds de-aliasing filter
kmax = np.max(np.abs(k))

dealias = (
    (np.abs(KX) <= 2*kmax/3) &
    (np.abs(KY) <= 2*kmax/3)
)

# ============================================================
# 4. CREATE AN AXISYMMETRIC ANNULAR JET
# ============================================================

# A Gaussian-ring streamfunction.
# Its radial derivative creates an azimuthal jet.

A = U0 * JET_WIDTH * np.sqrt(np.e / 2)

psi_ring = A * np.exp(
    -((R - R0) / JET_WIDTH)**2
)

# ============================================================
# 5. ADD AN AZIMUTHAL SIX-WAVE DISTURBANCE
# ============================================================

# Six complete waves around the central vortex.
# The disturbance is concentrated around the annular jet.

perturbation_envelope = np.exp(
    -((R - R0) / (1.5 * JET_WIDTH))**2
)

psi_perturbation = (
    PERTURBATION
    * U0
    * JET_WIDTH
    * perturbation_envelope
    * np.cos(M * THETA)
)

# Total initial streamfunction
psi_initial = psi_ring + psi_perturbation

# ============================================================
# 6. CALCULATE INITIAL RELATIVE VORTICITY
# ============================================================

# zeta = Laplacian(psi)

psi_hat = np.fft.fft2(psi_initial)

zeta_hat = -K2 * psi_hat

zeta_hat[0, 0] = 0.0
zeta_hat *= dealias

zeta_initial = np.real(
    np.fft.ifft2(zeta_hat)
)

# ============================================================
# 7. BAROTROPIC VORTICITY EQUATION
# ============================================================

# d(zeta)/dt + J(psi,zeta) + beta*d(psi)/dx
#     = -DRAG*zeta + VISCOSITY*Laplacian(zeta)
#
# zeta = Laplacian(psi)
# u = -d(psi)/dy
# v =  d(psi)/dx

def calculate_tendency(zeta_hat):

    # Recover streamfunction
    psi_hat = -zeta_hat / K2_safe
    psi_hat[0, 0] = 0.0

    # Velocity components
    u_hat = -1j * KY * psi_hat
    v_hat =  1j * KX * psi_hat

    u = np.real(np.fft.ifft2(u_hat))
    v = np.real(np.fft.ifft2(v_hat))

    # Vorticity gradients
    zeta_x = np.real(
        np.fft.ifft2(1j * KX * zeta_hat)
    )

    zeta_y = np.real(
        np.fft.ifft2(1j * KY * zeta_hat)
    )

    # Nonlinear advection
    advection = u * zeta_x + v * zeta_y

    # Beta effect
    beta_term = BETA * np.real(
        np.fft.ifft2(1j * KX * psi_hat)
    )

    # Complete tendency
    tendency = (
        -np.fft.fft2(advection)
        -np.fft.fft2(beta_term)
        -DRAG * zeta_hat
        -VISCOSITY * K2 * zeta_hat
    )

    tendency *= dealias

    return tendency


# ============================================================
# 8. RUN SIMULATION USING FOURTH-ORDER RUNGE-KUTTA
# ============================================================

number_of_steps = int(FINAL_TIME / DT)

zeta_snapshots = [zeta_initial.copy()]
times = [0.0]

print("Starting circular polar-vortex simulation...")
print("Imposed azimuthal mode:", M)

for step in range(1, number_of_steps + 1):

    k1 = calculate_tendency(zeta_hat)

    k2 = calculate_tendency(
        zeta_hat + 0.5 * DT * k1
    )

    k3 = calculate_tendency(
        zeta_hat + 0.5 * DT * k2
    )

    k4 = calculate_tendency(
        zeta_hat + DT * k3
    )

    zeta_hat = zeta_hat + (DT / 6) * (
        k1 + 2*k2 + 2*k3 + k4
    )

    zeta_hat[0, 0] = 0.0

    if not np.all(np.isfinite(zeta_hat)):
        raise FloatingPointError(
            "Simulation became unstable. Reduce DT or increase resolution."
        )

    if step % SAVE_EVERY == 0:

        current_zeta = np.real(
            np.fft.ifft2(zeta_hat)
        )

        zeta_snapshots.append(current_zeta.copy())
        times.append(step * DT)

    if step % 2000 == 0:
        print(
            f"Time: {step * DT:.2f} / {FINAL_TIME:.2f}"
        )

print("Simulation completed successfully!")

# ============================================================
# 9. PLOT INITIAL VORTEX AND JET
# ============================================================

psi_hat_initial = np.fft.fft2(psi_initial)

u_initial = np.real(
    np.fft.ifft2(-1j * KY * psi_hat_initial)
)

v_initial = np.real(
    np.fft.ifft2(1j * KX * psi_hat_initial)
)

fig, ax = plt.subplots(figsize=(7, 7))

contour = ax.contourf(
    X, Y, zeta_initial,
    levels=35,
    cmap="RdBu_r"
)

ax.quiver(
    X[::6, ::6], Y[::6, ::6],
    u_initial[::6, ::6],
    v_initial[::6, ::6],
    color="black",
    scale=25
)

ax.set_title("Initial polar vortex with m=6 disturbance")
ax.set_xlabel("X")
ax.set_ylabel("Y")
ax.set_aspect("equal")

fig.colorbar(
    contour, ax=ax,
    label="Relative vorticity"
)

plt.show()

# ============================================================
# 10. PLOT VORTICITY EVOLUTION
# ============================================================

indices = np.linspace(
    0, len(zeta_snapshots) - 1, 5,
    dtype=int
)

vmax = max(
    np.max(np.abs(zeta_snapshots[i]))
    for i in indices
)

fig, axes = plt.subplots(
    1, 5,
    figsize=(19, 4),
    constrained_layout=True
)

for ax, index in zip(axes, indices):

    contour = ax.contourf(
        X, Y,
        zeta_snapshots[index],
        levels=30,
        cmap="RdBu_r",
        vmin=-vmax,
        vmax=vmax
    )

    ax.set_title(f"Time = {times[index]:.1f}")
    ax.set_aspect("equal")
    ax.set_xlabel("X")

fig.colorbar(
    contour,
    ax=axes,
    label="Relative vorticity"
)

fig.suptitle("Evolution of the polar vortex")
plt.show()

# ============================================================
# 11. FINAL VELOCITY FIELD
# ============================================================

psi_hat_final = -zeta_hat / K2_safe
psi_hat_final[0, 0] = 0.0

u_final = np.real(
    np.fft.ifft2(-1j * KY * psi_hat_final)
)

v_final = np.real(
    np.fft.ifft2(1j * KX * psi_hat_final)
)

zeta_final = np.real(
    np.fft.ifft2(zeta_hat)
)

fig, ax = plt.subplots(figsize=(8, 8))

contour = ax.contourf(
    X, Y, zeta_final,
    levels=35,
    cmap="RdBu_r"
)

ax.quiver(
    X[::6, ::6], Y[::6, ::6],
    u_final[::6, ::6],
    v_final[::6, ::6],
    color="black",
    scale=25
)

ax.set_title("Final polar vortex and velocity field")
ax.set_xlabel("X")
ax.set_ylabel("Y")
ax.set_aspect("equal")

fig.colorbar(
    contour, ax=ax,
    label="Relative vorticity"
)

plt.show()

# ============================================================
# 12. MEASURE AZIMUTHAL WAVENUMBERS AROUND THE VORTEX
# ============================================================

# Sample vorticity along a circle at the jet radius.
# This gives a one-dimensional signal as a function of angle.

number_of_angles = 360

angles = np.linspace(
    0, 2*np.pi,
    number_of_angles,
    endpoint=False
)

sample_x = XC + R0 * np.cos(angles)
sample_y = YC + R0 * np.sin(angles)

ix = np.rint(sample_x / dx).astype(int) % N
iy = np.rint(sample_y / dx).astype(int) % N

def azimuthal_spectrum(field):

    ring_values = field[iy, ix]

    # Remove the azimuthal mean
    ring_values = ring_values - np.mean(ring_values)

    spectrum = np.fft.fft(ring_values)

    power = np.abs(spectrum / number_of_angles)**2

    return power


# Measure mode 6 through time
mode6_power = []

for snapshot in zeta_snapshots:

    power = azimuthal_spectrum(snapshot)

    mode6_power.append(power[M])


plt.figure(figsize=(9, 4))

plt.plot(
    times,
    mode6_power,
    marker="o",
    label="Azimuthal mode 6"
)

plt.xlabel("Time")
plt.ylabel("Mode 6 power")
plt.title("Evolution of the m=6 azimuthal component")
plt.grid()
plt.legend()
plt.tight_layout()
plt.show()

# ============================================================
# 13. COMPARE AZIMUTHAL MODES AT FINAL TIME
# ============================================================

final_power = azimuthal_spectrum(zeta_final)

modes = np.arange(1, 16)

plt.figure(figsize=(9, 4))

plt.bar(
    modes,
    final_power[modes]
)

plt.xlabel("Azimuthal wavenumber m")
plt.ylabel("Spectral power")
plt.title("Azimuthal spectrum of the final vortex")

plt.xticks(modes)
plt.grid(axis="y")
plt.tight_layout()
plt.show()

# ============================================================
# 14. PLOT VORTICITY AROUND THE VORTEX
# ============================================================

initial_ring = zeta_initial[iy, ix]
final_ring = zeta_final[iy, ix]

plt.figure(figsize=(9, 4))

plt.plot(
    np.degrees(angles),
    initial_ring,
    label="Initial"
)

plt.plot(
    np.degrees(angles),
    final_ring,
    label="Final"
)

plt.xlabel("Azimuthal angle (degrees)")
plt.ylabel("Relative vorticity")
plt.title("Vorticity around the annular jet")

plt.grid()
plt.legend()
plt.tight_layout()
plt.show()

# ============================================================
# 15. SIMULATION SUMMARY
# ============================================================

dominant_mode = modes[
    np.argmax(final_power[modes])
]

print("\nPOLAR VORTEX SIMULATION SUMMARY")
print("--------------------------------")

print("Initial jet speed:", U0)
print("Jet radius:", R0)
print("Jet width:", JET_WIDTH)
print("Imposed azimuthal mode:", M)
print("Beta effect:", BETA)
print("Linear damping:", DRAG)
print("Horizontal viscosity:", VISCOSITY)

print("Final dominant azimuthal mode:", dominant_mode)

print("Initial m=6 power:", mode6_power[0])
print("Final m=6 power:", mode6_power[-1])

print("Simulation duration:", FINAL_TIME)
print("Time step:", DT)

print("\nNote: m=6 is imposed initially.")
print("A dominant final m=6 does not by itself prove")
print("that the system naturally selects a hexagonal pattern.")


# In[ ]:




