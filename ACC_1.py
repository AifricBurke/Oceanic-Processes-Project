"""
acc1_coarse: idealised Southern Ocean channel after Viebahn and Eden (2010), coarse resolution
pyOM2: for_config/acc1.f90, py_config/acc1.py

Zonally periodic channel with a meridional wall in the northern half,
wind stress and surface temperature restoring, TKE vertical mixing,
harmonic friction, isoneutral mixing and GM. The eddying version is acc1_hires.py.

run:    python acc1_coarse.py      (mpirun -np N python acc1_coarse.py with n_pes_x*n_pes_y = N)
"""
import os, sys
sys.path.insert(0, os.environ.get('PYOM3_ROOT', os.path.abspath('../..')))
import numpy as np
import pyOM3 as OM
from pyOM3.pe_realistic.snapshot import snap_nc4
from pyOM3.pe_realistic.tke import tke
from pyOM3.density import linear_eq_of_state_drhodT

filename = 'acc1_coarse_notopo.cdf'

hres   = 0.5           # horizontal resolution factor, 1 = 20 km
vres   = 1.0           # vertical resolution factor, 1 = 50 m

# number of grid points in each direction
nx, ny, nz = int(128*hres), int(128*hres), int(18*vres)
# spatial and temporal resolution (step size)
dx, dz, dt = 20e3/hres, 50./vres, 1*60*60
# domain dimensions
Lx, Ly     = nx*dx, ny*dx

# latitude of interest (used for Coriolis)
phi0       = -25./180.*np.pi

# Earth specific constants
omega  = 7.2921e-5  # Earth's rotation rate [rad/s]
radius = 6370e3     # Earth's radius [m]
rho_0  = 1024.      # reference density [kg/m³]
grav   = 9.81       # Earth gravity [m/s²]

# surface temperature relaxation timescale
t_rest     = 30*86400.  # 30 days in s

# simulation run length [s]
#runlen     = 5.5*365*86400.
runlen     = 1*24*60*60

# snapshot interval (how often to save data)
#snapint    = 3*86400.
snapint = 1*60*60

# domain decomposition
# Run with `mpirun -np N` and larger values for parallelism.
n_pes_x, n_pes_y = 1, 1

# parameter dictionary
par = dict(nx=nx, ny=ny, nz=nz, dxt=dx, dyt=dx, dzt=dz, dt=dt,
           coord_degree=False,  # True: grid metrics in degrees, False: in meters
           set_zero_at_surface=True,
           periodic_in_x=True, periodic_in_y=False, # periodic boundary conditions
           eq_of_state=1,   # linear eq of state
           implicit_free_surface=False, explicit_free_surface=False,    # rigid lid boundary condition
           epsilon=1e-6, max_iterations=5000,   # convergence criteria for the solver
           superbee_advection=True, # Superbee flux limiter (?)
           vmix_scheme='implicit', enable_tke=True, # implicit TKE-based mixing
           alpha_tke=30.,   # turbulence param of the scheme
           mxl_min=1e-8,    # minimum mixing length
           enable_bottom_friction=True, # linear bottom drag, slip condition
           r_bot=1e-5*vres, # drag coefficient [m/s]
           Ah=5e4,  # horizontal viscosity/diffusivity (?) [m²/s]
           enable_neutral_diffusion=True,   # isopycnal diffusion
           enable_skew_diffusion=True,      # Gent-McWilliams (GM) eddy advection
           K_iso_0=1000., K_gm_0=1000.,     # coefficients for isopycnal diffusion and GM eddy advection
           iso_dslope=0.005, iso_slopec=0.01,   # slope clipping bounds
           snapint=snapint)


class acc1_coarse(tke, snap_nc4):

    def set_coriolis(self):
        # sets Coriolis as beta-plane approx, need to change sign to get northern hemisphere
        f = 2*omega*np.sin(phi0) + 2*omega*np.cos(phi0)/radius*self.yt
        self.coriolis_t = OM.np.asarray(f[:, None] + 0*self.xt[None, :])

    # Define bottom topography
    def set_topography(self):
        X, Y = np.meshgrid(self.xt, self.yt)
        # Define bottom depth
        kbot = np.zeros((self.Ny, self.Nx))  # flat bottom (constant depth)
        #kbot[(Y > Ly/2) & ((X > 0.75*Lx) | (X < 0.25*Lx))] = 0
        self.kbot = OM.np.asarray(kbot)

    def set_initial_conditions(self):
        zeros = np.zeros((nz, ny, nx))
        super().set_initial_conditions(zeros, zeros, zeros, 35. + zeros, np.zeros((ny, nx)))
        # wind stress on U points and restoring temperature on T points
        ks = -self.halo - 1                     # surface level
        X, YU = np.meshgrid(self.xt, self.yu)
        X, YT = np.meshgrid(self.xt, self.yt)
        self.taux = OM.np.asarray(np.where(YT < Ly/2, 1e-4*np.sin(2*np.pi*YU/Ly), 0.)*self.maskU[ks])
        self.tauy = OM.np.zeros_like(self.taux)
        b_star = np.where(YT < Ly/2, -30e-3*YT/(Ly/2), -30e-3)
        b_star = np.where(YT > 0.75*Ly, -30e-3*(1 - (YT - 0.75*Ly)/(0.25*Ly)), b_star)
        self.T_star = OM.np.asarray(b_star*rho_0/grav/linear_eq_of_state_drhodT())

    def set_forcing(self, tau):
        ks = -self.halo - 1                     # surface level
        self.du = OM.add_to_array(self.du, (tau, ks), self.taux/self.dzt[ks])
        self.forc_temp_surface = (self.T_star - self.temp[ks])*self.dzt[ks]/t_rest*self.maskT[ks]
        self.dtemp = OM.add_to_array(self.dtemp, (tau, ks), self.forc_temp_surface/self.dzt[ks])


M = acc1_coarse(par, n_pes_x=n_pes_x, n_pes_y=n_pes_y)
M.set_coriolis()
M.set_topography()
M.prepare_for_run(snap_file_name=filename, show_each_time_step=False)
#M.prepare_for_run(snap_file_name='acc1_coarse.nc', show_each_time_step=False)
M.set_initial_conditions()
M.init_tke()
M.loop(int(runlen/dt))