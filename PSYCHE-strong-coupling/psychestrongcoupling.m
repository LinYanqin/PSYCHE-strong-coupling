close all;
clear;
clc;

% Magnetic induction
sys.magnet=11.7;

% Spin system
sys.isotopes={'1H','1H','1H','1H'};

% Interactions
sca1=round(7.5+0.2*rand(),2);
% inter.zeeman.scalar={sca1 7.4};%7.15-7.4
% inter.zeeman.scalar={7.6 7.4};%7.15-7.4
% inter.zeeman.scalar={8 8 7.95 7.9}-5.0;%7.15-7.4

% inter.coupling.scalar{1,2}=3 + (15 - 3) * rand(); %2-15
inter.zeeman.scalar={8 8 7.95 7.95}-5.0;
inter.coupling.scalar{1,2}=15; %2-15
inter.coupling.scalar{3,4}=15; 
inter.coupling.scalar{1,3}=7.0; 
inter.coupling.scalar{1,4}=7.0; 
inter.coupling.scalar{2,3}=7.0; 
inter.coupling.scalar{2,4}=7.0; 
inter.coupling.scalar{4,4}=0;

% Basis set
bas.formalism='sphten-liouv';
bas.approximation='IK-2';
bas.connectivity='scalar_couplings';
bas.space_level=1;

% % Algorithmic options
% sys.disable={'pt','colorbar'};
% sys.enable={'gpu'};

% Spinach housekeeping
spin_system=create(sys,inter);
spin_system=basis(spin_system,bas);

% Sequence parameters
parameters.offset=0;
parameters.sweep=[128 4096]; % Hz
parameters.npoints=[32 4096];
parameters.zerofill=[128 4096];
parameters.spins={'1H'};
parameters.axis_units='Hz';
parameters.g_amp=0.015;  % T/m

% Saltire chirp parameters
parameters.beta=10;             % flip angle of the saltire chirp (degrees)
parameters.duration=0.015;      % pulse width of saltire chirp (s)
parameters.del=0;               % diffusion delay (s)
parameters.bandwidth=10000;     % sweep width of saltire chirp (Hz)
parameters.pulsenpoints=1000;   % number of points in the saltire chirp
parameters.smfactor=20;         % smoothing factor
parameters.chirptype='smoothed'; 

% Coherent evolution timesteps
parameters.timestep1=1/parameters.sweep(1);
parameters.timestep2=1/parameters.sweep(2);
parameters.delta=parameters.timestep1/4;

% Sample parameters
parameters.dims=0.015;  % m
parameters.npts=10;
parameters.deriv={'period',7};

% Diffusion and flow
parameters.diff=0;       % m^2/s
parameters.u=zeros(parameters.npts,1);

% Initial and detection state phantoms
parameters.rho0_ph={ones(parameters.npts,1)};
parameters.rho0_st={state(spin_system,'Lz','1H','cheap')};
parameters.coil_ph={ones(parameters.npts,1)};
parameters.coil_st={state(spin_system,'L+','1H','cheap')};

% Relaxation phantom
parameters.rlx_ph={};
parameters.rlx_op={};

% Simulation
fid=imaging(spin_system,@psyche,parameters);

% Reconstructing the pure shift FID
np_chunk=parameters.sweep(2)/parameters.sweep(1);
fidps=fid(1:np_chunk,:); fidps=fidps(:);

% Apodization
fidps=apodization(fidps,'gaussian-1d',5);

% Fourier transform
spectrum_ps=fft(fidps,parameters.zerofill(2));

% 实部和虚部互换
spectrum_ps_swapped = 1i * real(spectrum_ps) + imag(spectrum_ps);

% 清除不再使用的变量
clear fid fidps spectrum_2d spectrum_ps

figure(); 

% Plotting: 1D projection
% parameters.sweep=parameters.sweep(2);
% parameters.zerofill=parameters.zerofill(2);
% plot_1d(spin_system,imag(spectrum_ps),parameters);
% save('spectrum_ps.mat', 'spectrum_ps');
spectrum_ps_swapped=50*spectrum_ps_swapped';
x_points_1d = 1:length(spectrum_ps_swapped);
plot(x_points_1d, real(spectrum_ps_swapped));
% save('spectrum_ps.mat', 'spectrum_ps_swapped');

