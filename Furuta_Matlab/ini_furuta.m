%clc, clear variables
%% Parameters

% Sampling time
Ts = 0.002; % sec

% Max. current
i_max = 0.5; % A

% Enable- and Disable Angle in rad
phi2_enable  = 30 * pi/180;
phi2_disable = 10 * pi/180;

% Differentiating Filter
s = zpk('s');
Tf = 1 / (2*pi*100);
G_diff = c2d(s / (Tf*s + 1), Ts, 'tustin');

% Physical parameters
param = get_parameter();


%% State Space Controller

% Pendulum down
theta2_0 = 0.1;      % initial condition of pendulum
theta2_offset = 0; % offset
% Q = diag([1 10 0.001 0.001]);
% r = 0.5 * 1;
D = 0.7;
P_des = [ 6 * exp(1i*(pi + acos(D))); ...
         50 * exp(1i*(pi + acos(D)))];
P_des = [P_des; conj(P_des)];

% Pendulum up
theta2_0 = 0;      % initial condition of pendulum
theta2_offset = pi; % offset
% Q = diag([1 10 0.001 0.001]);
% r = 0.5 * 10;
D = 0.8;
P_des = [ 6 * exp(1i*(pi + acos(D))); ...
         28 * exp(1i*(pi + acos(D)))];
P_des = [P_des; conj(P_des)];

% Linearise Simulink model
[A, B, C, D] = linmod('furuta_sim');
sys = minreal( ss(A, B, C, D) );
sys = ss2ss(sys, sys.C);
