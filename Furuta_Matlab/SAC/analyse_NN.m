% addpath ../../rl_matlab_lib/
% %NN = read_matrices('M_furuta_swingup_1');
% NN=read_matrices('M_furuta50k_1');

TH_box = [pi 20];
th = linspace(-TH_box(1),TH_box(1),45);
th_t = linspace(-TH_box(2),TH_box(2),55);
[TH2,TH2_t] = meshgrid(th,th_t);
U = zeros(size(TH2));
Q1 = zeros(size(TH2));
Q2 = zeros(size(TH2));
th1_0=0;
v1_0=0;
x2obs = @(x) [sin(x(1));cos(x(1));x(2);sin(x(3));cos(x(3));x(4)];

mot_const = 0.1;
for i=1:size(TH2,1)
    for j=1:size(TH2,2)
        obs= x2obs([th1_0 v1_0 TH2(i,j) TH2_t(i,j)]);
        dlState = dlarray(single(obs), "CB");
        action = sampleAction(actor, obs, -.1, .1);       
        U(i,j) = action(1);
        %[Q1(i,j),Q2(i,j)] = calc_Q1Q2(obs,U(i,j),NN);
%        Q1(i,j) = calc_Q1Q2(obs,0,NN);
%        Q2(i,j) = calc_Q1Q2(obs,0,NN);
    end
end
figure(1)
clf
hold on
surf(th,th_t,U)%,'facecolor','r')
%%plot3(0,0,mot_const *calc_u_from_obs(x2obs([0 0 0 0]),NN),'ro')
grid on
return
th_ = linspace(-TH_box(1),TH_box(1),5)/8;
th_t_ = linspace(-TH_box(2),TH_box(2),5)/8
[TH2,TH2_t] = meshgrid(th_,th_t_);
u0 = mot_const * calc_u_from_obs(x2obs([0 0 0 0]),NN);
K=-mot_const*calc_gradient(NN,[0 0 0 0]);
surf(th_,th_t_,u0-K(3)*TH2-K(4)*TH2_t,'facecolor','r')
xlabel('Theta2')
ylabel('dTheta2/dt')
zlabel('M/ Nm')
view(30,30)
zlim([-.25 .25])
%% ----------------
u = linspace(-1,1,20);
%[TH2,Ui] = meshgrid(th,u);
[TH2,TH2_t] = meshgrid(th,th_t);
Q1 = zeros(size(TH2));
Q2 = zeros(size(TH2));
for i=1:size(TH2,1)
    for j=1:size(TH2,2)
        obs= x2obs([th1_0 v1_0 TH2(i,j) TH2_t(i,j)]);
        Q1(i,j) = calc_Q1Q2(obs,0,NN);
        Q2(i,j) = calc_Q1Q2(obs,0,NN);
    end
end
figure(2)
clf
surf(th,th_t,Q1)
colorbar

return
%% Untersuche Critic
th = linspace(-TH_box(1),TH_box(1),45);
u = linspace(-1,1,21);
[TH2,U] = meshgrid(th,u);
Q1 = zeros(size(TH2));
Q2 = zeros(size(TH2));
th1_0=0;
v1_0=0;
v2_0=1;

for i=1:size(TH2,1)
    for j=1:size(U,2)
        obs= x2obs([th1_0 v1_0 TH2(i,j) v2_0]);
        [Q1(i,j),Q2(i,j)] = calc_Q1Q2(obs,U(i,j),NN);
    end
end
figure(2)
clf
hold on
surf(th,u,Q1-Q2)
%surf(Q2,'FaceColor','r','FaceAlpha',.4)
view(30,30)

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
