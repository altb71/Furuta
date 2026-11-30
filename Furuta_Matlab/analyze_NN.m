addpath ../../rl_matlab_lib/
%NN = read_matrices('Matrizen_CP1_50k');
%NN = read_matrices('M_furuta_swingup');
%NN = read_matrices('M_furuta_3');
%NN=read_matrices('Matrizen_furuta_finetuned_2');
for k=1:4
eval(sprintf('NN=NN%d;',k));
TH_box = [pi 20];
I = 80;J=I;
th = linspace(-TH_box(1),TH_box(1),I);
th_t = linspace(-TH_box(2),TH_box(2),J);
[TH2,TH2_t] = meshgrid(th,th_t);
U = zeros(size(TH2));
th1_0=0;
v1_0=0;
x2obs = @(x) [sin(x(1));cos(x(1));x(2);sin(x(3));cos(x(3));x(4)];

for i=1:size(TH2,1)
    for j=1:size(TH2,2)
        obs= x2obs([th1_0 v1_0 TH2(i,j) TH2_t(i,j)]);
        U(i,j) = calc_u_from_obs(obs,NN);
    end
end
figure(5)
subplot(2,2,k)
cla
hold on
surf(th,th_t,U)%,'facecolor','r')
plot3(0,0,calc_u_from_obs(x2obs([0 0 0 0]),NN),'ro')
grid on
zlim([-.15 .15])
xlabel('\Theta_2')
ylabel('d\Theta_2')
zlabel('M / Nm')
view(50,65)
end
return
th = linspace(-TH_box(1),TH_box(1),5)/20;
th_t = linspace(-TH_box(2),TH_box(2),5)/20;
[TH2,TH2_t] = meshgrid(th,th_t);
u0 = calc_u_from_obs(x2obs([0 0 0 0]),NN);
K=-calc_gradient(NN,[0 0 0 0]);
surf(th,th_t,u0-K(3)*TH2-K(4)*TH2_t,'facecolor','r')
zlim([-.15 .15])
view(50,65)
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
