for k=1:5
    eval(sprintf('NN%d = read_matrices(''M_furuta50k_%d'');',k,k));
end
%%
E=[];
for k=1:5
    %eval(sprintf('K%d=-calc_gradient(NN%d,[0 0 0 0]);',k,k));
    eval(sprintf('K=-calc_gradient(NN%d,[0 0 0 0]);',k));
    E=[E eig(sys.a-sys.b*K)];
end
%eval(sprintf('NN = NN%d;',1))
theta2_0=pi;
theta1_0=0;
theta2_t_0=0;
theta1_t_0=0;
%%
TH_box = [pi 20];
th = linspace(-TH_box(1),TH_box(1),45);
th_t = linspace(-TH_box(2),TH_box(2),55);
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
figure(1)
clf
hold on
surf(th,th_t,U)%,'facecolor','r')
plot3(0,0,calc_u_from_obs(x2obs([0 0 0 0]),NN),'ro')
grid on
th = linspace(-TH_box(1),TH_box(1),5)/5;
th_t = linspace(-TH_box(2),TH_box(2),5)/5;
[TH2,TH2_t] = meshgrid(th,th_t);
u0 = calc_u_from_obs(x2obs([0 0 0 0]),NN);
K=-calc_gradient(NN,[0 0 0 0]);
surf(th,th_t,u0-K(3)*TH2-K(4)*TH2_t,'facecolor','r')
view(30,30)
