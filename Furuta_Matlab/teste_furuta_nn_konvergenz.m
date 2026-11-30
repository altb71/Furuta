addpath ../../rl_matlab_lib/
NN1 = read_matrices('M_furuta_swingup_1');
NN2 = read_matrices('M_furuta_3');
NN3=read_matrices('Matrizen_furuta_finetuned_2');% dynamischstes Sytem, langsamster Pol bei -2.2
NN4=read_matrices('Matrizen_furuta_swingup_2'); % ergibt instab System
%%
r_th1_t = [-15 15];
r_th2 = [-pi pi];
r_th2_t = [-15 15];
n=1;
rn_in_range = @(r) rand(n,1)*(r(2)-r(1))+r(1); 
theta1_0 = 0;
theta1_t_0 = rn_in_range(r_th1_t);
theta2_0 = rn_in_range(r_th2);
theta2_t_0 = rn_in_range(r_th2_t);
%%    
N = 80;
c = 0;
ST = zeros(N,3);
clf
hold on
typ = 3;
[TH1_t,TH2,TH2_t] = meshgrid(linspace(-15,15,3),linspace(-2*pi,pi,3),linspace(-15,15,3));
for k = 1:N
% for i=1:size(TH2,1)
%     for j=1:size(TH2,2)
%         for k=1:size(TH2,3)
            theta1_t_0 = rn_in_range(r_th1_t);
            theta2_0 = rn_in_range(r_th2);
            theta2_t_0 = rn_in_range(r_th2_t);
            % theta1_t_0 = TH1_t(i,j,k);
            % theta2_0 = TH2(i,j,k);
            % theta2_t_0 = TH2_t(i,j,k);
            
            sim('furuta_nn_sm.slx',3);
            orig=states;
            if states(end,3)>3*pi
                states(:,3)=states(:,3)-4*pi;
            elseif states(end,3)>pi
                states(:,3)=states(:,3)-2*pi;
            elseif states(end,3)<-pi
                states(:,3)=states(:,3)+2*pi;
            elseif states(end,3)<-3*pi
                states(:,3)=states(:,3)+4*pi;
            end
            switch typ
                case 2
                    plot(states(1,3),states(1,4),'ko')
                    plot(states(:,3),states(:,4),'r.-')
                case 3
                    plot3(states(1,3),states(1,4),states(1,2),'ko')
                    plot3(states(end,3),states(end,4),states(end,2),'kx')
                    plot3(states(:,3),states(:,4),states(:,2),'r.-')
            end
            st = states(end,:)'; % [theta1 om1 om2]
            if abs(st(3))<.1 && abs(st(4))<.5
                c = c+1;
            else
                states(end,:)
            end
    %     end
    % end
end
grid on
box on
xlabel('Th2')
ylabel('Th2_t')
if typ ==3
    view(30,30)
    zlabel('Th1_t')
end
%%

% Initialize VideoWriter object
v = VideoWriter('traj1.mp4', 'MPEG-4');
v.FrameRate = 20; % Set frames per second
open(v);
% Generate data and capture frames in a loop
for k = 4:4:360
    view(k,40)
    frame = getframe(gcf);
    writeVideo(v, frame);
end

% Close the writer object
close(v);


