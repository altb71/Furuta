Ord = 64;
learning_rate=3e-4;
buffer_size=100000;
batch_size=64;
gamma=0.99;
tau=0.005;
NET = init_net(Ord,6);
bc = 0;
co = 0;
nobs = 6;
nstates = 4;
x2obs = @(x) [sin(x(1));cos(x(1));x(2);sin(x(3));cos(x(3));x(4)];
batch = zeros(batch_size,nstates*2+2);
while true
    co = co+1;
    bc = bc+1;
    if bc==1
        x0 = init_states;
    end
    batch(bc,1:nstates) = x0';
    u = calc_u_from_obs(x2obs(x0),NET);
    r = calc_reward(x0,u,param);
    batch(bc,nstates+1) = u;
    batch(bc,nstates+2) = r;
    x1 = rk4(x0,u,param);
    batch(bc,nstates+3:end) = x1';
    if bc==batch_size
        ni = ceil(batch_size*rand(batch_size,1));
        R=0;
        Q1 =0;Q2=0;
        for k=1:batch_size
            [q1,q2]=calc_Q1Q2(x2obs(batch(ni(k),nstates+3:end)),batch(ni(k),nstates+1),NET);
            Q1=Q1+q1;
            Q2=Q2+q2;
            R = R+calc_reward(batch(ni(k),nstates+3:end),batch(ni(k),nstates+1),param);
        end
        bc = 0;        
    end
    if co>=buffer_size
        break
    end
end
