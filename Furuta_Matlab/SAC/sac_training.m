%% ============================================================
% SAC Training für dein Environment
%
% Environment:
%
% x1 = rk4(x0, action, param);
% r  = calc_reward(x0, action, param);
% x0 = init_states();
%
% =============================================================

clear;
clc;
close all;

addpath ../../../rl_matlab_lib/
addpath ../
% ============================================================
% 1. Environment / Parameter
% ============================================================

param = get_parameter;                 % <-- deine Parameter einsetzen

x0 = init_states();

obsDim  = length(x0) +2;
actionDim = 1;               % <-- ANPASSEN!
x2obs = @(x) [sin(x(1));cos(x(1));x(2);sin(x(3));cos(x(3));x(4)];


%% ============================================================
% 2. Action Bounds
% ============================================================
%
% SAC verwendet intern:
%
% u --> tanh(u) --> [-1,1]
%
% und skaliert anschließend auf diese Grenzen.
%
% Beispiel:
%
% actionLow  = [-1; -1];
% actionHigh = [ 1;  1];
%
% HIER deine tatsächlichen Grenzen einsetzen.

actionLow  = -.05;       % <-- ANPASSEN
actionHigh =  .05;       % <-- ANPASSEN


%% ============================================================
% 3. SAC Hyperparameter
% ============================================================

gamma = 0.995;

% Entropie-Koeffizient
alpha = 0.2;

% Lernraten
actorLearningRate  = 1e-4;
criticLearningRate = 1e-4;

% Target-Netz
tau = 0.005;

% Netzwerkgröße
hiddenUnits = 2*256;

% Replay Buffer
bufferSize = 1e5;
batchSize  = 256;

% Anzahl Episoden
numEpisodes = 1000;

% Maximale Anzahl Zeitschritte
maxStepsPerEpisode = 500;

% Warmup
warmupSteps = 20000;


%% ============================================================
% 4. Netzwerke erzeugen
% ============================================================

actor = createActor( ...
    obsDim, ...
    actionDim, ...
    hiddenUnits);


critic1 = createCritic( ...
    obsDim, ...
    actionDim, ...
    hiddenUnits);


critic2 = createCritic( ...
    obsDim, ...
    actionDim, ...
    hiddenUnits);


% Target Critics zunächst identisch
criticTarget1 = critic1;
criticTarget2 = critic2;


%% ============================================================
% 5. Adam Zustände
% ============================================================

actorAvgGradient = [];
actorAvgSqGradient = [];

critic1AvgGradient = [];
critic1AvgSqGradient = [];

critic2AvgGradient = [];
critic2AvgSqGradient = [];


%% ============================================================
% 6. Replay Buffer
% ============================================================

replay.state = zeros( ...
    obsDim, bufferSize, 'single');

replay.action = zeros( ...
    actionDim, bufferSize, 'single');

replay.reward = zeros( ...
    1, bufferSize, 'single');

replay.nextState = zeros( ...
    obsDim, bufferSize, 'single');

replay.done = zeros( ...
    1, bufferSize, 'single');


bufferIndex = 1;
bufferCount = 0;


%% ============================================================
% 7. Logging
% ============================================================

episodeRewardHistory = zeros( ...
    numEpisodes,1);

criticLossHistory = zeros( ...
    numEpisodes,1);

actorLossHistory = zeros( ...
    numEpisodes,1);

globalStep = 0;


%% ============================================================
% 8. TRAINING
% ============================================================

for episode = 1:numEpisodes

    %% --------------------------------------------------------
    % Reset
    % ---------------------------------------------------------

    x0 = init_states();
    obs0 = x2obs(x0);
    episodeReward = 0;

    criticLossSum = 0;
    actorLossSum  = 0;
    updateCount   = 0;


    %% --------------------------------------------------------
    % Episode
    % ---------------------------------------------------------

    for step = 1:maxStepsPerEpisode

        globalStep = globalStep + 1;


        %% ====================================================
        % 1. Aktion auswählen
        % ====================================================

        if globalStep <= warmupSteps

            % Zufällige Exploration
            action = actionLow ...
                + rand(actionDim,1) ...
                .* (actionHigh-actionLow);

        else

            % Actor
            action = sampleAction( ...
                actor, ...
                obs0, ...
                actionLow, ...
                actionHigh);

        end


        %% ====================================================
        % 2. Environment Step
        % ====================================================

        % Zustand weiterentwickeln
        x1 = rk4(x0, action, param);
        obs1 = x2obs(x1);

        % Reward
        %
        % Falls dein Reward x1 benötigt:
        %
        % r = calc_reward(x1, action, param);

        r = calc_reward( ...
            x1, action, param);


        %% ====================================================
        % 3. Episode beendet?
        % ====================================================

        done = isDone(x1);


        %% ====================================================
        % 4. Replay Buffer
        % ====================================================

        replay.state(:,bufferIndex) = ...
            single(obs0);

        replay.action(:,bufferIndex) = ...
            single(action);

        replay.reward(:,bufferIndex) = ...
            single(r);

        replay.nextState(:,bufferIndex) = ...
            single(obs1);

        replay.done(:,bufferIndex) = ...
            single(done);


        bufferIndex = bufferIndex + 1;

        if bufferIndex > bufferSize
            bufferIndex = 1;
        end

        bufferCount = ...
            min(bufferCount+1, bufferSize);


        %% ====================================================
        % 5. Reward Logging
        % ====================================================

        episodeReward = ...
            episodeReward + r;


        %% ====================================================
        % 6. SAC Update
        % ====================================================

        if bufferCount >= batchSize

            %% ------------------------------------------------
            % Mini-Batch
            % -------------------------------------------------

            indices = randi( ...
                bufferCount, ...
                [1 batchSize]);


            states = ...
                replay.state(:,indices);

            actions = ...
                replay.action(:,indices);

            rewards = ...
                replay.reward(:,indices);

            nextStates = ...
                replay.nextState(:,indices);

            dones = ...
                replay.done(:,indices);


            %% =================================================
            % CRITIC UPDATE
            % =================================================

            [critic1Gradients, ...
             critic2Gradients, ...
             loss1, ...
             loss2] = dlfeval( ...
                @criticGradients, ...
                critic1, ...
                critic2, ...
                criticTarget1, ...
                criticTarget2, ...
                actor, ...
                nextStates, ...
                states, ...
                actions, ...
                rewards, ...
                dones, ...
                gamma, ...
                alpha, ...
                actionLow, ...
                actionHigh);


            %% -------------------------------------------------
            % Critic 1 Adam
            % -------------------------------------------------

            [critic1, ...
             critic1AvgGradient, ...
             critic1AvgSqGradient] = adamupdate( ...
                critic1, ...
                critic1Gradients, ...
                critic1AvgGradient, ...
                critic1AvgSqGradient, ...
                globalStep, ...
                criticLearningRate);


            %% -------------------------------------------------
            % Critic 2 Adam
            % -------------------------------------------------

            [critic2, ...
             critic2AvgGradient, ...
             critic2AvgSqGradient] = adamupdate( ...
                critic2, ...
                critic2Gradients, ...
                critic2AvgGradient, ...
                critic2AvgSqGradient, ...
                globalStep, ...
                criticLearningRate);


            %% =================================================
            % ACTOR UPDATE
            % =================================================

            actorGradients = dlfeval( ...
                @actorGradientFunction, ...
                actor, ...
                critic1, ...
                critic2, ...
                states, ...
                alpha, ...
                actionLow, ...
                actionHigh);


            [actor, ...
             actorAvgGradient, ...
             actorAvgSqGradient] = adamupdate( ...
                actor, ...
                actorGradients, ...
                actorAvgGradient, ...
                actorAvgSqGradient, ...
                globalStep, ...
                actorLearningRate);


            %% =================================================
            % TARGET NETWORK UPDATE
            % =================================================

            criticTarget1 = softUpdate( ...
                criticTarget1, ...
                critic1, ...
                tau);


            criticTarget2 = softUpdate( ...
                criticTarget2, ...
                critic2, ...
                tau);


            %% -------------------------------------------------
            % Logging
            % -------------------------------------------------

            criticLossSum = criticLossSum ...
                + double(extractdata( ...
                    loss1 + loss2));

            actorLossSum = actorLossSum ...
                + double(extractdata( ...
                    actorLossFunction( ...
                        actor, ...
                        critic1, ...
                        critic2, ...
                        states, ...
                        alpha, ...
                        actionLow, ...
                        actionHigh)));

            updateCount = updateCount + 1;

        end


        %% ====================================================
        % 7. Zustand aktualisieren
        % ====================================================

        x0 = x1;


        %% ====================================================
        % 8. Episode Ende
        % ====================================================

        if done
            break;
        end

    end


    %% ========================================================
    % Episode Logging
    % ========================================================

    episodeRewardHistory(episode) = ...
        episodeReward;


    if updateCount > 0

        criticLossHistory(episode) = ...
            criticLossSum/updateCount;

        actorLossHistory(episode) = ...
            actorLossSum/updateCount;

    end


    fprintf( ...
        'Episode %4d | Steps %4d | Reward %10.3f | Critic %.5f | Actor %.5f\n', ...
        episode, ...
        step, ...
        episodeReward, ...
        criticLossHistory(episode), ...
        actorLossHistory(episode));

end


%% ============================================================
% 9. Training Plot
% ============================================================

figure;

plot(episodeRewardHistory);

xlabel('Episode');
ylabel('Reward');

title('SAC Training');

grid on;


figure;

plot(criticLossHistory);

xlabel('Episode');
ylabel('Critic Loss');

title('Critic Loss');

grid on;


figure;

plot(actorLossHistory);

xlabel('Episode');
ylabel('Actor Loss');

title('Actor Loss');

grid on;


%% ============================================================
% FUNKTIONEN
% ============================================================


%% ============================================================
% ACTOR
% ============================================================

function net = createActor( ...
    obsDim, ...
    actionDim, ...
    hiddenUnits)

    layers = [

        featureInputLayer( ...
            obsDim, ...
            Normalization="none", ...
            Name="state")

        fullyConnectedLayer( ...
            hiddenUnits, ...
            Name="fc1")

        reluLayer(Name="relu1")

        fullyConnectedLayer( ...
            hiddenUnits, ...
            Name="fc2")

        reluLayer(Name="relu2")

        fullyConnectedLayer( ...
            2*actionDim, ...
            Name="output")
    ];

    net = dlnetwork(layers);

end


%% ============================================================
% CRITIC
% ============================================================

function net = createCritic( ...
    obsDim, ...
    actionDim, ...
    hiddenUnits)

    layers = [

        featureInputLayer( ...
            obsDim + actionDim, ...
            Normalization="none", ...
            Name="stateAction")

        fullyConnectedLayer( ...
            hiddenUnits, ...
            Name="fc1")

        reluLayer(Name="relu1")

        fullyConnectedLayer( ...
            hiddenUnits, ...
            Name="fc2")

        reluLayer(Name="relu2")

        fullyConnectedLayer( ...
            1, ...
            Name="Q")
    ];

    net = dlnetwork(layers);

end


%% ============================================================
% ACTION SAMPLING
% ============================================================

function action = sampleAction( ...
    actor, ...
    state, ...
    actionLow, ...
    actionHigh)

    dlState = dlarray( ...
        single(state), ...
        "CB");


    actorOutput = forward( ...
        actor, ...
        dlState);


    actionDim = length(actionLow);


    mu = actorOutput( ...
        1:actionDim,:);


    logStd = actorOutput( ...
        actionDim+1:end,:);


    % Begrenzung
    logStd = min( ...
        max(logStd,-20), ...
        2);


    std = exp(logStd);


    % Reparameterization
    epsilon = randn( ...
        size(mu), ...
        'single');


    u = mu + std .* epsilon;


    % tanh
    aTanh = tanh(u);


    % Skalierung
    scale = ...
        (actionHigh-actionLow)/2;

    bias = ...
        (actionHigh+actionLow)/2;


    action = ...
        bias + scale .* ...
        extractdata(aTanh);

end


%% ============================================================
% CRITIC GRADIENTS
% ============================================================

function [grad1,grad2,loss1,loss2] = ...
    criticGradients( ...
        critic1, ...
        critic2, ...
        criticTarget1, ...
        criticTarget2, ...
        actor, ...
        nextStates, ...
        states, ...
        actions, ...
        rewards, ...
        dones, ...
        gamma, ...
        alpha, ...
        actionLow, ...
        actionHigh)


    %% --------------------------------------------------------
    % dlarray
    % ---------------------------------------------------------

    dlNextStates = dlarray( ...
        single(nextStates), "CB");

    dlStates = dlarray( ...
        single(states), "CB");

    dlActions = dlarray( ...
        single(actions), "CB");

    dlRewards = dlarray( ...
        single(rewards), "CB");

    dlDones = dlarray( ...
        single(dones), "CB");


    %% --------------------------------------------------------
    % Actor für next action
    % ---------------------------------------------------------

    actorOutput = forward( ...
        actor, dlNextStates);


    actionDim = length(actionLow);


    mu = actorOutput( ...
        1:actionDim,:);

    logStd = actorOutput( ...
        actionDim+1:end,:);


    logStd = min( ...
        max(logStd,-20), ...
        2);


    std = exp(logStd);


    %% --------------------------------------------------------
    % Reparameterization
    % ---------------------------------------------------------

    epsilon = dlarray( ...
        randn(size(mu),'single'), ...
        "CB");


    u = mu + std .* epsilon;


    %% --------------------------------------------------------
    % Tanh
    % ---------------------------------------------------------

    aTanh = tanh(u);


    %% --------------------------------------------------------
    % Action scaling
    % ---------------------------------------------------------

    scale = dlarray( ...
        single((actionHigh-actionLow)/2), ...
        "CB");

    bias = dlarray( ...
        single((actionHigh+actionLow)/2), ...
        "CB");


    nextAction = ...
        bias + scale .* aTanh;


    %% --------------------------------------------------------
    % Gaussian log probability
    % ---------------------------------------------------------

    logProbGaussian = ...
        -0.5 .* ( ...
            ((u-mu)./std).^2 ...
            + 2.*logStd ...
            + log(2*pi));


    logProbGaussian = ...
        sum(logProbGaussian,1);


    %% --------------------------------------------------------
    % Tanh correction
    % ---------------------------------------------------------

    logDetTanh = ...
        2 .* ( ...
            log(2) ...
            - u ...
            - softplus(-2.*u));


    %% --------------------------------------------------------
    % Vollständiges log pi
    % ---------------------------------------------------------

    logPi = ...
        logProbGaussian ...
        - sum(logDetTanh,1) ...
        - sum(log(scale),1);


    %% --------------------------------------------------------
    % Target Q
    % ---------------------------------------------------------

    targetInput = [
        dlNextStates;
        nextAction
    ];


    QTarget1 = forward( ...
        criticTarget1, ...
        targetInput);


    QTarget2 = forward( ...
        criticTarget2, ...
        targetInput);


    %% --------------------------------------------------------
    % Double Q
    % ---------------------------------------------------------

    QTargetMin = ...
        min(QTarget1,QTarget2);


    %% --------------------------------------------------------
    % SAC Soft Value
    % ---------------------------------------------------------

    Vnext = ...
        QTargetMin ...
        - alpha .* logPi;


    %% --------------------------------------------------------
    % Bellman Target
    % ---------------------------------------------------------

    target = ...
        dlRewards ...
        + gamma .* ...
        (1-dlDones) .* ...
        Vnext;


    %% --------------------------------------------------------
    % Aktuelle Q-Werte
    % ---------------------------------------------------------

    criticInput = [
        dlStates;
        dlActions
    ];


    Q1 = forward( ...
        critic1, ...
        criticInput);


    Q2 = forward( ...
        critic2, ...
        criticInput);


    %% --------------------------------------------------------
    % Critic Loss
    % ---------------------------------------------------------

    loss1 = mean( ...
        (Q1-target).^2, ...
        "all");


    loss2 = mean( ...
        (Q2-target).^2, ...
        "all");


    %% --------------------------------------------------------
    % Gradienten
    % ---------------------------------------------------------

    grad1 = dlgradient( ...
        loss1, ...
        critic1.Learnables);


    grad2 = dlgradient( ...
        loss2, ...
        critic2.Learnables);

end


%% ============================================================
% ACTOR GRADIENT
% ============================================================

function gradients = actorGradientFunction( ...
    actor, ...
    critic1, ...
    critic2, ...
    states, ...
    alpha, ...
    actionLow, ...
    actionHigh)


    dlStates = dlarray( ...
        single(states), ...
        "CB");


    %% --------------------------------------------------------
    % Actor
    % ---------------------------------------------------------

    actorOutput = forward( ...
        actor, dlStates);


    actionDim = length(actionLow);


    mu = actorOutput( ...
        1:actionDim,:);


    logStd = actorOutput( ...
        actionDim+1:end,:);


    logStd = min( ...
        max(logStd,-20), ...
        2);


    std = exp(logStd);


    %% --------------------------------------------------------
    % Reparameterization
    % ---------------------------------------------------------

    epsilon = dlarray( ...
        randn(size(mu),'single'), ...
        "CB");


    u = mu + std .* epsilon;


    %% --------------------------------------------------------
    % tanh
    % ---------------------------------------------------------

    aTanh = tanh(u);


    %% --------------------------------------------------------
    % Action scaling
    % ---------------------------------------------------------

    scale = dlarray( ...
        single((actionHigh-actionLow)/2), ...
        "CB");

    bias = dlarray( ...
        single((actionHigh+actionLow)/2), ...
        "CB");


    action = ...
        bias + scale .* aTanh;


    %% --------------------------------------------------------
    % log Gaussian
    % ---------------------------------------------------------

    logProbGaussian = ...
        -0.5 .* ( ...
            ((u-mu)./std).^2 ...
            + 2.*logStd ...
            + log(2*pi));


    logProbGaussian = ...
        sum(logProbGaussian,1);


    %% --------------------------------------------------------
    % Tanh correction
    % ---------------------------------------------------------

    logDetTanh = ...
        2 .* ( ...
            log(2) ...
            - u ...
            - softplus(-2.*u));


    %% --------------------------------------------------------
    % log pi
    % ---------------------------------------------------------

    logPi = ...
        logProbGaussian ...
        - sum(logDetTanh,1) ...
        - sum(log(scale),1);


    %% --------------------------------------------------------
    % Q Werte
    % ---------------------------------------------------------

    criticInput = [
        dlStates;
        action
    ];


    Q1 = forward( ...
        critic1, criticInput);

    Q2 = forward( ...
        critic2, criticInput);


    Qmin = min(Q1,Q2);


    %% --------------------------------------------------------
    % SAC Actor Loss
    %
    % J_pi =
    % E[ alpha*log(pi) - Q ]
    %
    % ---------------------------------------------------------

    actorLoss = mean( ...
        alpha .* logPi ...
        - Qmin, ...
        "all");


    %% --------------------------------------------------------
    % Actor Gradient
    % ---------------------------------------------------------

    gradients = dlgradient( ...
        actorLoss, ...
        actor.Learnables);

end


%% ============================================================
% ACTOR LOSS NUR FÜR LOGGING
% ============================================================

function loss = actorLossFunction( ...
    actor, ...
    critic1, ...
    critic2, ...
    states, ...
    alpha, ...
    actionLow, ...
    actionHigh)


    dlStates = dlarray( ...
        single(states), "CB");


    actorOutput = forward( ...
        actor, dlStates);


    actionDim = length(actionLow);


    mu = actorOutput( ...
        1:actionDim,:);

    logStd = actorOutput( ...
        actionDim+1:end,:);


    logStd = min( ...
        max(logStd,-20), ...
        2);


    std = exp(logStd);


    epsilon = dlarray( ...
        randn(size(mu),'single'), ...
        "CB");


    u = mu + std .* epsilon;

    aTanh = tanh(u);


    scale = dlarray( ...
        single((actionHigh-actionLow)/2), ...
        "CB");

    bias = dlarray( ...
        single((actionHigh+actionLow)/2), ...
        "CB");


    action = ...
        bias + scale .* aTanh;


    logProbGaussian = ...
        -0.5 .* ( ...
            ((u-mu)./std).^2 ...
            + 2.*logStd ...
            + log(2*pi));


    logProbGaussian = ...
        sum(logProbGaussian,1);


    logDetTanh = ...
        2 .* ( ...
            log(2) ...
            - u ...
            - softplus(-2.*u));


    logPi = ...
        logProbGaussian ...
        - sum(logDetTanh,1) ...
        - sum(log(scale),1);


    criticInput = [
        dlStates;
        action
    ];


    Q1 = forward( ...
        critic1,criticInput);

    Q2 = forward( ...
        critic2,criticInput);


    Qmin = min(Q1,Q2);


    loss = mean( ...
        alpha.*logPi-Qmin, ...
        "all");

end


%% ============================================================
% SOFT TARGET UPDATE
% ============================================================

function targetNet = softUpdate( ...
    targetNet, ...
    sourceNet, ...
    tau)

    % Wir müssen jedes Learnable einzeln aktualisieren,
    % da Learnables eine Tabelle ist.

    for i = 1:size(targetNet.Learnables,1)

        targetValue = ...
            targetNet.Learnables.Value{i};

        sourceValue = ...
            sourceNet.Learnables.Value{i};

        targetNet.Learnables.Value{i} = ...
            (1-tau).*targetValue ...
            + tau.*sourceValue;

    end

end


%% ============================================================
% SOFTPLUS
% ============================================================

function y = softplus(x)

    y = max(x,0) ...
        + log(1+exp(-abs(x)));

end


%% ============================================================
% EPISODE ENDE
% ============================================================

function done = isDone(x)

    % ========================================================
    % HIER DEINE ABBRUCHBEDINGUNG EINTRAGEN
    % ========================================================
    ax = abs(x);
    done = ax(1)>5 || ax(2)>35 || ax(3)>5 || ax(4)>35;


    % Beispiel:

end