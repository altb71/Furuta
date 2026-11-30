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
