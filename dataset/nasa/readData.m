clear
load("B0005.mat")
cycle = B0005.cycle;
steps = length(cycle);
inds = []; % initialize index array
for i=1:steps
    inds = [cycle(i).type, i];
    % disp(inds)
end
disp(inds)
