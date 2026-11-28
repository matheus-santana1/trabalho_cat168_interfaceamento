%% Sensor Virtual Regressor (LDR -> Posição y) usando PMC
clear; clc; close all;
rng(42); % Apenas para garantir a reprodutibilidade

%% 1. Leitura dos dados (CSV com separador decimal em vírgula)
opts = detectImportOptions('ball_pt.csv', 'Delimiter', ',');
opts = setvartype(opts, 'double');
opts = setvaropts(opts, opts.VariableNames, 'DecimalSeparator', ',');
dados = readtable('ball_pt.csv', opts);

X = table2array(dados(:, 1:2))'; % [v1; v2] em Volts
Y = table2array(dados(:, 3))';   % y em polegadas
N = size(X, 2);

%% 2. Estudo de Parcimônia (Validação Cruzada 5-Fold para H = 1..10 neurônios)
H_testados = [1 2 3 4 5 6 8 10];
k = 5;
cv = cvpartition(N, 'KFold', k);

rmse_cv = zeros(size(H_testados));
r2_cv   = zeros(size(H_testados));
n_params = 4 * H_testados + 1; % Topologia 2-H-1: (2*H + H) + (H*1 + 1)

fprintf('H  | Params | RMSE Val (pol) |  R^2 Val\n');
fprintf('-----------------------------------------\n');

for i = 1:length(H_testados)
    H = H_testados(i);
    Y_pred_oof = zeros(1, N); % Predições fora da amostra (out-of-fold)

    for fold = 1:k
        idxTr = training(cv, fold);
        idxTe = test(cv, fold);

        % Cria PMC com H neurônios ocultos e algoritmo Levenberg-Marquardt
        net_cv = fitnet(H, 'trainlm');
        net_cv.trainParam.showWindow = false;
        net_cv.divideParam.trainRatio = 0.85; % 85% treino interno
        net_cv.divideParam.valRatio   = 0.15; % 15% early stopping
        net_cv.divideParam.testRatio  = 0.00; % Teste fica no fold externo

        net_cv = train(net_cv, X(:, idxTr), Y(:, idxTr));
        Y_pred_oof(idxTe) = net_cv(X(:, idxTe));
    end

    erros = Y_pred_oof - Y;
    rmse_cv(i) = sqrt(mean(erros.^2));
    r2_cv(i)   = 1 - sum(erros.^2) / sum((Y - mean(Y)).^2);

    fprintf('%2d |   %2d   |    %.5f     | %.6f\n', H, n_params(i), rmse_cv(i), r2_cv(i));
end

% Gráfico da curva de parcimônia
figure('Name', 'Análise de Parcimônia');
semilogy(H_testados, rmse_cv, 'o-', 'LineWidth', 1.8, 'MarkerSize', 7);
grid on;
xlabel('Número de Neurônios na Camada Oculta (H)');
ylabel('RMSE em Validação Cruzada 5-Fold (pol)');
title('Parcimônia da PMC (2-H-1): Erro vs. Complexidade');

%% 3. Treinamento do Modelo Final Parcimonioso (PMC 2-5-1)
H_otimo = 5;
net = fitnet(H_otimo, 'trainlm');
net.divideParam.trainRatio = 0.70;
net.divideParam.valRatio   = 0.15;
net.divideParam.testRatio  = 0.15;

[net, tr] = train(net, X, Y);

% Avaliação no conjunto de teste
Y_pred = net(X);
Y_teste      = Y(tr.testInd);
Y_pred_teste = Y_pred(tr.testInd);

mse_teste  = perform(net, Y_teste, Y_pred_teste);
rmse_teste = sqrt(mse_teste);
mae_teste  = mean(abs(Y_pred_teste - Y_teste));
r2_teste   = 1 - sum((Y_teste - Y_pred_teste).^2) / sum((Y_teste - mean(Y_teste)).^2);

fprintf('\n=== Modelo Final (PMC 2-%d-1 | %d parâmetros) ===\n', H_otimo, 4*H_otimo+1);
fprintf('RMSE Teste : %.5f pol (%.3f mm)\n', rmse_teste, rmse_teste * 25.4);
fprintf('MAE  Teste : %.5f pol (%.3f mm)\n', mae_teste,  mae_teste * 25.4);
fprintf('R^2  Teste : %.6f\n', r2_teste);

%% 4. Gráficos Diagnósticos Prontos da Toolbox + Resíduos
figure; plotperform(tr);
figure; plotregression(Y_teste, Y_pred_teste, 'Conjunto de Teste');

figure('Name', 'Sensor Virtual - Real vs Predito e Resíduos');
subplot(2,1,1);
plot(Y, 'bo-', 'DisplayName', 'Posição Real (y)'); hold on;
plot(Y_pred, 'r.--', 'LineWidth', 1.2, 'DisplayName', 'Predição PMC (y)');
grid on; legend('Location', 'northwest');
xlabel('Índice da Amostra'); ylabel('Posição (pol)');
title('Comparação: Sensor Real vs. Sensor Virtual (PMC 2-5-1)');

subplot(2,1,2);
stem(Y, Y_pred - Y, 'filled');
yline(0, 'k--'); grid on;
xlabel('Posição Real y (pol)'); ylabel('Erro (pol)');
title('Distribuição dos Resíduos ao Longo da Faixa de Operação');

%% 5. Exemplo de Uso do Sensor Virtual em Operação
v_novo = [4.25; 2.48]; % [v1; v2] em Volts (amostra real correspondente a y = 0.911 pol)
y_estimado = net(v_novo);
fprintf('\nTeste rápido -> v1=%.2f V, v2=%.2f V => y estimado = %.4f pol\n', ...
        v_novo(1), v_novo(2), y_estimado);
