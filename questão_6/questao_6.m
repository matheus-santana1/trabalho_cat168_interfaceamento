%% Classificação Automática de Óleo (Destilação Fracionada) usando PMC
% Classes de pureza: C1 (-1) e C2 (+1) a partir de [x1, x2, x3]
clear; clc; close all;
rng(42); % Apenas para garantir a reprodutibilidade

%% 1. Leitura dos dados de treinamento e teste (CSV com vírgula decimal)
opts_tr = detectImportOptions('treinamento.csv', 'Delimiter', ',');
opts_tr = setvartype(opts_tr, 'double');
opts_tr = setvaropts(opts_tr, opts_tr.VariableNames, 'DecimalSeparator', ',');
dados_tr = readtable('treinamento.csv', opts_tr);

opts_te = detectImportOptions('teste.csv', 'Delimiter', ',');
opts_te = setvartype(opts_te, 'double');
opts_te = setvaropts(opts_te, opts_te.VariableNames, 'DecimalSeparator', ',');
dados_te = readtable('teste.csv', opts_te);

X_tr = table2array(dados_tr(:, 1:3))';
Y_tr = table2array(dados_tr(:, 4))';
N_tr = size(X_tr, 2);

X_te = table2array(dados_te(:, 1:3))';
N_te = size(X_te, 2);

fprintf('Amostras de treinamento: %d (C1=-1: %d | C2=+1: %d)\n', N_tr, sum(Y_tr == -1), sum(Y_tr == 1));
fprintf('Amostras de teste      : %d\n', N_te);

%% 2. Item (a): Dois Treinamentos da PMC com Pesos Iniciais Aleatórios em [0, 1]
H_otimo   = 1; % Arquitetura parcimoniosa 3-1-1 (6 parâmetros ajustáveis)
n_treinos = 2;

redes      = cell(1, n_treinos);
trs        = cell(1, n_treinos);
w_iniciais = cell(1, n_treinos);
w_finais   = cell(1, n_treinos);
epocas     = zeros(1, n_treinos);
mse_treino = zeros(1, n_treinos);
acc_treino = zeros(1, n_treinos);

for t = 1:n_treinos
    % Cria PMC 3-H-1 com Levenberg-Marquardt e ativação tansig nas duas camadas
    net = fitnet(H_otimo, 'trainlm');
    net.layers{1}.transferFcn = 'tansig';
    net.layers{2}.transferFcn = 'tansig';
    net.divideFcn             = 'dividetrain'; % Todo treinamento.csv treina a rede
    net.trainParam.epochs     = 1000;
    net.trainParam.goal       = 1e-5;
    net.trainParam.showWindow = false;

    % Configura a topologia para (X_tr, Y_tr) antes de definir os pesos iniciais
    net = configure(net, X_tr, Y_tr);

    % Inicializa o vetor de pesos e biases com valores aleatórios uniformes em [0, 1]
    n_pesos = length(getwb(net));
    w_ini   = rand(n_pesos, 1);

    % Garante explicitamente que os vetores iniciais de T1 e T2 são diferentes
    if t == 2
        while isequal(w_ini, w_iniciais{1})
            w_ini = rand(n_pesos, 1);
        end
    end
    net = setwb(net, w_ini);

    % Executa o treinamento a partir do vetor w_ini configurado
    [net, tr] = train(net, X_tr, Y_tr);

    % Avaliação no conjunto de treinamento
    Y_tr_cont = net(X_tr);
    Y_tr_cls  = 2 * (Y_tr_cont >= 0) - 1;

    redes{t}      = net;
    trs{t}        = tr;
    w_iniciais{t} = w_ini;
    w_finais{t}   = getwb(net);
    epocas(t)     = tr.num_epochs;
    mse_treino(t) = perform(net, Y_tr, Y_tr_cont);
    acc_treino(t) = mean(Y_tr_cls == Y_tr) * 100;
end

% Resumo comparativo dos dois treinamentos
fprintf('\n=== Resultados dos Dois Treinamentos (PMC 3-%d-1 | %d parâmetros) ===\n', ...
        H_otimo, 5*H_otimo + 1);
fprintf('Treinamento | Épocas |   MSE Treino   | Acurácia Treino (%%)\n');
fprintf('------------------------------------------------------------\n');
for t = 1:n_treinos
    fprintf('     T%d     |  %4d  |   %.8f   |       %6.2f\n', ...
            t, epocas(t), mse_treino(t), acc_treino(t));
end

% Verificação da condição do enunciado: pesos iniciais em [0, 1] e distintos
fprintf('\nVerificação dos pesos iniciais:\n');
fprintf('  T1 -> min = %.4f, max = %.4f\n', min(w_iniciais{1}), max(w_iniciais{1}));
fprintf('  T2 -> min = %.4f, max = %.4f\n', min(w_iniciais{2}), max(w_iniciais{2}));
fprintf('  Vetores iniciais são diferentes? %d (1 = Sim)\n', ...
        ~isequal(w_iniciais{1}, w_iniciais{2}));

% Tabela dos vetores de pesos (Iniciais e Finais) de T1 e T2
fprintf('\n=== Vetores de Pesos e Biases (getwb) ===\n');
fprintf('Índice |  w_ini (T1) |  w_ini (T2) |  w_fim (T1) |  w_fim (T2)\n');
fprintf('--------------------------------------------------------------\n');
for p = 1:length(w_iniciais{1})
    fprintf('  %2d   |   %8.4f  |   %8.4f  |   %8.4f  |   %8.4f\n', ...
            p, w_iniciais{1}(p), w_iniciais{2}(p), w_finais{1}(p), w_finais{2}(p));
end

%% 3. Classificação das Amostras de Teste (teste.csv) com T1 e T2
Y_te_cont_T1 = redes{1}(X_te);
Y_te_cls_T1  = 2 * (Y_te_cont_T1 >= 0) - 1;

Y_te_cont_T2 = redes{2}(X_te);
Y_te_cls_T2  = 2 * (Y_te_cont_T2 >= 0) - 1;

nomes_classe = {'C1 (-1)', 'C2 (+1)'}; % Índice: (classe + 3)/2

fprintf('\n=== Classificação do Conjunto de Teste (teste.csv) ===\n');
fprintf('Amostra |    x1    |    x2    |    x3    |  y(T1)  | Classe T1 |  y(T2)  | Classe T2\n');
fprintf('-------------------------------------------------------------------------------------\n');
for j = 1:N_te
    c1_str = nomes_classe{(Y_te_cls_T1(j) + 3) / 2};
    c2_str = nomes_classe{(Y_te_cls_T2(j) + 3) / 2};
    fprintf('   %2d   | %8.4f | %8.4f | %8.4f | %7.4f |  %s  | %7.4f |  %s\n', ...
            j, X_te(1,j), X_te(2,j), X_te(3,j), ...
            Y_te_cont_T1(j), c1_str, Y_te_cont_T2(j), c2_str);
end

concordancia = mean(Y_te_cls_T1 == Y_te_cls_T2) * 100;
fprintf('\nConcordância entre T1 e T2 no conjunto de teste: %.2f%% (%d/%d amostras)\n', ...
        concordancia, sum(Y_te_cls_T1 == Y_te_cls_T2), N_te);

%% 4. Gráficos Diagnósticos e Visualização dos Resultados
% 4.1 Curvas de erro quadrático médio (MSE) por época: T1 vs T2
figure('Name', 'Convergência do Treinamento (T1 vs T2)');
semilogy(0:trs{1}.num_epochs, trs{1}.perf, 'b-o', 'LineWidth', 1.6, ...
         'MarkerSize', 4, 'DisplayName', sprintf('T1 (%d épocas)', epocas(1)));
hold on;
semilogy(0:trs{2}.num_epochs, trs{2}.perf, 'r--s', 'LineWidth', 1.6, ...
         'MarkerSize', 4, 'DisplayName', sprintf('T2 (%d épocas)', epocas(2)));
grid on;
xlabel('Época');
ylabel('Erro Quadrático Médio (MSE)');
title(sprintf('Curva de Aprendizado da PMC 3-%d-1 (T1 vs. T2)', H_otimo));
legend('Location', 'northeast');

% 4.2 Comparação das saídas contínuas de T1 e T2 nas 10 amostras de teste
figure('Name', 'Classificação no Conjunto de Teste (T1 vs T2)');
b = bar(1:N_te, [Y_te_cont_T1; Y_te_cont_T2]');
b(1).FaceColor = [0.00 0.45 0.74];
b(2).FaceColor = [0.85 0.33 0.10];
yline(0, 'k--', 'LineWidth', 1.2, 'DisplayName', 'Limiar (y = 0)');
grid on;
xticks(1:N_te);
ylim([-1.25 1.25]);
xlabel('Índice da Amostra de Teste (teste.csv)');
ylabel('Saída Contínua da PMC (y)');
title('Saídas da PMC no Conjunto de Teste: C1 (-1) vs. C2 (+1)');
legend({'Treinamento 1 (T1)', 'Treinamento 2 (T2)', 'Limiar de Decisão'}, ...
       'Location', 'southeast');

figure; plotperform(trs{1});
set(gcf, 'Name', 'Performance - Treinamento 1 (T1)', 'NumberTitle', 'off');

figure; plotperform(trs{2});
set(gcf, 'Name', 'Performance - Treinamento 2 (T2)', 'NumberTitle', 'off');

figure; plottrainstate(trs{1});
set(gcf, 'Name', 'Estado do Treinamento - T1', 'NumberTitle', 'off');

figure; plottrainstate(trs{2});
set(gcf, 'Name', 'Estado do Treinamento - T2', 'NumberTitle', 'off');


%% 6. Exibição Detalhada das Matrizes de Pesos Finais (IW, b1, LW, b2)
for t = 1:n_treinos
    fprintf('\n--- Matrizes Finais do Treinamento %d (T%d) ---\n', t, t);
    disp('IW (Entrada -> Oculta):'); disp(redes{t}.IW{1,1});
    disp('b1 (Biases da Oculta):');  disp(redes{t}.b{1});
    disp('LW (Oculta -> Saída):');   disp(redes{t}.LW{2,1});
    disp('b2 (Bias da Saída):');     disp(redes{t}.b{2});
end