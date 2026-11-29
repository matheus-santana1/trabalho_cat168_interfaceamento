%% Previsor Neural de Carga Elétrica (Potência Ativa - PA) usando PMC
% Entradas mínimas: PA(k-1), PA(k-2) e PA(k-24) -> Saída: PA(k)
% Previsão recursiva de 1 a 24 horas à frente com teste-cego (MAPE e RMSE)
clear; clc; close all;
rng(42); % Garante reprodutibilidade dos experimentos

%% 1. Leitura da série de carga elétrica (CSV com vírgula decimal)
opts = detectImportOptions('carga_eletrica.csv', 'Delimiter', ',');
opts = setvartype(opts, 'double');
opts = setvaropts(opts, opts.VariableNames, 'DecimalSeparator', ',');
dados = readtable('carga_eletrica.csv', opts);

% Extrai a última coluna como série de Potência Ativa (PA em MW) em vetor linha (1 x N)
% (Se a coluna de PA não for a última, troque 'end' pelo índice da coluna desejada)
PA = table2array(dados(:, end))';
PA = PA(~isnan(PA)); % Remove eventuais linhas vazias (NaN)
N  = length(PA);

if any(PA == 0)
    warning('Existem valores nulos na série PA; o cálculo do MAPE pode sofrer divisão por zero.');
end

fprintf('Total de medições horárias carregadas : %d amostras (%.1f dias)\n', N, N/24);
fprintf('Faixa de Potência Ativa (PA)          : min = %.2f MW | média = %.2f MW | max = %.2f MW\n', ...
    min(PA), mean(PA), max(PA));

%% 2. Divisão Cronológica: Desenvolvimento (Treino/Val) vs. Teste-Cego
% Em séries temporais, o teste-cego deve ficar estritamente no futuro (final da série)
H_passos     = 24; % Horizonte recursivo: 1 a 24 passos à frente
n_dias_teste = max(1, floor(0.20 * N / H_passos)); % ~20% finais em blocos completos de 24h

% Garante histórico mínimo de treino/validação caso a base seja curta
while (N - n_dias_teste * H_passos) < 72 && n_dias_teste > 1
    n_dias_teste = n_dias_teste - 1;
end

N_teste = n_dias_teste * H_passos;
N_dev   = N - N_teste;
PA_dev  = PA(1:N_dev); % Única porção vista pela rede durante treino e validação

fprintf('Conjunto de Desenvolvimento (Treino/Val): %d horas (amostras 1 a %d)\n', N_dev, N_dev);
fprintf('Conjunto de Teste-Cego (Hold-out futuro): %d horas (%d dia(s) de 24h | amostras %d a %d)\n\n', ...
        N_teste, n_dias_teste, N_dev + 1, N);

%% 3. Definição dos Previsores Candidatos
% Testa variações de neurônios ocultos (H) na estrutura base [k-1, k-2, k-24]
% e candidatos com atrasos (lags) adicionais, conforme pede o enunciado ("pelo menos...")
cand = struct('nome', {}, 'lags', {}, 'H', {});

cand(end+1) = struct('nome', 'PMC 3-3-1  [1,2,24]',      'lags', [1, 2, 24],      'H', 3);
cand(end+1) = struct('nome', 'PMC 3-5-1  [1,2,24]',      'lags', [1, 2, 24],      'H', 5);
cand(end+1) = struct('nome', 'PMC 3-10-1 [1,2,24]',      'lags', [1, 2, 24],      'H', 10);
cand(end+1) = struct('nome', 'PMC 4-5-1  [1,2,3,24]',    'lags', [1, 2, 3, 24],   'H', 5);
cand(end+1) = struct('nome', 'PMC 4-8-1  [1,2,24,25]',   'lags', [1, 2, 24, 25],  'H', 8);

% Inclui lags de 48h (2 dias) e 168h (sazonalidade semanal) se a base tiver tamanho suficiente
if N_dev >= 150
    cand(end+1) = struct('nome', 'PMC 4-8-1  [1,2,24,48]',  'lags', [1, 2, 24, 48],  'H', 8);
end
if N_dev >= 400
    cand(end+1) = struct('nome', 'PMC 4-10-1 [1,2,24,168]', 'lags', [1, 2, 24, 168], 'H', 10);
end

n_cand  = length(cand);
n_inits = 3; % Reinicializações por candidato (retém a de menor MSE de validação)

redes        = cell(1, n_cand);
trs          = cell(1, n_cand);
Y_real_cands = cell(1, n_cand);
Y_prev_cands = cell(1, n_cand);

n_params    = zeros(1, n_cand);
epocas_cand = zeros(1, n_cand);
mape_cand   = zeros(1, n_cand);
rmse_cand   = zeros(1, n_cand);
mape_h_cand = zeros(n_cand, H_passos);
rmse_h_cand = zeros(n_cand, H_passos);

%% 4. Treinamento e Teste-Cego Recursivo (1 a 24h) dos Previsores Candidatos
for c = 1:n_cand
    lags = cand(c).lags;
    H    = cand(c).H;

    % Monta pares entrada/saída (X_dev, Y_dev) apenas com dados de desenvolvimento
    [X_dev, Y_dev] = montar_dataset_lags(PA_dev, lags);

    % Treina n_inits vezes para mitigar mínimos locais do Levenberg-Marquardt
    melhor_vperf = inf;
    net_c = [];
    tr_c  = [];

    for r = 1:n_inits
        net_tmp = fitnet(H, 'trainlm');
        net_tmp.layers{1}.transferFcn = 'tansig';  % Oculta: tangente hiperbólica
        net_tmp.layers{2}.transferFcn = 'purelin'; % Saída: linear (regressão contínua em MW)

        % Divide PA_dev em 85% treino e 15% validação interna (early stopping)
        % O teste fica 0% aqui pois o teste-cego está isolado no final da série
        net_tmp.divideFcn              = 'dividerand';
        net_tmp.divideParam.trainRatio = 0.85;
        net_tmp.divideParam.valRatio   = 0.15;
        net_tmp.divideParam.testRatio  = 0.00;
        net_tmp.trainParam.epochs      = 500;
        net_tmp.trainParam.showWindow  = false;

        [net_tmp, tr_tmp] = train(net_tmp, X_dev, Y_dev);

        if tr_tmp.best_vperf < melhor_vperf
            melhor_vperf = tr_tmp.best_vperf;
            net_c = net_tmp;
            tr_c  = tr_tmp;
        end
    end

    % Avaliação em Teste-Cego: previsão recursiva de 1 a 24h em cada dia do teste-cego
    Y_real_mat = zeros(n_dias_teste, H_passos);
    Y_prev_mat = zeros(n_dias_teste, H_passos);
    max_lag    = max(lags);

    for d = 1:n_dias_teste
        ini = N_dev + (d - 1) * H_passos + 1;
        fim = ini + H_passos - 1;
        t0  = ini - 1; % Última medição real disponível antes das 24 previsões

        hist_medido      = PA(t0 - max_lag + 1 : t0);
        Y_prev_mat(d, :) = prever_recursivo(net_c, hist_medido, lags, H_passos);
        Y_real_mat(d, :) = PA(ini : fim);
    end

    % Cálculo dos índices de desempenho: MAPE (%) e RMSE (MW)
    erros = Y_real_mat - Y_prev_mat;
    ape   = (abs(erros) ./ abs(Y_real_mat)) * 100;

    redes{c}          = net_c;
    trs{c}            = tr_c;
    Y_real_cands{c}   = Y_real_mat;
    Y_prev_cands{c}   = Y_prev_mat;
    n_params(c)       = length(getwb(net_c));
    epocas_cand(c)    = tr_c.best_epoch;
    mape_cand(c)      = mean(ape(:));
    rmse_cand(c)      = sqrt(mean(erros(:).^2));
    mape_h_cand(c, :) = mean(ape, 1);
    rmse_h_cand(c, :) = sqrt(mean(erros.^2, 1));
end

% Seleciona o melhor previsor pelo menor MAPE no teste-cego
[~, idx_melhor] = min(mape_cand);

%% 5. Tabela Comparativa dos Previsores Candidatos (Teste-Cego)
fprintf('=== Desempenho dos Previsores Candidatos no Teste-Cego (Recursivo 1 a 24h) ===\n');
fprintf('%-25s | Params | Melhor Época | MAPE (%%) | RMSE (MW)\n', 'Previsor Candidato');
fprintf('-------------------------------------------------------------------------------\n');
for c = 1:n_cand
    marcador = '';
    if c == idx_melhor
        marcador = ' <-- MELHOR';
    end
    fprintf('%-25s |  %4d  |     %4d     |  %6.2f  | %8.3f%s\n', ...
            cand(c).nome, n_params(c), epocas_cand(c), mape_cand(c), rmse_cand(c), marcador);
end

% Detalhamento passo a passo (1 a 24h) no último dia de teste-cego para o melhor previsor
Y_real_ult = Y_real_cands{idx_melhor}(end, :);
Y_prev_ult = Y_prev_cands{idx_melhor}(end, :);

fprintf('\n=== Previsão Recursiva (1 a 24h) - Último Dia de Teste-Cego (%s) ===\n', ...
        cand(idx_melhor).nome);
fprintf('Passo (h) | PA Medida (MW) | PA Prevista (MW) | Erro (MW) | Erro Abs (%%)\n');
fprintf('--------------------------------------------------------------------------\n');
for h = 1:H_passos
    err_mw  = Y_real_ult(h) - Y_prev_ult(h);
    err_pct = abs(err_mw) / abs(Y_real_ult(h)) * 100;
    fprintf('   %2d     |    %9.3f   |     %9.3f    | %+9.3f |    %6.2f\n', ...
            h, Y_real_ult(h), Y_prev_ult(h), err_mw, err_pct);
end

%% 6. Gráficos Diagnósticos e Visualização dos Resultados
% 6.1 Comparação de MAPE e RMSE entre os previsores candidatos
figure('Name', 'Comparação dos Previsores Candidatos (Teste-Cego)');
subplot(2, 1, 1);
bar(1:n_cand, mape_cand, 'FaceColor', [0.00 0.45 0.74]);
grid on;
xticks(1:n_cand); xticklabels({cand.nome}); xtickangle(15);
ylabel('MAPE (%)');
title('Desempenho no Teste-Cego (1 a 24h Recursivo): MAPE por Candidato');

subplot(2, 1, 2);
bar(1:n_cand, rmse_cand, 'FaceColor', [0.85 0.33 0.10]);
grid on;
xticks(1:n_cand); xticklabels({cand.nome}); xtickangle(15);
ylabel('RMSE (MW)');
title('Desempenho no Teste-Cego (1 a 24h Recursivo): RMSE por Candidato');

% 6.2 Previsão Recursiva 1 a 24h (Medido vs. Previsto) no último dia de teste-cego
figure('Name', 'Previsão Recursiva 1 a 24h - Melhor Previsor');
subplot(2, 1, 1);
plot(1:H_passos, Y_real_ult, 'b-o', 'LineWidth', 1.6, 'MarkerSize', 5, ...
     'DisplayName', 'PA Medida (Real)');
hold on;
plot(1:H_passos, Y_prev_ult, 'r--s', 'LineWidth', 1.6, 'MarkerSize', 5, ...
     'DisplayName', 'PA Prevista (Recursiva)');
grid on; xticks(1:H_passos);
xlabel('Horizonte de Previsão (horas à frente)');
ylabel('Potência Ativa (MW)');
title(sprintf('Teste-Cego (Último Dia): %s | MAPE = %.2f%% | RMSE = %.2f MW', ...
              cand(idx_melhor).nome, ...
              mean(abs(Y_real_ult - Y_prev_ult) ./ abs(Y_real_ult)) * 100, ...
              sqrt(mean((Y_real_ult - Y_prev_ult).^2))));
legend('Location', 'best');

subplot(2, 1, 2);
stem(1:H_passos, Y_real_ult - Y_prev_ult, 'filled', 'LineWidth', 1.2);
yline(0, 'k--');
grid on; xticks(1:H_passos);
xlabel('Horizonte de Previsão (horas à frente)');
ylabel('Erro (Medido - Previsto) [MW]');
title('Resíduos da Previsão Recursiva ao Longo das 24 Horas');

% 6.3 Evolução do MAPE e RMSE por passo à frente (h = 1..24) - Melhor Previsor
figure('Name', 'Erro por Horizonte de Previsão (1 a 24h)');
yyaxis left
plot(1:H_passos, mape_h_cand(idx_melhor, :), 'b-o', 'LineWidth', 1.6);
ylabel('MAPE Médio (%)');
yyaxis right
plot(1:H_passos, rmse_h_cand(idx_melhor, :), 'r--s', 'LineWidth', 1.6);
ylabel('RMSE (MW)');
grid on; xticks(1:H_passos);
xlabel('Passos à Frente (h)');
title(sprintf('Propagação do Erro Recursivo (%s | %d dia(s) de teste-cego)', ...
              cand(idx_melhor).nome, n_dias_teste));
legend('MAPE (%)', 'RMSE (MW)', 'Location', 'northwest');

% 6.4 Série completa do teste-cego (caso haja múltiplos dias)
if n_dias_teste > 1
    y_real_all = reshape(Y_real_cands{idx_melhor}', 1, []);
    y_prev_all = reshape(Y_prev_cands{idx_melhor}', 1, []);
    figure('Name', 'Teste-Cego Completo - Melhor Previsor');
    plot(1:N_teste, y_real_all, 'b-', 'LineWidth', 1.3, 'DisplayName', 'PA Medida');
    hold on;
    plot(1:N_teste, y_prev_all, 'r--', 'LineWidth', 1.2, 'DisplayName', 'PA Prevista (Janelas 24h)');
    grid on;
    xlabel('Hora no Conjunto de Teste-Cego');
    ylabel('Potência Ativa (MW)');
    title(sprintf('Teste-Cego Completo (%d dias) - %s', n_dias_teste, cand(idx_melhor).nome));
    legend('Location', 'best');
end

% 6.5 Gráficos padrão da Deep Learning Toolbox para o melhor previsor
figure; plotperform(trs{idx_melhor});
set(gcf, 'Name', ['Performance - ' cand(idx_melhor).nome], 'NumberTitle', 'off');

figure; plottrainstate(trs{idx_melhor});
set(gcf, 'Name', ['Estado do Treinamento - ' cand(idx_melhor).nome], 'NumberTitle', 'off');

%% 7. Exibição das Matrizes de Pesos Finais do Melhor Previsor
net_best = redes{idx_melhor};
fprintf('\n--- Matrizes Finais do Melhor Previsor (%s) ---\n', cand(idx_melhor).nome);
disp('IW (Entrada -> Oculta):'); disp(net_best.IW{1,1});
disp('b1 (Biases da Oculta):');  disp(net_best.b{1});
disp('LW (Oculta -> Saída):');   disp(net_best.LW{2,1});
disp('b2 (Bias da Saída):');     disp(net_best.b{2});

%% ==================== FUNÇÕES AUXILIARES LOCAIS ====================
function [X, Y] = montar_dataset_lags(serie, lags)
    % Constrói a matriz de entradas X (n_lags x M) e saída Y (1 x M)
    % Exemplo para lags = [1, 2, 24]: X(:,i) = [PA(k-1); PA(k-2); PA(k-24)], Y(i) = PA(k)
    max_lag = max(lags);
    N_s     = length(serie);
    n_amost = N_s - max_lag;
    n_ent   = length(lags);

    X = zeros(n_ent, n_amost);
    Y = zeros(1, n_amost);

    for idx = 1:n_amost
        k = max_lag + idx;
        for j = 1:n_ent
            X(j, idx) = serie(k - lags(j));
        end
        Y(idx) = serie(k);
    end
end

function y_prev = prever_recursivo(net, hist_medido, lags, n_passos)
    % Executa a previsão recursiva passo a passo de 1 até n_passos (24h):
    % Passo 1: usa apenas lags medidos -> prevê P_hat(25)
    % Passo 2: realimenta P_hat(25) como PA(k-1) -> prevê P_hat(26)
    % ...
    % Passo 24: usa P_hat(47), P_hat(46) e lag medido P(24) -> prevê P_hat(48)
    buf    = hist_medido(:)';
    y_prev = zeros(1, n_passos);

    for h = 1:n_passos
        idx_k        = length(buf) + 1;
        x_in         = buf(idx_k - lags)';
        y_hat        = net(x_in);
        y_prev(h)    = y_hat;
        buf(end + 1) = y_hat; % Realimenta a saída prevista no histórico
    end
end