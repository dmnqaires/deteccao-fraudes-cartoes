Adiciona notebook de deteccao de fraude com saidas
# Detecção de Fraude em Cartão de Crédito

Projeto prático de Machine Learning para identificar transações fraudulentas em um cenário de forte desbalanceamento de classes.

## 1. O Problema e o Desbalanceamento
A base utilizada (`creditcard.csv`, carregada diretamente pela URL oficial no notebook) possui 284.807 transações reais, sendo aproximadamente **99,83% normais (`Class = 0`)** e apenas **0,17% fraudes (`Class = 1`)**.

Por causa desse desbalanceamento, a **acurácia engana**: um modelo que classifica todas as transações como "normal" acerta mais de 99% das vezes, mas falha completamente em detectar fraudes. Por isso, a avaliação é focada na classe `1` (fraude), usando:
- **Recall**: quantas fraudes reais foram capturadas;
- **Precisão**: quantos alertas de fraude eram realmente fraudes;
- **F1-Score**: equilíbrio entre recall e precisão;
- **Curva Precisão-Recall (PR-AUC)**: mais informativa que a curva ROC em dados raros.

## 2. Preparação dos Dados
- Carga direta da base via `pd.read_csv(url)` (sem salvar o CSV no repositório, pois excede o limite de 100 MB do GitHub).
- Transformação logarítmica no valor da transação com `np.log1p(Amount)` (`Amount_log`), reduzindo a assimetria de valores extremos.
- Separação entre treino (80%) e teste (20%) com `stratify=y` para preservar a proporção de fraudes.
- Padronização com `StandardScaler` encapsulada dentro de `Pipeline` para evitar vazamento de dados (*data leakage*).

## 3. Comparação dos Modelos (Classe Fraude)

| Modelo | Limiar | Recall | Precisão | F1-Score | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Regressão Logística (Baseline) | 0.5 | [preencher] | [preencher] | [preencher] | [preencher] | [preencher] |
| Random Forest (`class_weight='balanced'`) | 0.5 | [preencher] | [preencher] | [preencher] | [preencher] | [preencher] |
| XGBoost (`scale_pos_weight`) | 0.5 | [preencher] | [preencher] | [preencher] | [preencher] | [preencher] |
| Random Forest (`class_weight='balanced'`) | 0.3 | [preencher] | [preencher] | [preencher] | [preencher] | [preencher] |
| XGBoost (`scale_pos_weight`) | 0.3 | [preencher] | [preencher] | [preencher] | [preencher] | [preencher] |
| XGBoost (`GridSearchCV` - Recall) | 0.3 | [preencher] | [preencher] | [preencher] | [preencher] | [preencher] |

## 4. Limiar de Decisão e Explicabilidade (SHAP)
- **Limiar escolhido (`0.3`)**: reduzir o ponto de corte de `0.5` para `0.3` aumentou o **recall** da classe fraude, capturando mais fraudes reais em troca de alguns falsos positivos adicionais (o que faz sentido no contexto financeiro, onde deixar uma fraude passar costuma custar mais do que revisar um alerta).
- **SHAP**: na análise global (`summary_plot`) e individual (`waterfall`), as variáveis que mais influenciaram a classificação como fraude foram **[preencher com as top 3–5 variáveis, ex.: V14, V4, V10, V12]**.

## 5. O Que Foi Mudado / Melhorado
- O `StandardScaler` foi integrado diretamente ao `Pipeline` em todos os modelos para garantir ausência de vazamento de dados.
- Foi adicionado `scale_pos_weight` no XGBoost para lidar nativamente com o desbalanceamento.
- A busca de hiperparâmetros com `GridSearchCV` foi otimizada diretamente para a métrica `recall`.
- Inclusão da explicação individual via `shap.plots.waterfall` para uma transação fraudulenta real.

## Como Executar
1. Abra o arquivo `deteccao_fraude_cartao.ipynb` no Google Colab.
2. Execute todas as células em ordem (`Ambiente de execução` → `Executar tudo`).
3. O dataset será carregado automaticamente pelo link oficial.
