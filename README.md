# Detecção de Fraudes em Cartões de Crédito com Machine Learning

## Sobre o projeto

Este projeto foi desenvolvido como parte de um desafio de Machine Learning da DIO e tem como objetivo construir um modelo capaz de identificar transações fraudulentas em cartões de crédito.

O problema apresenta um grande desbalanceamento entre as classes: a quantidade de transações legítimas é muito superior à quantidade de fraudes. Por esse motivo, a avaliação dos modelos considera principalmente métricas como Precision, Recall, F1-score, ROC-AUC e PR-AUC, em vez de utilizar somente a acurácia.

Além da construção e comparação dos modelos, o projeto utiliza SHAP (*SHapley Additive exPlanations*) para interpretar as previsões e compreender quais características influenciaram as classificações.

## Objetivos

- Realizar análise exploratória dos dados.
- Identificar e tratar o desbalanceamento entre as classes.
- Preparar os dados para treinamento e avaliação.
- Treinar e comparar diferentes algoritmos de classificação.
- Otimizar hiperparâmetros utilizando GridSearchCV.
- Investigar diferentes thresholds de classificação.
- Avaliar o desempenho dos modelos com métricas adequadas à detecção de fraudes.
- Interpretar as previsões utilizando SHAP.

## Tecnologias e bibliotecas

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- XGBoost
- SHAP
- Jupyter Notebook
- Imbalanced-learn

## Dataset

Foi utilizado o conjunto de dados **Credit Card Fraud Detection**, disponibilizado pela plataforma Kaggle e hospedado no Google Cloud Storage.

Fonte: https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv

O conjunto original contém:

- 284.807 transações.
- 31 colunas.
- 30 variáveis preditoras.
- 1 variável de classificação (`Class`).

## Metodologia

### 1. Análise exploratória (EDA)

Inicialmente, foram analisadas as dimensões do dataset, os tipos de dados, os valores ausentes, as duplicatas, a distribuição das classes e as características da variável `Amount`.

Foram identificadas 1.081 linhas duplicadas, que foram removidas antes da divisão dos dados.

Após essa etapa, o conjunto passou a conter 283.726 registros.

### 2. Preparação dos dados

A variável `Class` foi separada das variáveis preditoras.

Os dados foram divididos em conjuntos de treinamento e teste, utilizando divisão estratificada para preservar a proporção de fraudes.

- Treinamento: 80%.
- Teste: 20%.
- Random state: 42.

O conjunto de treinamento contém 378 fraudes, enquanto o conjunto de teste contém 95.

A Regressão Logística utilizou padronização com `StandardScaler` e ponderação de classes com `class_weight="balanced"`.

O Random Forest utilizou ponderação de classes, enquanto o XGBoost utilizou `scale_pos_weight` para lidar com o desbalanceamento.

### 3. Treinamento e comparação dos modelos

Foram treinados três algoritmos:

- Regressão Logística.
- Random Forest.
- XGBoost.

A comparação considerou Precision, Recall, F1-score, ROC-AUC e PR-AUC.

### Resultados da comparação

| Modelo | Precision | Recall | F1-score | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|
| Regressão Logística | 0,0600 | 0,8700 | 0,1100 | 0,9657 | 0,6719 |
| Random Forest | 0,9452 | 0,7263 | 0,8214 | 0,9391 | 0,8012 |
| XGBoost | 0,4093 | 0,8316 | 0,5486 | 0,9682 | 0,7942 |

Os resultados demonstram diferentes comportamentos:

- **Regressão Logística:** apresentou alto recall, mas baixa precision, gerando muitos falsos positivos.
- **Random Forest:** apresentou o melhor equilíbrio entre precision e recall, além do maior F1-score e PR-AUC entre os modelos iniciais.
- **XGBoost:** apresentou o maior ROC-AUC, com comportamento intermediário entre os outros modelos.

Considerando o conjunto de métricas, o Random Forest foi escolhido para a etapa de otimização e explicabilidade.

### 4. Otimização do Random Forest

Foi utilizado `GridSearchCV` com validação cruzada estratificada de cinco divisões (`StratifiedKFold`).

A métrica utilizada na busca foi a Average Precision, relacionada à área sob a curva Precision-Recall.

**Melhores hiperparâmetros encontrados:**

| Parâmetro | Valor |
|---|---:|
| `n_estimators` | 200 |
| `max_depth` | 20 |
| `min_samples_split` | 2 |
| `min_samples_leaf` | 2 |

Melhor PR-AUC média na validação cruzada:

**0,84095**

### 5. Avaliação do Random Forest otimizado

Após a otimização, o modelo foi avaliado no conjunto de teste.

| Métrica | Resultado |
|---|---:|
| Precision (fraude) | 0,95 |
| Recall (fraude) | 0,74 |
| F1-score (fraude) | 0,83 |
| ROC-AUC | 0,9561 |
| PR-AUC | 0,8174 |

**Matriz de confusão:**

| | Predito: legítima | Predito: fraude |
|---|---:|---:|
| Real: legítima | 56.647 | 4 |
| Real: fraude | 26 | 69 |

O modelo identificou corretamente 69 das 95 transações fraudulentas presentes no conjunto de teste, deixando 26 fraudes sem identificação e gerando 4 falsos positivos.

### 6. Ajuste do threshold

Também foi investigada a alteração do limiar de classificação (*threshold tuning*).

A exploração foi realizada utilizando probabilidades obtidas por validação cruzada no conjunto de treinamento, buscando compreender o equilíbrio entre Precision e Recall.

O threshold selecionado para avaliação foi 0,564711.

Entretanto, no conjunto de teste, esse limiar não alterou as classificações em relação ao limiar padrão de 0,5. Por isso, a matriz de confusão e as métricas finais permaneceram iguais.

Essa etapa demonstrou a importância de avaliar o impacto real da alteração do threshold, em vez de assumir que um novo limiar necessariamente melhora o desempenho.

## Explicabilidade com SHAP

Para interpretar o comportamento do Random Forest, foi utilizada a biblioteca SHAP.

Foram geradas duas visualizações principais:

### Importância global das variáveis

O gráfico *beeswarm* apresenta a contribuição das variáveis para as previsões do modelo.

Entre as variáveis com maior influência global destacaram-se:

- V14
- V12
- V4
- V3
- V10
- V11
- V17
- V16
- V2

Essas variáveis foram identificadas pelo modelo como importantes para diferenciar transações legítimas de fraudulentas.

## Conclusão

O projeto demonstrou a aplicação de técnicas de Machine Learning na identificação de transações fraudulentas em um cenário de classes altamente desbalanceadas.

A comparação dos modelos mostrou que a escolha do algoritmo depende do objetivo da operação. Enquanto a Regressão Logística apresentou maior sensibilidade à classe fraudulenta, o Random Forest ofereceu um equilíbrio mais favorável entre identificação de fraudes e redução de falsos positivos.

Após a otimização, o Random Forest alcançou F1-score de 0,83 para a classe fraudulenta e PR-AUC de 0,8174 no conjunto de teste.

A utilização de SHAP complementou a avaliação ao permitir investigar quais variáveis influenciaram as decisões do modelo, tanto globalmente quanto em uma previsão individual.

Como possíveis evoluções, o projeto pode explorar novos métodos de tratamento do desbalanceamento, estratégias de ajuste de threshold orientadas pelo custo financeiro dos erros e monitoramento do desempenho do modelo em novos dados.

## Observações

- Este projeto possui finalidades educacionais.
- Os resultados apresentados dependem do dataset e da divisão de treinamento e teste utilizada.
- O modelo não deve ser considerado uma solução pronta para uso em produção sem validação adicional, monitoramento e avaliação de riscos operacionais.
