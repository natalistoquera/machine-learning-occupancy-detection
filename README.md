# Predição de Ocupação de Ambientes com Machine Learning

**Projeto avaliativo — Integração de IA com Dados T1 | SCTEC / SENAI-SC**  

**Autora:** Natali Stoquera  

**Mentor:** Felipe Rodrigues Souza  

**Base:** *Occupancy Detection Dataset* (UCI Machine Learning Repository), em versão consolidada disponibilizada para a atividade.  


## 1. Apresentação do projeto

Este projeto aplica um fluxo introdutório de Ciência de Dados à **classificação da ocupação de ambientes internos** a partir de leituras de sensores ambientais. Foram realizadas análise exploratória, verificação da qualidade da base, tratamento de dados, engenharia de atributos, preparação para modelagem, treinamento e avaliação de dois algoritmos supervisionados: **K-Nearest Neighbors (KNN)** e **Árvore de Decisão**.

A aplicação estudada é a **eficiência energética em edifícios e ambientes industriais**: identificar situações de provável ausência de pessoas pode fornecer informações para estudos futuros sobre o uso de iluminação e climatização. **O projeto não implementa automação de desligamento, não mede consumo de energia e não quantifica economia financeira.**

### Problema e pergunta orientadora

**É possível utilizar leituras de luminosidade, temperatura, umidade e CO₂ para classificar se um ambiente está ocupado ou desocupado?** Qual dos dois algoritmos testados apresenta melhor resultado e menor número de situações em que uma sala ocupada é prevista como vazia?

### Objetivos

- Investigar a estrutura, a qualidade e os padrões da base de sensores.
- Preservar e justificar as decisões de tratamento dos dados.
- Criar e testar um atributo condicional derivado dos sensores.
- Comparar KNN e Árvore de Decisão utilizando métricas de classificação.
- Interpretar os erros com atenção aos **falsos negativos da classe ocupada**.
- Documentar limitações e possíveis aplicações futuras, sem confundir previsão de ocupação com autorização para desligar equipamentos.

## 2. Base de dados e dicionário de variáveis

O projeto utiliza o arquivo consolidado `occupancy_completo.csv`, contendo **20.560 registros e 7 colunas**. As observações presentes na base abrangem **02/02/2015 a 18/02/2015**.

| Coluna            | Descrição                                                         | Utilização                                                              |
| ----------------- | ------------------------------------------------------------------- | ------------------------------------------------------------------------- |
| `date`          | Data e horário da leitura                                          | Preservada para análise e estudos futuros; não utilizada como preditora |
| `Temperature`   | Temperatura do ambiente (°C)                                       | Preditora numérica                                                       |
| `Humidity`      | Umidade relativa do ar (%)                                          | Preditora numérica                                                       |
| `Light`         | Luminosidade registrada pelo sensor (lux)                           | Preditora numérica                                                       |
| `CO2`           | Concentração de dióxido de carbono (ppm)                         | Preditora numérica                                                       |
| `HumidityRatio` | Razão de umidade derivada das condições de umidade e temperatura | Preditora numérica                                                       |
| `Occupancy`     | Ocupação real: **0 = desocupado; 1 = ocupado**              | Variável-alvo (`y`)                                                    |

O Feature Engineering acrescenta uma oitava coluna, `status_ambiental`, descrita na Seção 5.

**Distribuição original da variável-alvo:**

| Ocupação      |        Registros |     Percentual |
| --------------- | ---------------: | -------------: |
| 0 — Desocupado |           15.810 |         76,90% |
| 1 — Ocupado    |            4.750 |         23,10% |
| **Total** | **20.560** | **100%** |

As classes são desbalanceadas; portanto, a acurácia deve ser analisada junto com outras métricas.

## 3. Tecnologias utilizadas

- **Python:** desenvolvimento do pipeline.
- **Pandas e NumPy:** carregamento, exploração, estatísticas, transformação de variáveis e exportação dos dados.
- **Matplotlib e Seaborn:** histogramas, gráficos de barras, boxplots e correlações.
- **Scikit-learn:** divisão treino/teste, padronização, codificação categórica, `Pipeline`, KNN, Árvore de Decisão e métricas.
- **Google Colab + Google Drive:** execução e armazenamento da versão em notebook.
- **VS Code:** ambiente destinado à execução da versão local do projeto.
- **Git e GitHub:** organização e publicação do código-fonte e da documentação.

### Por que algumas ferramentas de pré-processamento foram utilizadas?

O **KNN** identifica registros semelhantes por meio de distâncias; por isso, utiliza `StandardScaler` para que sensores com unidades e amplitudes diferentes não dominem a distância apenas pelo tamanho de seus números. A **Árvore de Decisão** não depende dessa padronização, pois realiza divisões por condições sobre os valores.

A variável `status_ambiental` contém três **categorias**, não uma escala contínua. O `OneHotEncoder` as converte em indicadores separados, evitando interpretar artificialmente a distância numérica entre os códigos 0, 1 e 2. O `ColumnTransformer` aplica o tratamento correto a cada coluna, e o `Pipeline` une pré-processamento e classificador. Assim, ao executar `.fit(X_train, y_train)`, o pré-processamento é ajustado **somente nos dados de treinamento**; `.predict(X_test)` aplica as mesmas transformações aos dados de teste.

## 4. Etapas do desenvolvimento

### 4.1 Preparação e carregamento

Foram importadas as bibliotecas, configurado o padrão visual dos gráficos e carregado o CSV consolidado. No Colab, o arquivo é lido a partir do Drive; no VS Code, o código local deve ler o arquivo a partir da pasta do projeto. A diferença entre os ambientes é o **caminho de acesso**, não a metodologia de análise.

### 4.2 Análise exploratória — EDA

A análise inicial utilizou `shape`, `head()`, `tail()`, `dtypes`, `info()`, `describe()`, contagem de nulos e duplicatas. Também foram elaborados histogramas, gráfico de distribuição de `Occupancy` e mapa de calor das correlações de Pearson.

**Principais observações:**

- `Light` apresenta muitos valores próximos ou iguais a zero e a maior correlação linear positiva com `Occupancy` (**r ≈ 0,91**).
- `Temperature` apresenta correlação positiva moderada com ocupação (**r ≈ 0,56**).
- `CO2` também apresenta correlação positiva moderada (**r ≈ 0,50**) e distribuição assimétrica.
- `Humidity` apresentou correlação muito fraca com a ocupação (**r ≈ 0,05**), enquanto `HumidityRatio` apresentou correlação fraca (**r ≈ 0,26**).
- `Humidity` e `HumidityRatio` têm correlação alta entre si (**r ≈ 0,93**), sugerindo redundância parcial.

**Importante:** correlação é associação estatística, não relação causal. Por isso, nenhum sensor foi excluído somente por apresentar correlação menor com a variável-alvo.

### 4.3 Tratamento e investigação de outliers

A base não apresentou valores ausentes nem linhas integralmente duplicadas. **Não foi necessário preencher nulos ou eliminar duplicatas.** Foi criada uma cópia (`df_tratado`) para preservar os dados originais, e `date` foi convertida de texto para `datetime`, com validação de conversões inválidas.

Os possíveis outliers foram investigados visualmente com boxplots e pelo método do **intervalo interquartil (IQR)**, com limites `Q1 − 1,5 × IQR` e `Q3 + 1,5 × IQR`. Também foi avaliada sua relação com as classes de ocupação. **Os valores extremos foram preservados**, pois podem representar leituras ou condições ambientais relevantes; não houve exclusão automática de observações apenas por ultrapassarem o limite estatístico.

### 4.4 Testes de transformações matemáticas

Antes de criar a nova variável, foram testadas temporariamente:

| Transformação         | Resultado observado                                                 | Decisão                                                                  |
| ----------------------- | ------------------------------------------------------------------- | ------------------------------------------------------------------------- |
| `Light * Temperature` | Correlação de aproximadamente **0,999** com `Light`       | Não incluir: elevada redundância                                        |
| `CO2 * Temperature`   | Correlação de aproximadamente **0,995** com `CO2`         | Não incluir: elevada redundância                                        |
| `CO2 / (Light + 1)`   | Correlação de aproximadamente **−0,580** com `Occupancy` | Não incluir: resultado muito influenciado por `Light` próximo de zero |

Essas colunas foram examinadas em uma **cópia temporária**, sem alterar a base definitiva. O teste levou à escolha de uma transformação **condicional e categórica**, de interpretação mais próxima dos padrões ambientais investigados.

## 5. Feature Engineering: `status_ambiental`

Foram comparados mínimos, quartis, medianas e máximos dos cinco sensores por classe de ocupação. Testes exploratórios com diferentes combinações e limites levaram à regra selecionada, usando luminosidade, CO₂ e temperatura.

### 5.1 Regras finais

| Categoria                               | Condição                                                                                                                |
| --------------------------------------- | ------------------------------------------------------------------------------------------------------------------------- |
| **0 — Possivelmente desocupada** | `Light < 433` **e** `CO2 < 654.4375`                                                                            |
| **1 — Possivelmente ocupada**    | Pelo menos **duas** condições verdadeiras entre: `Light >= 433`, `CO2 >= 763.4667` e `Temperature >= 21.50` |
| **2 — Indeterminado**            | Não satisfaz as condições anteriores                                                                                   |

Na categoria 0, a temperatura não é obrigatória. A escolha resulta da investigação: a combinação **CO₂ baixo + temperatura baixa + luminosidade não baixa** teve 34 registros ocupados em um grupo de 40, indicando elevado risco de associação incorreta à desocupação. A regra foi ajustada para exigir conjuntamente **CO₂ e luminosidade baixos** na categoria 0.

Na categoria 1, a concordância de dois sensores permite que um terceiro não atenda ao limite de ocupação. O status 2 preserva combinações que não fornecem os sinais definidos pelas regras.

**`status_ambiental` não é a ocupação real.** É um atributo calculado a partir das leituras. A resposta conhecida continua sendo `Occupancy`.

### 5.2 Resultado da variável criada

| Status                        |        Registros |     Percentual |
| ----------------------------- | ---------------: | -------------: |
| 0 — Possivelmente desocupada |           12.150 |         59,10% |
| 1 — Possivelmente ocupada    |            4.564 |         22,20% |
| 2 — Indeterminado            |            3.846 |         18,71% |
| **Total**               | **20.560** | **100%** |

A verificação da regra na própria base apresentou **97,35% dos registros do status 0 realmente desocupados**, mas também **322 registros ocupados** nesse status. Entre os registros classificados como 0 ou 1, o acerto exploratório foi de **94,85%**, com **81,29% de cobertura** (percentual que não recebeu status 2). Esses valores **não são métricas de validação independente**: os limites foram escolhidos após observar as classes da base completa.

Após a criação e validação estrutural, o dataset passou de **20.560 × 7** para **20.560 × 8**, sem nulos na variável nova. O resultado foi exportado como `data/processed/occupancy_tratado.csv`.

## 6. Preparação para Machine Learning

### 6.1 Preditores e variável-alvo

As variáveis preditoras (`X`) são os cinco sensores originais mais `status_ambiental`. A variável-alvo (`y`) é `Occupancy`.

A coluna `date` é **preservada no CSV tratado**, mas **não participa diretamente do treinamento**. Foi mantida para estudos futuros de período, horários e sazonalidade.

### 6.2 Divisão em treino e teste

Foi utilizado `train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)` para gerar uma divisão **aleatória estratificada** de 80% para treino e 20% para teste. `random_state=42` torna a divisão reproduzível, e `stratify=y` preserva a proporção das classes.

| Conjunto    | Registros desocupados | Registros ocupados |  Total |
| ----------- | --------------------: | -----------------: | -----: |
| Treinamento |                12.648 |              3.800 | 16.448 |
| Teste       |                 3.162 |                950 |  4.112 |

Foram verificados tamanhos, ausência de nulos, integridade dos conjuntos e presença das duas classes.

### 6.3 Preparação específica por algoritmo

- **KNN:** `StandardScaler` para os cinco sensores e `OneHotEncoder` para `status_ambiental`.
- **Árvore de Decisão:** sensores com seus valores originais (`passthrough`) e `OneHotEncoder` para `status_ambiental`.
- **`Pipeline`:** agrupa as transformações com o algoritmo e reduz o risco de ajustar o escalonamento com informações do teste.

## 7. Treinamento e avaliação dos modelos

Foram utilizados os parâmetros iniciais documentados no notebook:

| Algoritmo                     | Configuração                                           | Justificativa                                                |
| ----------------------------- | -------------------------------------------------------- | ------------------------------------------------------------ |
| **KNN**                 | `KNeighborsClassifier(n_neighbors=5)`                  | Classifica a partir dos cinco vizinhos mais próximos        |
| **Árvore de Decisão** | `DecisionTreeClassifier(max_depth=5, random_state=42)` | Limita a profundidade da árvore e reproduz a configuração |

O treinamento ocorre com `.fit(X_train, y_train)` e a previsão com `.predict(X_test)`. Neste experimento, **não foi realizada busca sistemática de hiperparâmetros nem validação cruzada**; os parâmetros acima representam a configuração inicial testada.

### 7.1 Métricas utilizadas

- **Acurácia:** proporção de previsões corretas no total do teste.
- **Precisão (classe ocupada):** entre os previstos como ocupados, quantos realmente estavam ocupados.
- **Recall (classe ocupada):** entre todos os realmente ocupados, quantos foram identificados.
- **F1-score:** média harmônica entre precisão e recall.
- **Matriz de confusão:** organiza verdadeiros negativos, falsos positivos, falsos negativos e verdadeiros positivos.

Neste projeto, o **falso negativo** merece atenção especial: é uma observação com `Occupancy = 1` (pessoa presente) que o algoritmo prevê como `0` (sala vazia).

### 7.2 Resultados obtidos 

| Métrica                   |              KNN | Árvore de Decisão |
| -------------------------- | ---------------: | ------------------: |
| **Acurácia**        | **99,29%** |              98,78% |
| **Precisão**        | **98,02%** |              96,30% |
| **Recall**           | **98,95%** |              98,53% |
| **F1-score**         | **98,48%** |              97,40% |
| **Falsos negativos** |     **10** |                  14 |
| **Falsos positivos** |     **19** |                  36 |

**Matrizes de confusão:**

| Resultado                                               |   KNN | Árvore de Decisão |
| ------------------------------------------------------- | ----: | ------------------: |
| Verdadeiros negativos — desocupados corretos           | 3.143 |               3.126 |
| Falsos positivos — desocupados previstos como ocupados |    19 |                  36 |
| Falsos negativos — ocupados previstos como desocupados |    10 |                  14 |
| Verdadeiros positivos — ocupados corretos              |   940 |                 936 |

**Modelo selecionado na comparação inicial: KNN**, por superar a árvore nas quatro métricas e apresentar menos falsos negativos. Essa seleção vale para **o experimento realizado**, não constitui garantia de desempenho em novos dados.

## 8. Principais insights e interpretação de negócio

1. **Luminosidade foi o sinal individual mais associado à ocupação**, mas um valor elevado em `Light` não comprova que uma lâmpada artificial esteja ligada; pode haver incidência de luz natural.
2. **CO₂ e temperatura forneceram informações complementares**, mas seus intervalos se sobrepõem entre ambientes ocupados e desocupados. Regras simples não eliminam a incerteza.
3. **Exigir concordância absoluta dos três sensores gerou muitos indeterminados**. Permitir concordância parcial melhorou a cobertura, mas também evidenciou o risco de classificar pessoas presentes como ausentes.
4. **A investigação dos erros orientou um ajuste pontual:** retirar a combinação de CO₂ baixo, temperatura baixa e luminosidade elevada da regra de possível desocupação reduziu os erros desse grupo sem alterar todos os limites.
5. **O KNN teve o melhor desempenho na comparação inicial**, inclusive na identificação de ocupados (recall de 98,95%). Mesmo assim, ocorreram 10 falsos negativos no conjunto de teste.
6. **O projeto estuda um possível apoio à eficiência energética, não uma economia já demonstrada**: não há medições de potência, consumo, acionamento de HVAC/iluminação ou cálculo de retorno financeiro.

## 9. Limitações e cuidados de interpretação

- **Período restrito:** a base analisada cobre apenas parte de **fevereiro de 2015** e não representa diferentes estações, regimes climáticos ou períodos do ano.
- **Fatores externos ausentes:** condições climáticas, incidência e posição solar, horários de funcionamento, período do dia, ventilação e regras operacionais do edifício não foram incorporados como preditores específicos.
- **Luminosidade não equivale a consumo:** `Light > 0` não permite afirmar que a iluminação artificial esteja ligada, nem que exista desperdício.
- **Erros relevantes:** os modelos ainda produzem falsos negativos, o que impede interpretar a previsão como autorização segura para desligamento de equipamentos.
- **Divisão aleatória de uma série temporal:** leituras próximas no tempo podem aparecer tanto no treino quanto no teste, favorecendo resultados mais altos do que uma avaliação em período posterior.
- **Escolha de limites com informação da base completa:** os limites de `status_ambiental` foram investigados usando `Occupancy` antes da separação em treino e teste. Isso constitui **risco de vazamento de informação na seleção da transformação** e pode inflar a avaliação. O `Pipeline` protege o ajuste de escalonamento/encoding, mas **não corrige retroativamente esse ponto**.
- **Sem validação externa:** não foi testado desempenho em outras salas, datas independentes ou condições operacionais distintas.

**Consequência:** as métricas documentam o desempenho exploratório observado e **não devem ser apresentadas como validação independente, solução em tempo real ou sistema de controle energético pronto para implantação**.

## 10. Estrutura do Projeto

O projeto está organizado em diretórios para separar os dados originais, os dados tratados, os códigos Python, o notebook exploratório e os resultados gerados.

```text
machine-learning-occupancy-detection/
│
├── data/
│   ├── raw/
│   │   └── occupancy_completo.csv
│   └── processed/
│       └── occupancy_tratado.csv
│
├── notebooks/
│   └── projeto_occupancy_detection.ipynb
│
├── outputs/
│   ├── graficos/
│      ├── 01_distribuicao_variaveis_ambientais.png
│      ├── 02_distribuicao_occupancy.png
│      ├── 03_matriz_correlacao_pearson.png
│      ├── 04_boxplots_variaveis_ambientais.png
│      ├── 05_outliers_por_classe_occupancy.png
│      ├── matriz_confusao_knn.png
│      └── matriz_confusao_arvore_decisao.png
│   
├── src/
│   └── main.py
│
├── .gitignore
├── README.md
└── requirements.txt
```

### Descrição dos Diretórios

| Diretório ou arquivo | Finalidade                                                                        |
| --------------------- | --------------------------------------------------------------------------------- |
| `data/raw/`         | Armazena o dataset original, sem alterações.                                    |
| `data/processed/`   | Contém o dataset tratado, incluindo a variável `status_ambiental`.            |
| `notebooks/`        | Armazena o notebook desenvolvido e executado no Google Colab.                     |
| `outputs/graficos/` | Contém as visualizações exploratórias e as matrizes de confusão dos modelos. |
| `src/main.py`       | Script completo do pipeline Python, executado no VS Code.                         |
| `requirements.txt`  | Lista das bibliotecas necessárias para execução do projeto.                    |
| `README.md`         | Documentação do projeto, metodologia, resultados e instruções de execução.  |
| `.gitignore`        | Define arquivos e diretórios que não devem ser versionados no Git.              |

O projeto possui duas formas de execução: o notebook no **Google Colab**, utilizado durante o desenvolvimento e os experimentos, e o script `src/main.py` no **VS Code**, que consolida o pipeline de análise, tratamento, Feature Engineering e Machine Learning num mesmo arquivo de desenvolvimento em python.

## 11. Como executar no Google Colab

1. Abra o notebook `projeto_occupancy_detection.ipynb` no Google Colab.
2. No Google Drive, mantenha o CSV `occupancy_completo.csv` dentro da pasta `Meu Drive/machine-learning-occupancy-detection/`, conforme o caminho utilizado na **Seção 1.3** do notebook.
3. Execute a primeira célula de código. Caso alguma biblioteca não esteja disponível no ambiente, instale-a antes de continuar.
4. Execute a célula de carregamento (Seção 1.3) e autorize a montagem do Google Drive quando solicitada.
5. Execute as células na ordem numérica, das Seções **1 a 6**, sem pular as variáveis criadas em etapas anteriores.
6. Confira os gráficos na pasta existente `graficos/`, e o CSV final em `data/processed/occupancy_tratado.csv`.
7. A Seção 7 do notebook registra a interpretação e as conclusões, sem necessidade de novo treinamento.

Caminhos usados no Colab:

```python
BASE_DIR = Path('/content/drive/MyDrive/machine-learning-occupancy-detection')
CAMINHO_CSV = BASE_DIR / 'occupancy_completo.csv'
CAMINHO_GRAFICOS = BASE_DIR / 'graficos'
```

Se a pasta estiver em outro lugar no Drive, ajuste `BASE_DIR` e o caminho de exportação da **Seção 4.6**. A montagem do Drive é específica do Colab; não deve ser copiada literalmente para o VS Code.

## 12. Como executar no VS Code (Windows / PowerShell)

**Pré-requisito:** Python instalado e disponível no terminal do VS Code.

1. Abra no VS Code a pasta principal `machine-learning-occupancy-detection`.
2. Coloque a base de entrada em `data/raw/occupancy_completo.csv`, conforme o caminho definido ou a definir no `src/main.py` local.
3. Abra **Terminal → Novo Terminal**, no diretório principal do projeto.
4. Crie e ative um ambiente virtual e instale as dependências:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install pandas numpy matplotlib seaborn scikit-learn
```


5. **Depois de confirmar a integração das Seções 1 a 6 ao `src/main.py`**, execute a partir da raiz do projeto:

```powershell
python src/main.py
```

Ou, sem ativar o ambiente virtual:

```powershell
.\.venv\Scripts\python.exe src/main.py
```

6. Confira as mensagens do terminal e os arquivos gerados em `data/processed/` e `graficos/`.

**Diferenças de ambiente:** o notebook usa `drive.mount()` e `display()`; no VS Code a leitura deve utilizar caminhos locais e a apresentação de tabelas pode ser feita com `print()`/`to_string()`. Os cálculos, os limites da variável, os parâmetros dos modelos e as métricas permanecem os mesmos. 

## 13. Boas práticas adotadas

- **Separação entre dados de entrada e resultados:** base original preservada; dataset tratado exportado para `data/processed`.
- **Cópia do DataFrame antes dos tratamentos:** uso de `df_tratado = df.copy()` para não alterar o objeto de entrada.
- **Investigação antes de tratar:** nulos, duplicatas e outliers verificados antes de qualquer remoção; decisões justificadas.
- **Validações explícitas:** datas válidas, categorias permitidas, dimensões, ausência de nulos e integridade dos conjuntos de treino e teste.
- **Reprodutibilidade:** `random_state=42` nos procedimentos aleatórios documentados.
- **Estratificação:** preservação aproximada da distribuição de `Occupancy` nos conjuntos de treino e teste.
- **Pré-processamento por algoritmo:** padronização numérica para KNN e codificação adequada da variável categórica.
- **Uso de `Pipeline`:** ajuste do pré-processamento a partir do conjunto de treinamento, não do conjunto de teste.
- **Comparação por várias métricas:** análise de falsos negativos, além da acurácia, para considerar o impacto dos erros.
- **Documentação das limitações:** apresentação explícita do risco de vazamento de informação e da ausência de validação externa.

## 14. Melhorias futuras

- Reavaliar a seleção dos limites de `status_ambiental` usando **somente dados de treinamento** e comparar modelos **com e sem** essa nova variável.
- Avaliar uma divisão temporal e dados de períodos posteriores, para estimar melhor a generalização.
- Aplicar validação cruzada e busca de hiperparâmetros, separando adequadamente treino, validação e teste.
- Testar registros de diferentes estações, horários e condições ambientais.
- Incluir informações adicionais sobre funcionamento, luz natural, clima e equipamentos, se disponíveis e pertinentes.
- Avaliar probabilidades, custos de diferentes tipos de erro e critérios de decisão mais conservadores.
- Em um estudo posterior, integrar **medições reais de consumo energético** para investigar oportunidades de economia, sem presumir economia a partir da classificação de ocupação.

## 15. Conclusão

O projeto demonstrou um pipeline de classificação supervisionada aplicado a sensores ambientais, abrangendo exploração, tratamento, engenharia de atributos, pré-processamento e comparação de KNN e Árvore de Decisão. **O KNN obteve o melhor desempenho no experimento realizado**, com **99,29% de acurácia, 98,95% de recall e 10 falsos negativos** no conjunto de teste.

Os resultados são promissores como **exercício de análise preditiva de ocupação**, mas devem ser interpretados dentro das limitações do dataset e do procedimento experimental. A presença de pessoas não pode ser inferida com certeza, e a previsão de desocupação não determina, isoladamente, que iluminação ou climatização possam ser desligadas de forma segura.

---

**Fonte de referência da base:** [Occupancy Detection — UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/357/occupancy+detection). A atividade utilizou a versão consolidada fornecida no enunciado pelo professor já previamente concatenada para a elaboração deste projeto.
