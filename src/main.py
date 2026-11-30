# -*- coding: utf-8 -*-
"""Projeto Avaliativo — Integração de IA com Dados T1 — SCTEC / SENAI-SC
Predição de Ocupação de Ambientes — Occupancy Detection Dataset (UCI Machine Learning Repository)
Aluna: Natali Stoquera
Mentor: Felipe Rodrigues Souza
Conteúdo equivalente ao notebook do Google Colab:
1. Preparação do ambiente
2. Análise exploratória dos dados (EDA)
3. Limpeza e tratamento dos dados
4. Feature Engineering
5. Preparação dos dados para modelagem
6. Treinamento e avaliação dos modelos

Execute a partir da raiz do projeto: python src/main.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
)


def main():
    """Executa todas as etapas do projeto na ordem do Colab."""
    # ============================================================
    # 1. PREPARAÇÃO DO AMBIENTE
    # ============================================================

    # 1.1 Importação das bibliotecas
    # As bibliotecas foram importadas no início deste arquivo.

    # 1.2 Configurações visuais dos gráficos

    # Define o estilo visual dos gráficos
    sns.set_theme(style="whitegrid")

    # Define o tamanho padrão das figuras
    plt.rcParams["figure.figsize"] = (10, 5)


    # ============================================================
    # 1.3 CARREGAMENTO DA BASE DE DADOS
    # ============================================================

    # 1.3.1 Definição dos caminhos no VS Code
    # O arquivo main.py está localizado na pasta src/.
    BASE_DIR = Path(__file__).resolve().parent.parent

    # Reutiliza os diretórios já existentes no projeto, sem criar pastas de gráficos.
    CAMINHO_CSV = BASE_DIR / "data" / "raw" / "occupancy_completo.csv"
    CAMINHO_GRAFICOS = BASE_DIR / "outputs" / "graficos"

    if not CAMINHO_CSV.is_file():
        raise FileNotFoundError(f"Base de dados não encontrada: {CAMINHO_CSV}")

    if not CAMINHO_GRAFICOS.is_dir():
        raise FileNotFoundError(
            f"Pasta original de gráficos não encontrada: {CAMINHO_GRAFICOS}"
        )

    # 1.3.2 Leitura da base de dados
    df = pd.read_csv(CAMINHO_CSV)

    print("Base de dados carregada com sucesso!")


    # ============================================================
    # 2. ANÁLISE EXPLORATÓRIA DOS DADOS (EDA)
    # ============================================================

    # 2.1 Exploração inicial e estrutura dos dados

    print("\n" + "=" * 60)
    print("2.1 EXPLORAÇÃO INICIAL E ESTRUTURA DOS DADOS")
    print("=" * 60)

    # 2.1.1 Dimensões do dataset

    # O atributo shape retorna a quantidade de linhas e colunas
    print("\nDIMENSÕES DO DATASET:")
    print(f"Quantidade de linhas: {df.shape[0]}")
    print(f"Quantidade de colunas: {df.shape[1]}")

    # 2.1.2 Visualização das primeiras linhas

    # O método head() apresenta as 5 primeiras observações
    print("\nPRIMEIRAS 5 LINHAS:")
    print(df.head())

    # 2.1.3 Visualização das últimas linhas

    # O método tail() apresenta as 5 últimas observações
    print("\nÚLTIMAS 5 LINHAS:")
    print(df.tail())

    # 2.1.4 Identificação das colunas e tipos de dados

    # O atributo dtypes informa o tipo de cada variável
    print("\nTIPOS DE DADOS DAS COLUNAS:")
    print(df.dtypes)

    # 2.1.5 Informações gerais do DataFrame

    # O método info() apresenta estrutura, tipos e valores não nulos
    print("\nINFORMAÇÕES GERAIS DO DATAFRAME:")
    df.info()

    # 2.1.6 Estatísticas descritivas

    # O método describe() apresenta estatísticas das colunas numéricas
    print("\nESTATÍSTICAS DESCRITIVAS:")
    print(df.describe())


    # ============================================================
    # 2.2 DIAGNÓSTICO INICIAL DA QUALIDADE DOS DADOS
    # ============================================================

    print("\n" + "=" * 60)
    print("2.2 DIAGNÓSTICO INICIAL DA QUALIDADE DOS DADOS")
    print("=" * 60)

    # 2.2.1 Verificação de valores nulos

    # Identifica a quantidade de valores ausentes em cada coluna
    print("\nVALORES NULOS POR COLUNA:")
    print(df.isnull().sum())

    # Calcula o percentual de valores ausentes por coluna
    print("\nPERCENTUAL DE VALORES NULOS:")
    print((df.isnull().sum() / len(df) * 100).round(2))

    # 2.2.2 Verificação de linhas duplicadas

    # Identifica a quantidade de linhas totalmente duplicadas
    duplicatas = df.duplicated().sum()

    print("\nREGISTROS DUPLICADOS:")
    print(f"Quantidade de linhas duplicadas: {duplicatas}")

    # Calcula o percentual de duplicatas em relação ao total
    percentual_duplicatas = (duplicatas / len(df)) * 100

    print(f"Percentual de duplicatas: {percentual_duplicatas:.2f}%")


    # ============================================================
    # 2.3 VISUALIZAÇÕES EXPLORATÓRIAS
    # ============================================================

    print("\n" + "=" * 60)
    print("2.3 VISUALIZAÇÕES EXPLORATÓRIAS")
    print("=" * 60)

    # 2.3.1 Histogramas das variáveis ambientais

    print("\n2.3.1 DISTRIBUIÇÃO DAS VARIÁVEIS AMBIENTAIS")

    # Seleciona as cinco variáveis ambientais numéricas
    variaveis_ambientais = [
        "Temperature",
        "Humidity",
        "Light",
        "CO2",
        "HumidityRatio"
    ]

    # Cria uma figura com duas linhas e três colunas
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))

    # Percorre as variáveis e cria um histograma para cada uma
    for ax, coluna in zip(axes.flat, variaveis_ambientais):
        sns.histplot(data=df, x=coluna, bins=30, ax=ax, color="steelblue")

        ax.set_title(f"Distribuição de {coluna}")
        ax.set_xlabel(coluna)
        ax.set_ylabel("Frequência")

    # Remove o sexto espaço, que não será utilizado
    fig.delaxes(axes.flat[-1])

    # Define o título geral dos histogramas
    fig.suptitle(
        "Distribuição das Variáveis Ambientais",
        fontsize=15,
        fontweight="bold"
    )

    # Organiza os espaços entre os gráficos
    plt.tight_layout()

    # Salva os histogramas em PNG
    plt.savefig(
        CAMINHO_GRAFICOS / "01_distribuicao_variaveis_ambientais.png",
        dpi=300,
        bbox_inches="tight"
    )

    # Exibe os histogramas
    plt.show()

    # 2.3.2 Distribuição da variável alvo Occupancy

    print("\n2.3.2 DISTRIBUIÇÃO DA VARIÁVEL ALVO")

    # Calcula a quantidade de registros por classe
    contagem_occupancy = df["Occupancy"].value_counts().sort_index()

    # Calcula o percentual de registros por classe
    percentual_occupancy = (
        df["Occupancy"].value_counts(normalize=True).sort_index() * 100
    )

    # Cria o gráfico de barras
    plt.figure(figsize=(9, 6))

    ax = sns.countplot(
        data=df,
        x="Occupancy",
        order=[0, 1],
        color="steelblue"
    )

    # Adiciona quantidade e percentual acima de cada barra
    for i, quantidade in enumerate(contagem_occupancy):
        percentual = percentual_occupancy.iloc[i]

        ax.annotate(
            f"{quantidade:,} ({percentual:.1f}%)",
            xy=(i, quantidade),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            fontsize=11,
            fontweight="bold"
        )

    # Define títulos e rótulos
    plt.title(
        "Distribuição da Ocupação dos Ambientes",
        fontsize=14,
        fontweight="bold"
    )

    plt.xlabel("Classificação da Ocupação")
    plt.ylabel("Quantidade de Registros")

    # Identifica o significado das classes
    plt.xticks(
        [0, 1],
        ["0 - Desocupado", "1 - Ocupado"]
    )

    # Reserva espaço para os valores acima das barras
    plt.ylim(0, contagem_occupancy.max() * 1.15)

    plt.tight_layout()

    # Salva o gráfico de ocupação em PNG
    plt.savefig(
        CAMINHO_GRAFICOS / "02_distribuicao_occupancy.png",
        dpi=300,
        bbox_inches="tight"
    )

    # Exibe o gráfico
    plt.show()

    # 2.3.3 Mapa de calor das correlações de Pearson

    print("\n2.3.3 CORRELAÇÃO ENTRE AS VARIÁVEIS NUMÉRICAS")

    # Seleciona apenas as colunas numéricas
    df_numerico = df.select_dtypes(include="number")

    # Calcula a matriz de correlação de Pearson
    correlacao = df_numerico.corr(method="pearson")

    # Cria o mapa de calor
    plt.figure(figsize=(10, 7))

    sns.heatmap(
        correlacao,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        vmin=-1,
        vmax=1
    )

    # Define o título do gráfico
    plt.title(
        "Matriz de Correlação de Pearson",
        fontsize=14,
        fontweight="bold"
    )

    plt.tight_layout()

    # Salva o mapa de calor em PNG
    plt.savefig(
        CAMINHO_GRAFICOS / "03_matriz_correlacao_pearson.png",
        dpi=300,
        bbox_inches="tight"
    )

    # Exibe o gráfico
    plt.show()

    # 2.3.4 Confirmação dos arquivos gerados

    print("\nGRÁFICOS SALVOS COM SUCESSO!")
    print(f"Diretório de saída: {CAMINHO_GRAFICOS}")


    # ============================================================
    # 3. LIMPEZA E TRATAMENTO DOS DADOS (DATA PREP)
    # ============================================================

    # 3.1 Avaliação da necessidade de tratamentos

    # Conforme diagnóstico realizado na seção 2.2:
    # - Não foram identificados valores nulos.
    # - Não foram identificadas linhas integralmente duplicadas.
    #
    # Decisão:
    # Não realizar imputação por média ou mediana.
    # Não remover registros por duplicidade.
    # Preservar as observações originais.


    # ============================================================
    # 3.2 CONVERSÃO E VALIDAÇÃO DA COLUNA DE DATA
    # ============================================================

    print("\n" + "=" * 60)
    print("3.2 CONVERSÃO E VALIDAÇÃO DA COLUNA DE DATA")
    print("=" * 60)


    # 3.2.1 Criação de uma cópia para preparação dos dados

    # Preserva o DataFrame original sem alterações
    df_tratado = df.copy()

    print(f"\nRegistros na base original: {len(df)}")
    print(f"Registros na base preparada: {len(df_tratado)}")


    # 3.2.2 Conversão da coluna date para datetime

    # Converte os valores de texto para data e hora
    # Valores que não puderem ser convertidos serão identificados como NaT
    df_tratado["date"] = pd.to_datetime(
        df_tratado["date"],
        format="%Y-%m-%d %H:%M:%S",
        errors="coerce"
    )


    # 3.2.3 Validação da conversão

    # Conta os valores que não puderam ser convertidos
    datas_invalidas = df_tratado["date"].isnull().sum()

    print(f"\nDatas inválidas após a conversão: {datas_invalidas}")

    # Exibe o tipo da coluna após o tratamento
    print("\nTipo de dado da coluna date:")
    print(df_tratado["date"].dtype)

    # Apresenta uma amostra das datas convertidas
    print("\nPrimeiras 5 datas convertidas:")
    print(df_tratado["date"].head())


    # 3.2.4 Verificação do resultado da conversão

    # Interrompe a execução caso existam datas inválidas
    if datas_invalidas > 0:
        raise ValueError(
            "Foram identificadas datas inválidas. "
            "Verifique os registros antes de continuar."
        )

    print("\nConversão da coluna date concluída com sucesso!")


    # ============================================================
    # 3.3 INVESTIGAÇÃO DE OUTLIERS
    # ============================================================

    print("\n" + "=" * 60)
    print("3.3 INVESTIGAÇÃO DE OUTLIERS")
    print("=" * 60)


    # 3.3.1 Seleção das variáveis ambientais

    # Seleciona as cinco variáveis numéricas para investigação
    variaveis_ambientais = [
        "Temperature",
        "Humidity",
        "Light",
        "CO2",
        "HumidityRatio"
    ]


    # 3.3.2 Construção dos boxplots

    # Cria uma figura com cinco gráficos lado a lado
    fig, axes = plt.subplots(1, 5, figsize=(20, 6))

    # Percorre cada variável e constrói seu boxplot
    for i, coluna in enumerate(variaveis_ambientais):

        sns.boxplot(
            y=df_tratado[coluna],
            ax=axes[i]
        )

        # Define o título e o rótulo do eixo vertical
        axes[i].set_title(f"Boxplot - {coluna}")
        axes[i].set_ylabel(coluna)


    # 3.3.3 Configurações visuais

    # Define o título geral dos gráficos
    fig.suptitle(
        "Investigação de Outliers nas Variáveis Ambientais",
        fontsize=15,
        fontweight="bold"
    )

    # Ajusta os espaços para evitar sobreposição
    plt.tight_layout()


    # 3.3.4 Salvamento dos boxplots

    # Utiliza o caminho definido na seção 1.3
    plt.savefig(
        CAMINHO_GRAFICOS / "04_boxplots_variaveis_ambientais.png",
        dpi=300,
        bbox_inches="tight"
    )

    # Exibe os gráficos
    plt.show()


    # 3.3.5 Confirmação do salvamento

    print("\nBoxplots gerados e salvos com sucesso!")
    print(f"Diretório de saída: {CAMINHO_GRAFICOS}")


    # ============================================================
    # 3.4 INVESTIGAÇÃO DOS OUTLIERS POR CLASSE DE OCUPAÇÃO
    # ============================================================

    print("\n" + "=" * 60)
    print("3.4 INVESTIGAÇÃO DOS OUTLIERS POR CLASSE DE OCUPAÇÃO")
    print("=" * 60)


    # 3.4.1 Definição das variáveis ambientais

    # Utiliza as cinco variáveis já investigadas nos boxplots
    variaveis_ambientais = [
        "Temperature",
        "Humidity",
        "Light",
        "CO2",
        "HumidityRatio"
    ]

    # Lista que armazenará os resultados da investigação
    resultados_outliers = []


    # 3.4.2 Identificação dos outliers pelo método IQR

    for coluna in variaveis_ambientais:

        # Calcula o primeiro e o terceiro quartil
        q1 = df_tratado[coluna].quantile(0.25)
        q3 = df_tratado[coluna].quantile(0.75)

        # Calcula o intervalo interquartil
        iqr = q3 - q1

        # Define os limites para identificar possíveis outliers
        limite_inferior = q1 - 1.5 * iqr
        limite_superior = q3 + 1.5 * iqr

        # Identifica os registros fora dos limites
        mascara_outliers = (
            (df_tratado[coluna] < limite_inferior)
            | (df_tratado[coluna] > limite_superior)
        )

        # Seleciona somente os registros identificados
        df_outliers = df_tratado.loc[mascara_outliers]

        # Calcula a quantidade total de outliers
        total_outliers = len(df_outliers)

        # Verifica a quantidade por classe de ocupação
        outliers_vazio = (df_outliers["Occupancy"] == 0).sum()
        outliers_ocupado = (df_outliers["Occupancy"] == 1).sum()

        # Calcula o total de registros de cada classe na base
        total_vazio = (df_tratado["Occupancy"] == 0).sum()
        total_ocupado = (df_tratado["Occupancy"] == 1).sum()

        # Calcula o percentual de outliers dentro de cada classe
        percentual_vazio = (outliers_vazio / total_vazio) * 100
        percentual_ocupado = (outliers_ocupado / total_ocupado) * 100

        # Armazena os resultados da variável analisada
        resultados_outliers.append({
            "Variavel": coluna,
            "Total_Outliers": total_outliers,
            "Outliers_Vazio": outliers_vazio,
            "Outliers_Ocupado": outliers_ocupado,
            "Perc_Vazio": percentual_vazio,
            "Perc_Ocupado": percentual_ocupado
        })


    # 3.4.3 Organização dos resultados em um DataFrame

    # Transforma a lista de resultados em uma tabela Pandas
    df_resultados_outliers = pd.DataFrame(resultados_outliers)

    # Exibe a tabela com os percentuais arredondados
    print("\nRESULTADOS DA INVESTIGAÇÃO:")
    print(
        df_resultados_outliers.round(2).to_string(index=False)
    )


    # 3.4.4 Construção do gráfico comparativo

    # Seleciona os percentuais de outliers por classe
    df_grafico = df_resultados_outliers.set_index("Variavel")[
        ["Perc_Vazio", "Perc_Ocupado"]
    ]

    # Renomeia as colunas para facilitar a leitura da legenda
    df_grafico = df_grafico.rename(columns={
        "Perc_Vazio": "Desocupado (0)",
        "Perc_Ocupado": "Ocupado (1)"
    })

    # Cria um gráfico de barras comparativas
    ax = df_grafico.plot(
        kind="bar",
        figsize=(12, 6),
        rot=0
    )

    # Define os títulos e rótulos
    plt.title(
        "Percentual de Outliers por Classe de Ocupação",
        fontsize=14,
        fontweight="bold"
    )

    plt.xlabel("Variáveis Ambientais")
    plt.ylabel("Percentual de Outliers na Classe (%)")

    plt.legend(title="Occupancy")

    # Adiciona uma linha de grade horizontal
    plt.grid(axis="y", alpha=0.3)

    # Ajusta os espaços da figura
    plt.tight_layout()


    # 3.4.5 Salvamento do gráfico

    plt.savefig(
        CAMINHO_GRAFICOS / "05_outliers_por_classe_occupancy.png",
        dpi=300,
        bbox_inches="tight"
    )

    # Exibe o gráfico
    plt.show()


    # 3.4.6 Confirmação

    print("\nInvestigação complementar concluída!")
    print("Nenhum registro foi removido ou alterado.")
    print(f"Gráfico salvo em: {CAMINHO_GRAFICOS}")


    # ============================================================
    # 3.5 VALIDAÇÃO FINAL DOS DADOS
    # ============================================================

    print("\n" + "=" * 60)
    print("3.5 VALIDAÇÃO FINAL DOS DADOS")
    print("=" * 60)


    # 3.5.1 Conferência das dimensões

    # Compara a quantidade de registros antes e depois da preparação
    print("\nDIMENSÕES DA BASE:")

    print(f"Base original: {df.shape[0]} linhas e {df.shape[1]} colunas")
    print(
        f"Base preparada: {df_tratado.shape[0]} linhas "
        f"e {df_tratado.shape[1]} colunas"
    )


    # 3.5.2 Conferência dos tipos de dados

    # Verifica os tipos das colunas após a conversão de date
    print("\nTIPOS DE DADOS APÓS A PREPARAÇÃO:")
    print(df_tratado.dtypes)


    # 3.5.3 Conferência da integridade dos dados

    # Verifica se surgiram valores ausentes após a conversão
    print("\nTOTAL DE VALORES NULOS:")
    print(df_tratado.isnull().sum().sum())

    # Verifica a quantidade de registros preservados
    registros_removidos = len(df) - len(df_tratado)

    print(f"\nRegistros removidos: {registros_removidos}")


    # 3.5.4 Resultado da validação

    # Confirma a preservação dos registros e ausência de nulos
    if (
        registros_removidos == 0
        and df_tratado.isnull().sum().sum() == 0
    ):
        print("\nValidação final concluída com sucesso!")
        print("Base preparada para a próxima etapa: Feature Engineering.")
    else:
        print("\nATENÇÃO: foram identificadas alterações na integridade.")
        print("Verifique os resultados antes de continuar.")


    # ============================================================
    # 4. FEATURE ENGINEERING
    # ============================================================


    # 4.1 - Testes de transformações matemáticas

    df_testes = df_tratado.copy()

    # Criação temporária das variáveis.
    df_testes["Light_x_Temperature"] = (
        df_testes["Light"] * df_testes["Temperature"]
    )

    df_testes["CO2_x_Temperature"] = (
        df_testes["CO2"] * df_testes["Temperature"]
    )

    df_testes["CO2_div_Light"] = (
        df_testes["CO2"] / (df_testes["Light"] + 1)
    )

    # Comparação das correlações.
    transformacoes = {
        "Light_x_Temperature": "Light",
        "CO2_x_Temperature": "CO2",
        "CO2_div_Light": "Light"
    }

    resultados = []

    for nova_variavel, sensor_original in transformacoes.items():

        resultados.append({
            "Transformação": nova_variavel,
            "Correlação com Occupancy": df_testes[
                nova_variavel
            ].corr(df_testes["Occupancy"]),
            "Correlação com sensor original": df_testes[
                nova_variavel
            ].corr(df_testes[sensor_original])
        })

    print(pd.DataFrame(resultados).round(3).to_string(index=False))


    # 4.2 - Intervalos dos sensores por ocupação

    sensores = [
        "Temperature",
        "Humidity",
        "Light",
        "CO2",
        "HumidityRatio"
    ]

    df_desocupado = df_tratado[df_tratado["Occupancy"] == 0]
    df_ocupado = df_tratado[df_tratado["Occupancy"] == 1]

    print(f"Desocupados: {len(df_desocupado)}")
    print(f"Ocupados: {len(df_ocupado)}")

    estatisticas = ["Mínimo", "Q1 (25%)", "Mediana", "Q3 (75%)", "Máximo"]

    for sensor in sensores:

        tabela = pd.DataFrame({
            "Desocupado (0)": [
                df_desocupado[sensor].min(),
                df_desocupado[sensor].quantile(0.25),
                df_desocupado[sensor].median(),
                df_desocupado[sensor].quantile(0.75),
                df_desocupado[sensor].max()
            ],
            "Ocupado (1)": [
                df_ocupado[sensor].min(),
                df_ocupado[sensor].quantile(0.25),
                df_ocupado[sensor].median(),
                df_ocupado[sensor].quantile(0.75),
                df_ocupado[sensor].max()
            ]
        }, index=estatisticas)

        print(f"\nSENSOR: {sensor}")
        print(tabela.round(4).to_string())


    # 4.3 - Análise dos resultados e escolha da transformação
    # As transformações matemáticas apresentaram redundância.
    # A variável status_ambiental utiliza os sinais de luz, CO2 e temperatura.
    # Seus limites foram escolhidos na análise exploratória do Colab.



    # 4.4 - Criação da variável condicional

    # Limites definidos na investigação.
    LIMITE_LUZ = 433.00
    LIMITE_CO2_BAIXO = 654.4375
    LIMITE_CO2_ALTO = 763.4667
    LIMITE_TEMP_ALTA = 21.50

    # Status 0: luminosidade e CO2 baixos.
    possivel_desocupacao = (
        (df_tratado["Light"] < LIMITE_LUZ)
        & (df_tratado["CO2"] < LIMITE_CO2_BAIXO)
    )

    # Sinais associados à ocupação.
    luz_alta = df_tratado["Light"] >= LIMITE_LUZ
    co2_alto = df_tratado["CO2"] >= LIMITE_CO2_ALTO
    temp_alta = df_tratado["Temperature"] >= LIMITE_TEMP_ALTA

    # Conta quantos sensores indicam ocupação.
    qtd_sinais_ocupacao = (
        luz_alta.astype(int)
        + co2_alto.astype(int)
        + temp_alta.astype(int)
    )

    # Status 1: pelo menos dois sinais de ocupação.
    possivel_ocupacao = qtd_sinais_ocupacao >= 2

    # Criação da nova coluna.
    # 0 = Possivelmente desocupada
    # 1 = Possivelmente ocupada
    # 2 = Indeterminado
    df_tratado["status_ambiental"] = np.select(
        [possivel_desocupacao, possivel_ocupacao],
        [0, 1],
        default=2
    )

    print("Variável 'status_ambiental' criada.")


    # 4.5 - Validação da variável condicional

    print("VALIDAÇÃO DA TRANSFORMAÇÃO\n")

    # Dimensões do DataFrame.
    print("Dimensões:", df_tratado.shape)

    # Verificação de valores nulos.
    print(
        "Nulos em status_ambiental:",
        df_tratado["status_ambiental"].isna().sum()
    )

    # Verificação das categorias.
    valores_validos = df_tratado["status_ambiental"].isin([0, 1, 2]).all()
    print("Categorias válidas:", valores_validos)

    # Quantidade de registros por categoria.
    resumo = (
        df_tratado["status_ambiental"]
        .value_counts()
        .reindex([0, 1, 2], fill_value=0)
        .reset_index()
    )

    resumo.columns = ["Status", "Quantidade"]

    resumo["Descrição"] = resumo["Status"].map({
        0: "Possivelmente desocupada",
        1: "Possivelmente ocupada",
        2: "Indeterminado"
    })

    resumo["Percentual (%)"] = (
        resumo["Quantidade"] / len(df_tratado) * 100
    ).round(2)

    print(resumo[[
        "Status", "Descrição", "Quantidade", "Percentual (%)"
    ]].to_string(index=False))

    # Confirmação da integridade.
    assert len(df_tratado) == 20560, "Quantidade de registros alterada."
    assert df_tratado["status_ambiental"].notna().all(), "Existem nulos."
    assert valores_validos, "Foram encontrados status inválidos."

    print("\nTransformação validada.")


    # ============================================================
    # 4.6 EXPORTAÇÃO DOS DADOS TRATADOS
    # ============================================================

    # Utiliza a pasta data/processed do projeto local.
    pasta_saida = BASE_DIR / "data" / "processed"
    pasta_saida.mkdir(parents=True, exist_ok=True)

    caminho_arquivo = pasta_saida / "occupancy_tratado.csv"

    # Exporta a base completa com a variável status_ambiental.
    df_tratado.to_csv(
        caminho_arquivo,
        index=False,
        encoding="utf-8-sig"
    )

    print("\nEXPORTAÇÃO DOS DADOS TRATADOS")
    print(f"Arquivo: {caminho_arquivo.name}")
    print(f"Registros: {len(df_tratado)}")
    print(f"Colunas: {df_tratado.shape[1]}")
    print(f"Salvo com sucesso: {caminho_arquivo.is_file()}")
    print(f"\nLocalização: {caminho_arquivo}")


    # ============================================================
    # 5. PREPARAÇÃO DOS DADOS PARA MODELAGEM
    # ============================================================


    # ============================================================
    # 5.1 DEFINIÇÃO DAS VARIÁVEIS
    # ============================================================

    # Variáveis numéricas dos sensores.
    variaveis_numericas = [
        "Temperature",
        "Humidity",
        "Light",
        "CO2",
        "HumidityRatio"
    ]

    # Variável categórica criada no Feature Engineering.
    variaveis_categoricas = ["status_ambiental"]

    # Conjunto completo das variáveis preditoras.
    variaveis_preditoras = (
        variaveis_numericas + variaveis_categoricas
    )

    # X contém as informações usadas para prever a ocupação.
    X = df_tratado[variaveis_preditoras].copy()

    # y contém a ocupação real que queremos prever.
    y = df_tratado["Occupancy"].copy()

    print("Variáveis preditoras (X):")
    print(X.columns.tolist())

    print("\nVariável-alvo (y):", y.name)

    print("\nDimensões:")
    print("X:", X.shape)
    print("y:", y.shape)


    # ============================================================
    # 5.2 DIVISÃO DOS DADOS EM TREINO E TESTE
    # ============================================================

    from sklearn.model_selection import train_test_split

    # Divide os dados aleatoriamente:
    # 80% para treinamento e 20% para teste.
    #
    # random_state=42: permite reproduzir a divisão.
    # stratify=y: preserva a proporção das classes.

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    # Resumo da divisão.

    resumo_divisao = pd.DataFrame({
        "Conjunto": ["Treinamento", "Teste"],
        "Registros": [len(X_train), len(X_test)],
        "Percentual (%)": [
            len(X_train) / len(X) * 100,
            len(X_test) / len(X) * 100
        ]
    })

    print("DIVISÃO DOS DADOS")
    print(resumo_divisao.to_string(index=False))


    # ============================================================
    # 5.3 PREPARAÇÃO DAS VARIÁVEIS
    # ============================================================

    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import StandardScaler, OneHotEncoder

    # Variáveis definidas anteriormente na Seção 5.1:
    # variaveis_numericas
    # variaveis_categoricas


    # Pré-processamento para KNN:
    # padroniza os sensores e codifica status_ambiental.

    preprocessador_knn = ColumnTransformer(
        transformers=[
            ("numericas", StandardScaler(), variaveis_numericas),
            (
                "categorica",
                OneHotEncoder(
                    categories=[[0, 1, 2]],
                    handle_unknown="ignore",
                    sparse_output=False
                ),
                variaveis_categoricas
            )
        ]
    )


    # Pré-processamento para Árvore de Decisão:
    # mantém os sensores originais e codifica status_ambiental.

    preprocessador_arvore = ColumnTransformer(
        transformers=[
            ("numericas", "passthrough", variaveis_numericas),
            (
                "categorica",
                OneHotEncoder(
                    categories=[[0, 1, 2]],
                    handle_unknown="ignore",
                    sparse_output=False
                ),
                variaveis_categoricas
            )
        ]
    )

    print("Pré-processadores configurados com sucesso.")
    print("O ajuste será realizado durante o treinamento.")


    # ============================================================
    # 5.4 VALIDAÇÃO DOS CONJUNTOS
    # ============================================================

    # 1. Dimensões dos conjuntos.

    resumo_conjuntos = pd.DataFrame({
        "Conjunto": ["X_train", "X_test", "y_train", "y_test"],
        "Registros": [
            len(X_train),
            len(X_test),
            len(y_train),
            len(y_test)
        ]
    })

    print("1. DIMENSÕES DOS CONJUNTOS")
    print(resumo_conjuntos.to_string(index=False))


    # 2. Valores nulos.

    resumo_nulos = pd.DataFrame({
        "Conjunto": ["Treinamento", "Teste"],
        "Nulos em X": [
            X_train.isna().sum().sum(),
            X_test.isna().sum().sum()
        ],
        "Nulos em y": [
            y_train.isna().sum(),
            y_test.isna().sum()
        ]
    })

    print("\n2. VALORES NULOS")
    print(resumo_nulos.to_string(index=False))


    # 3. Distribuição das classes.

    distribuicao = pd.DataFrame({
        "Ocupação": ["0 - Desocupado", "1 - Ocupado"],
        "Treino": [
            (y_train == 0).sum(),
            (y_train == 1).sum()
        ],
        "Teste": [
            (y_test == 0).sum(),
            (y_test == 1).sum()
        ],
        "Treino (%)": [
            (y_train == 0).mean() * 100,
            (y_train == 1).mean() * 100
        ],
        "Teste (%)": [
            (y_test == 0).mean() * 100,
            (y_test == 1).mean() * 100
        ]
    })

    print("\n3. DISTRIBUIÇÃO DA OCUPAÇÃO")
    print(distribuicao.round(2).to_string(index=False))


    # 4. Verificações finais de integridade.

    assert len(X_train) == len(y_train)
    assert len(X_test) == len(y_test)

    assert len(X_train) + len(X_test) == len(df_tratado)

    assert X_train.isna().sum().sum() == 0
    assert X_test.isna().sum().sum() == 0

    assert y_train.isna().sum() == 0
    assert y_test.isna().sum() == 0

    assert set(y_train.unique()) == {0, 1}
    assert set(y_test.unique()) == {0, 1}

    print("\n4. VALIDAÇÃO FINAL")
    print("Integridade dos conjuntos: OK")
    print("Dados preparados para a modelagem.")


    # ============================================================
    # 6. TREINAMENTO E AVALIAÇÃO DOS MODELOS
    # ============================================================


    # ============================================================
    # 6.1 TREINAMENTO DO MODELO KNN
    # ============================================================

    from sklearn.pipeline import Pipeline
    from sklearn.neighbors import KNeighborsClassifier

    # Cria o pipeline com pré-processamento e modelo.
    modelo_knn = Pipeline(steps=[
        ("preprocessamento", preprocessador_knn),
        ("classificador", KNeighborsClassifier(n_neighbors=5))
    ])

    # Ajusta o pré-processamento e treina o KNN
    # utilizando somente os dados de treinamento.
    modelo_knn.fit(X_train, y_train)

    # Realiza previsões no conjunto de teste.
    y_pred_knn = modelo_knn.predict(X_test)

    print("Modelo KNN treinado com sucesso.")
    print(f"Previsões realizadas: {len(y_pred_knn)}")


    # ============================================================
    # 6.2 TREINAMENTO DO MODELO ÁRVORE DE DECISÃO
    # ============================================================

    from sklearn.tree import DecisionTreeClassifier

    # Cria o pipeline com pré-processamento e modelo.
    modelo_arvore = Pipeline(steps=[
        ("preprocessamento", preprocessador_arvore),
        ("classificador", DecisionTreeClassifier(
            max_depth=5,
            random_state=42
        ))
    ])

    # Treina o modelo utilizando os dados de treinamento.
    modelo_arvore.fit(X_train, y_train)

    # Realiza previsões no conjunto de teste.
    y_pred_arvore = modelo_arvore.predict(X_test)

    print("Modelo Árvore de Decisão treinado com sucesso.")
    print(f"Previsões realizadas: {len(y_pred_arvore)}")


    # ============================================================
    # 6.3 AVALIAÇÃO INICIAL DOS MODELOS
    # ============================================================

    from sklearn.metrics import (
        accuracy_score,
        precision_score,
        recall_score,
        f1_score,
        confusion_matrix
    )

    # Organiza os modelos e suas previsões.
    previsoes = {
        "KNN": y_pred_knn,
        "Árvore de Decisão": y_pred_arvore
    }

    resultados = []

    for nome, y_pred in previsoes.items():

        # Matriz de confusão na ordem das classes 0 e 1.
        tn, fp, fn, tp = confusion_matrix(
            y_test, y_pred, labels=[0, 1]
        ).ravel()

        resultados.append({
            "Modelo": nome,
            "Acurácia (%)": accuracy_score(y_test, y_pred) * 100,
            "Precisão (%)": precision_score(
                y_test, y_pred, zero_division=0
            ) * 100,
            "Recall (%)": recall_score(
                y_test, y_pred, zero_division=0
            ) * 100,
            "F1-score (%)": f1_score(
                y_test, y_pred, zero_division=0
            ) * 100,
            "Falsos negativos": fn,
            "Falsos positivos": fp
        })

    # Exibe uma tabela comparativa.
    df_resultados = pd.DataFrame(resultados)

    print("COMPARAÇÃO INICIAL DOS MODELOS")
    print(df_resultados.round(2).to_string(index=False))


    # ============================================================
    # 6.4 MATRIZES DE CONFUSÃO
    # ============================================================

    # Utiliza a pasta outputs/graficos já existente no projeto.
    modelos_previsoes = {
        "KNN": {
            "previsoes": y_pred_knn,
            "arquivo": "matriz_confusao_knn.png"
        },
        "Árvore de Decisão": {
            "previsoes": y_pred_arvore,
            "arquivo": "matriz_confusao_arvore_decisao.png"
        }
    }

    # Gera, salva e exibe uma matriz para cada algoritmo.
    for nome, dados in modelos_previsoes.items():
        fig, ax = plt.subplots(figsize=(6, 5))

        ConfusionMatrixDisplay.from_predictions(
            y_test,
            dados["previsoes"],
            labels=[0, 1],
            display_labels=["Desocupado", "Ocupado"],
            cmap="Blues",
            values_format="d",
            ax=ax
        )

        ax.set_title(f"Matriz de Confusão - {nome}")
        fig.tight_layout()

        caminho_grafico = CAMINHO_GRAFICOS / dados["arquivo"]
        fig.savefig(caminho_grafico, dpi=150, bbox_inches="tight")

        plt.show()
        plt.close(fig)
        print(f"Gráfico salvo: {dados['arquivo']}")

    print("\nVALIDAÇÃO DOS GRÁFICOS")
    for dados in modelos_previsoes.values():
        caminho_grafico = CAMINHO_GRAFICOS / dados["arquivo"]
        print(f"{dados['arquivo']}: {caminho_grafico.is_file()}")

    print(f"\nPasta de gráficos: {CAMINHO_GRAFICOS}")


    # ============================================================
    # 6.5 COMPARAÇÃO E SELEÇÃO DO MODELO
    # ============================================================

    # Conclusão exploratória conforme as métricas da Seção 6.3.
    # A interpretação detalhada permanece documentada no notebook.
    melhor_modelo = df_resultados.sort_values(
        by="Acurácia (%)", ascending=False
    ).iloc[0]["Modelo"]

    print("\n6.5 COMPARAÇÃO E SELEÇÃO DO MODELO")
    print(f"Melhor acurácia no teste: {melhor_modelo}")
    print("A avaliação é exploratória e não valida desligamento automático.")


if __name__ == "__main__":
    main()
