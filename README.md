# Classificação de Bactérias com CNN

Esta é uma rede neural convolucional que classifica imagens de microscopia de duas espécies de bactérias — *Lactobacillus jensenii* e *Staphylococcus aureus* — a partir do dataset [DIBaS](https://doctoral.matinf.uj.edu.pl/database/dibas/), atingindo **98,9% de acurácia** no conjunto de validação.

![Python](https://img.shields.io/badge/Python-3.10-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-orange)
![OpenCV](https://img.shields.io/badge/OpenCV-Processamento%20de%20Imagem-green)
![Status](https://img.shields.io/badge/Status-Conclu%C3%ADdo-brightgreen)

---

## Visão Geral

Este projeto constrói um pipeline completo de classificação de imagens para identificação de espécies bacterianas a partir de imagens digitais de microscopia. Ele cobre todo o fluxo: download dos dados brutos, segmentação das células bacterianas em relação ao fundo, construção de um pipeline `tf.data` com augmentation, treinamento de uma CNN customizada e avaliação de desempenho com métricas de classificação padrão.

A tarefa é um problema de classificação binária:
- **0** → *Lactobacillus jensenii*
- **1** → *Staphylococcus aureus*

## Dataset

As imagens são originárias do **DIBaS (Digital Image of Bacteria Species)**, um dataset público de imagens de microscopia bacteriana usado em pesquisas acadêmicas sobre identificação automática de espécies. As imagens originais estão no formato `.tif` e foram convertidas para `.png` para o processamento.

> **Nota sobre nomenclatura:** o nome científico correto da espécie é *Lactobacillus jensenii*. O dataset DIBaS usa a grafia `jehnsennii`, e por isso os nomes de pasta gerados pelo notebook (seção "Estrutura do Projeto" abaixo) seguem essa mesma grafia do dataset.

## Pipeline

1. **Aquisição dos dados** — download e descompactação dos arquivos de imagem de cada espécie diretamente do repositório do DIBaS.
2. **Conversão de formato** — conversão em lote das imagens `.tif` para `.png` usando ImageMagick.
3. **Segmentação** — isolamento das células bacterianas em relação ao fundo usando transformações de espaço de cor (YCrCb), separação de canais, borramento com filtro de mediana e limiarização com OpenCV e scikit-image (`label`, `regionprops`).
4. **Montagem do dataset** — imagens carregadas em um `tf.data.Dataset` via `image_dataset_from_directory`, com divisão 80/20 entre treino e validação (imagens em 180×180, batch size 128).
5. **Data augmentation** — flips horizontais e rotações aleatórias aplicados dinamicamente para melhorar a generalização.
6. **Otimização de performance** — prefetching com `AUTOTUNE` para evitar gargalos de I/O durante o treinamento.

## Arquitetura do Modelo

Uma CNN customizada construída com `tf.keras.Sequential`, usando blocos convolucionais empilhados seguidos de pooling global e uma camada densa de classificação:

- 3 blocos `Conv2D` (32 → 64 → 128 filtros), cada um com `BatchNormalization` e `MaxPooling2D`
- `GlobalAveragePooling2D`
- Camadas `Dense` + `Dropout` para a cabeça de classificação

**Configuração de treino:**
- Treinamento padrão com Keras, 25 épocas
- **Callbacks:** `EarlyStopping` (patience 5, restaura os melhores pesos), `ReduceLROnPlateau` (fator 0.2, patience 3), `ModelCheckpoint` (salva o melhor modelo conforme `val_accuracy`)
- **Monitoramento:** logs no TensorBoard (curvas de loss/acurácia por época)

## Resultados

Avaliado no conjunto de validação:

| Métrica | Valor |
|---|---|
| Acurácia | **98,88%** |
| Precisão (macro) | 98,88% |
| Sensibilidade/Recall (macro) | 98,88% |
| Especificidade | 98,88% |

Matriz de confusão:
![Matriz de Confusão](assets/confusion_matrix.png)

Gráfico da Acurácia dos dados de validação e treino:
![Gráfico Acurácia](assets/accuracy_and_loss.png)

## Tecnologias

- **TensorFlow / Keras** — construção, treinamento e callbacks do modelo
- **OpenCV & scikit-image** — segmentação e pré-processamento de imagem
- **NumPy / scikit-learn** — métricas (acurácia, precisão, recall, matriz de confusão)
- **Matplotlib** — visualização
- **TensorBoard** — monitoramento do treinamento
- **Google Colab** — ambiente de desenvolvimento

## Estrutura do Projeto

```
.
├── CNN_bacteria.ipynb        # Notebook principal (preparo de dados + CNN + avaliação)
├── README.md
├── .gitignore
└── assets/
    ├── confusion_matrix.png
    └── accuracy_and_loss.png
```

Ao rodar o notebook, será criada localmente a pasta `Bacteria/`, com a seguinte estrutura:

```
Bacteria/
├── Lactobacillus_jehnsennii/          # imagens originais baixadas
├── Staphylococcus_aureus/              # imagens originais baixadas
├── Lactobacillus_jehnsennii_filt/      # bactérias recortadas após a segmentação
├── Staphylococcus_aureus_filt/         # bactérias recortadas após a segmentação
├── processed_image/
│   ├── processed_image_lactobacillus/  # imagens filtradas por tamanho, prontas para o treino
│   └── processed_image_stacoccus/      # imagens filtradas por tamanho, prontas para o treino
└── Rede_treinada/                      # checkpoints do modelo salvo
```

Essa pasta não é versionada no repositório — veja o `.gitignore`

## Como Executar

Este notebook foi construído para o ambiente **Google Colab** e depende de alguns comandos específicos de shell/Colab (`!wget`, `!unzip`, `!apt-get`, `google.colab.files`). Para executá-lo:

1. Abra o `CNN_bacteria.ipynb` no Google Colab (Configure o ambiente de execução com a GPU T4).
2. Rode a célula de setup para instalar as dependências (`tensorflow`, `opencv-python`, `scikit-image`, `scikit-learn`, `matplotlib`, `pillow`).
3. Rode as células de download e segmentação para montar a estrutura de diretórios `Bacteria/`.
4. Rode a seção de treino da CNN (montagem do dataset → augmentation → modelo → treinamento).
5. Rode as células de avaliação para reproduzir as métricas e as matrizes de confusão.

## Possíveis Melhorias

- Tornar os critérios de segmentação (Filtro de tamanho em bytes e kernel do blur) adaptáveis para cada novo dataset.
- Testar transfer learning (ex: MobileNetV2, EfficientNet) como baseline de comparação.
- Documentar/validar a técnica em um segundo dataset de bactérias diferente do DIBaS.

## Autor: Mark Melo Martins

Desenvolvido como projeto pessoal, inspirado por um problema real observado no laboratório e para estudar princípios de processamento de imagem, desenvolvimento e treinamento de CNNs.

[Linkedin](https://www.linkedin.com/in/mark-martins-32253b2a9/) · [Medium](https://medium.com/@m4rk.amazing)