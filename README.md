<div align="center">

<img src="assets/logo.png" alt="Logo do HelpHer" width="420">

# HelpHer - Detecção do Gesto Universal de Ajuda em imagens

**Um gesto silencioso só ajuda se alguém o enxergar.**<br>
Detector da mão que faz o *Signal for Help*, com redes neurais convolucionais (YOLO11).

![Python](https://img.shields.io/badge/Python-A81D5B?style=for-the-badge&logo=python&logoColor=white) ![YOLO11](https://img.shields.io/badge/YOLO11-E0286F?style=for-the-badge) ![MediaPipe](https://img.shields.io/badge/MediaPipe-A81D5B?style=for-the-badge&logo=mediapipe&logoColor=white) ![Roboflow](https://img.shields.io/badge/Roboflow-E0286F?style=for-the-badge&logo=roboflow&logoColor=white) ![Google Colab](https://img.shields.io/badge/Google_Colab-A81D5B?style=for-the-badge&logo=googlecolab&logoColor=white)

[🎬 **Vídeo**](https://drive.google.com/drive/folders/1LYkftSFXlaXJRN-p6lhJPOEEp514uPwt?usp=sharing) · [📄 **Resumo expandido**](resumo/Resumo_Expandido_HelpHer.pdf) · [🖥️ **Slides**](slides/HelpHer_slides.pdf) · [📓 **Notebook**](https://colab.research.google.com/drive/1ketZOvKzCpHNpMZ60He_FoN5RDyv8jBB?usp=sharing) · [🗂️ **Dados**](https://universe.roboflow.com/marias-workspace-rq2au/helpher)

</div>

> [!WARNING]
> Este é um estudo acadêmico. O detector **não está pronto para uso real** como sistema de alerta.

## ✋ O gesto

<div align="center">

| 1️⃣ | 2️⃣ | 3️⃣ |
|:---:|:---:|:---:|
| **Palma aberta** | **Polegar dobrado** sobre a palma | **Dedos fechados** sobre o polegar |

</div>

## 📊 Em números

<div align="center">

| 🎞️ Vídeos | 🖼️ Imagens usadas | 🎯 mAP@0,5 no teste | 🔎 Positivas detectadas no teste |
|:---:|:---:|:---:|:---:|
| **36** | **6.333** | **0,917** | **81,9%** |

<sub>Resultados da configuração B (YOLO11s). O teste tem apenas 4 vídeos.</sub>

</div>

## 👩‍💻 Quem fez

<div align="center">

| **Maria Clara**<br>Pastor da Silva | **Camila**<br>Rocha Ribeiro | **Helena**<br>Vieira Nascimento |
|:---:|:---:|:---:|

Trabalho final da matéria de **Inteligência Computacional** · Análise e Desenvolvimento de Sistemas · IFSP Campus Jacareí<br>
Professora **Ana Paula Abrantes de Castro Shiguemori**

</div>

## 🔗 Links

| O quê | Link |
|---|---|
| Notebook de treino e avaliação | [Google Colab](https://colab.research.google.com/drive/1ketZOvKzCpHNpMZ60He_FoN5RDyv8jBB?usp=sharing) |
| Notebook de preparação dos dados | [Google Colab](https://colab.research.google.com/drive/1Wi1c8Zy0F_Aj75j08JfNmAsQZweEWGrj?usp=sharing) |
| Dados no Roboflow | [Projeto HelpHer](https://universe.roboflow.com/marias-workspace-rq2au/helpher) |
| Conjunto de dados original | [SFH-Dataset (Kaggle)](https://www.kaggle.com/datasets/umairshafique/sfh-dataset) |
| Resumo expandido | [PDF](resumo/Resumo_Expandido_HelpHer.pdf) |
| Slides | [PDF](slides/HelpHer_slides.pdf) |
| Vídeo de apresentação | [Vídeo de Apresentação](https://drive.google.com/drive/folders/1LYkftSFXlaXJRN-p6lhJPOEEp514uPwt?usp=sharing) |

## 🧩 Problema

O gesto é feito com uma só mão em três movimentos: palma aberta, polegar dobrado sobre a palma e dedos fechados sobre o polegar. Ele só funciona se alguém o perceber. Este trabalho trata da primeira etapa dessa percepção: localizar a mão que faz o sinal em **um único quadro**.

- **Tarefa:** detecção de objetos, com uma classe (`signal_for_help`)
- **Entrada:** imagem RGB redimensionada para 224 × 224
- **Saída:** zero ou mais caixas delimitadoras, cada uma com sua confiança

## 🗃️ Dados

- 7.393 quadros de 36 vídeos do SFH-Dataset: 5.632 com o sinal e 1.761 sem o sinal.
- Caixas geradas automaticamente com o MediaPipe Hands (21 pontos da mão), com margem de 10% da imagem em cada lado.
- Uma cópia por quadro; 1.060 quadros com sinal descartados porque a mão não foi detectada.
- Total usado: 6.333 imagens (4.572 positivas e 1.761 negativas).
- Divisão **por vídeo**, com semente fixa:

| Conjunto | Vídeos | Imagens | Positivas | Negativas |
|---|---|---|---|---|
| Treino | 25 | 4.555 | 3.074 | 1.481 |
| Validação | 7 | 1.169 | 1.051 | 118 |
| Teste | 4 | 609 | 447 | 162 |

## 🧠 Método

![Pipeline do experimento](resumo/figura1_pipeline.png)

Duas configurações, alterando **apenas o tamanho da rede**:

| Configuração | Modelo | Parâmetros |
|---|---|---|
| A (linha de base) | YOLO11n | ~2,6 milhões |
| B | YOLO11s | ~9,4 milhões |

Iguais nas duas: pesos pré-treinados no COCO, 30 épocas, imagens de 224, lote de 64, semente 0, AdamW (taxa 0,002 e momento 0,9), paciência 8 e aumento de dados padrão da Ultralytics.

## 🏆 Resultados

| Configuração | Conjunto | Precisão | Revocação | mAP@0,5 | mAP@0,5:0,95 |
|---|---|---|---|---|---|
| A: YOLO11n | validação | 0,854 | 0,782 | 0,863 | 0,606 |
| A: YOLO11n | teste | 0,836 | 0,714 | 0,854 | 0,628 |
| **B: YOLO11s** | validação | 0,783 | 0,860 | 0,891 | 0,623 |
| **B: YOLO11s** | teste | 0,873 | 0,828 | 0,917 | 0,667 |

A configuração B foi escolhida pela validação, **por uma margem pequena**.

Análise por imagem no teste (confiança mínima de 0,25; não verifica a posição da caixa):

| Configuração | Positivas com detecção | Negativas com falso alarme |
|---|---|---|
| A | 335 de 447 (74,9%) | 35 de 162 (21,6%) |
| B | 366 de 447 (81,9%) | 29 de 162 (17,9%) |

## ⚠️ Limitações

- Rótulos automáticos: a avaliação mede a concordância com o MediaPipe, não com um anotador humano.
- Caixas maiores que a mão; o MediaPipe pode ter marcado a mão que não faz o gesto.
- Palma aberta aparece em imagens com e sem o sinal.
- Poucos vídeos, uma semente por configuração e divisão por vídeo, não por pessoa.
- Há cópias com aumento de dados na validação e no teste.
- Um único quadro não representa o gesto, que é uma sequência de movimentos.

**Próximo passo proposto:** decidir o alarme a partir de uma janela de vários quadros.

## ▶️ Como reproduzir

1. Abra o notebook de treino no Google Colab e salve uma cópia no seu Drive.
2. Selecione um ambiente de execução com GPU (os resultados acima vieram de uma NVIDIA L4).
3. Crie o secret `ROBOFLOW_API_KEY` com a sua chave do Roboflow.
4. Execute as células em ordem.

As bibliotecas não têm versão fixada (o treino do relatório usou Ultralytics 8.4.218), então os números podem variar um pouco. **Não é preciso rodar o notebook de preparação** para treinar, e a última célula dele envia imagens ao Roboflow.

Os pesos treinados não estão neste repositório.

### Sobre o modelo no Roboflow

O projeto do Roboflow tem um modelo de **classificação** ResNet18, treinado pela própria plataforma. Ele **não faz parte** dos resultados acima: resolve outra tarefa e usou outra divisão dos dados.

## 📁 Estrutura

```
├── README.md
├── assets/      # logo do projeto
├── notebooks/   # notebooks (.ipynb) e links do Colab
├── resumo/      # resumo expandido (PDF) e figura do pipeline
└── slides/      # slides da apresentação
```

## 💜 Créditos

- Dados: SHAFIQUE, Umair. *SFH-Dataset: signal for help, hand gesture detection*. Kaggle. Licença informada na página: Open Database / Database Contents.
- Ferramentas: Python, Google Colab, Roboflow, MediaPipe, Ultralytics YOLO11, OpenCV, Pandas e Matplotlib.

---

<div align="center">

<img src="assets/logo.png" alt="HelpHer" width="140">

<sub>Código sob licença <a href="LICENSE">Apache 2.0</a>. Os dados seguem a licença do conjunto original.</sub>

</div>
