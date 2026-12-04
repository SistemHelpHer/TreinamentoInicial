# HELPHER: DETECÇÃO DO GESTO UNIVERSAL DE AJUDA EM IMAGENS COM REDES NEURAIS CONVOLUCIONAIS

Maria Clara Pastor da Silva<sup>1</sup>; Camila Rocha Ribeiro<sup>2</sup>; Helena Vieira Nascimento<sup>3</sup>; Ana Paula Abrantes de Castro Shiguemori<sup>4</sup>

<sup>1</sup> Instituto Federal de Educação, Ciência e Tecnologia de São Paulo (IFSP), Campus Jacareí, c.pastor@aluno.ifsp.edu.br<br>
<sup>2</sup> Instituto Federal de Educação, Ciência e Tecnologia de São Paulo (IFSP), Campus Jacareí, ribeiro.camila1@aluno.ifsp.edu.br<br>
<sup>3</sup> Instituto Federal de Educação, Ciência e Tecnologia de São Paulo (IFSP), Campus Jacareí, helena.vieira@aluno.ifsp.edu.br<br>
<sup>4</sup> Instituto Federal de Educação, Ciência e Tecnologia de São Paulo (IFSP), Campus Jacareí, anapaula.acs@ifsp.edu.br<br>

**RESUMO**

A violência contra a mulher é um problema grave e subnotificado, e gestos silenciosos como o Gesto Universal de Ajuda (*Signal for Help*) só cumprem sua função quando alguém os percebe. Este trabalho desenvolve e compara duas redes neurais convolucionais, YOLO11n e YOLO11s, para detectar a mão que faz o gesto em imagens, como etapa de percepção do sistema HelpHer. Os dados são 6.333 quadros de 36 vídeos de um conjunto público do Kaggle, com caixas geradas automaticamente pelo MediaPipe Hands e divisão por vídeo em treino, validação e teste. As redes diferem apenas em tamanho (2,6 e 9,4 milhões de parâmetros). A YOLO11s obteve mAP@0,5 de 0,891 na validação e de 0,917 no teste, contra 0,863 e 0,854 da YOLO11n, e gerou ao menos uma detecção em 82% das imagens positivas do teste, com 18% de falsos alarmes nas negativas. A vantagem na validação é pequena, o teste tem apenas quatro vídeos e os rótulos são automáticos, por isso a diferença entre as redes deve ser lida com cautela. Nos erros inspecionados aparecem quadros escuros, ruidosos ou borrados e mãos erguidas sem o gesto completo, o que indica a necessidade de análise temporal.

**Palavras-chave:** Visão computacional; Detecção de objetos; YOLO; Redes neurais convolucionais; *Signal for Help*.

## 1 INTRODUÇÃO

A violência contra a mulher é um problema social grave e subnotificado, o que dificulta dimensionar sua real proporção e formular políticas públicas eficazes (Vasconcelos *et al.*, 2024). Para facilitar o pedido de socorro surgiram códigos visuais discretos, como o “X” na palma da mão do Programa Sinal Vermelho (Brasil, 2021) e o Gesto Universal de Ajuda (*Signal for Help*), feito com uma só mão em três movimentos: palma aberta, polegar dobrado sobre a palma e demais dedos fechados sobre o polegar (Canadian Women’s Foundation, 2025).

A efetividade desses sinais depende de que outra pessoa os perceba, e estudos sobre o gesto apontam falhas operacionais (Buccellato *et al.*, 2025). Técnicas de aprendizado profundo, porém, já identificam automaticamente eventos de interesse em câmeras de vigilância (Duong; Le; Hoang, 2023), e o HelpHer busca aplicar essa capacidade ao reconhecimento do gesto em ambientes monitorados.

O primeiro passo desse reconhecimento é localizar a mão que faz o gesto, etapa comum à análise inteligente de vídeo (Sultan *et al.*, 2023). Detectores convolucionais da família YOLO localizam objetos em uma única passagem pela rede (Redmon *et al.*, 2016) e podem ser ajustados a uma nova classe a partir de pesos pré-treinados na base COCO (Lin *et al.*, 2014). Para gerar as caixas de treino sem anotação manual, usa-se o MediaPipe Hands, que fornece 21 pontos de referência (*landmarks*) por mão (Zhang *et al.*, 2020) com boa concordância com padrões de referência (Wagh; Scott; Kraeutner, 2024).

Este trabalho trata somente da detecção da mão com o sinal em um único quadro; a interpretação do movimento não faz parte dele.

## 2 OBJETIVOS

O objetivo geral é desenvolver e avaliar um detector de objetos baseado em rede neural convolucional que localize a mão realizando o Gesto Universal de Ajuda em imagens de vídeo. A entrada do modelo é um quadro RGB e a saída são zero ou mais caixas delimitadoras da classe *signal_for_help*, cada uma com sua confiança. Os objetivos específicos são:

a) preparar os dados e dividi-los por vídeo em treino, validação e teste, justificando os tratamentos realizados;

b) treinar e comparar duas configurações da rede YOLO11 (YOLO11n e YOLO11s), alterando apenas a capacidade do modelo;

c) avaliar os resultados com métricas apropriadas e discutir os erros, a generalização e as limitações.

## 3 METODOLOGIA

### 3.1 Pipeline do experimento

O experimento segue as etapas da Figura 1, executadas em *notebooks* do Google Colab.

Figura 1: *Pipeline* do experimento de detecção do gesto.

![Figura 1](figura1_pipeline.png)

Fonte: Elaborado pelos autores (2026).

### 3.2 Formulação do problema

O problema é tratado como detecção de objetos com uma única classe, *signal_for_help*. A entrada é uma imagem redimensionada para 224 × 224 *pixels*, e a saída é o conjunto de caixas com a classe e a confiança, sem nenhuma caixa quando o sinal não está presente.

### 3.3 Dados

Os dados são de terceiros: o conjunto público SFH-Dataset (*Signal for Help, Hand Gesture Detection*), disponível no Kaggle (SHAFIQUE, [2023]), do qual foi usada a pasta de classificação. São 7.393 quadros de 36 vídeos, 5.632 rotulados como “Signal for Help” e 1.761 como “No Signal”. As imagens originais são, em sua maioria, verticais, de 1080 × 1920 *pixels*, com variação de iluminação, fundo, distância e número de pessoas, inclusive cenas em que a mão ocupa poucos *pixels*.

Os quadros foram carregados no Roboflow (https://universe.roboflow.com/marias-workspace-rq2au/helpher), e a versão 1 do projeto estica as imagens para 224 × 224. Essa versão separou 5.175 quadros para treino, 1.479 para validação e 739 para teste, e gerou três cópias aumentadas de cada quadro de treino (espelhamento horizontal, recorte com ampliação de até 20%, variação de brilho de até 24%, desfoque de movimento e ruído). Por isso a exportação traz 17.743 arquivos, e cerca de 70% dos quadros só existem em versão aumentada.

No mesmo projeto há um modelo de classificação ResNet18 treinado pela ferramenta do Roboflow (precisão de 98,4%, revocação de 97,8% e F1 de 98,1% no teste da própria ferramenta). Ele não faz parte da comparação deste trabalho: resolve outra tarefa e usou a divisão da versão 1, aparentemente feita por imagem, em que quadros muito parecidos podem estar no treino e no teste.

### 3.4 Preparação e divisão dos dados

O projeto original não tem caixas. Para cada quadro de “Signal for Help”, o MediaPipe Hands (uma mão por quadro, confiança mínima de 0,25) localiza os 21 *landmarks*. A caixa é o retângulo que os envolve, ampliado em cada lado em 10% da largura ou da altura da imagem, o que evita anotar milhares de imagens à mão, mas deixa a caixa maior que a mão. Manteve-se uma única cópia por quadro, para que versões do mesmo quadro não passem de um conjunto para outro: nas positivas, a primeira cópia em que a mão foi detectada; nas negativas, a primeira disponível, sem caixa. Os 1.060 quadros positivos em que nenhuma cópia teve a mão detectada foram descartados. Restaram 4.572 imagens positivas e 1.761 negativas, 6.333 no total. A caixa ocupa, na mediana, 11% da imagem (6,6% e 37% nos percentis 10 e 90). As imagens e caixas também foram enviadas a um projeto de detecção no Roboflow; o treino, porém, usa os arquivos gerados pelo próprio *notebook*.

A divisão do experimento foi refeita por vídeo, na proporção de 70%, 20% e 10% dos vídeos, com semente fixa, de modo que o teste mede o desempenho em vídeos não usados no treino. O treino tem 25 vídeos e 4.555 imagens (3.074 positivas e 1.481 negativas), a validação tem 7 vídeos e 1.169 imagens (1.051 e 118) e o teste tem 4 vídeos e 609 imagens (447 e 162). Como a validação tem poucas negativas, sua precisão diz pouco sobre falsos alarmes, o que motivou a análise por imagem no teste. O teste foi reservado para a avaliação final, e a escolha entre as configurações usou a validação.

### 3.5 Redes e configurações

Foi usada a rede convolucional YOLO11 (Jocher; Qiu, 2024), de estágio único, com pesos pré-treinados no COCO e ajuste fino para a classe *signal_for_help*. A configuração A usa a variante nano (YOLO11n, cerca de 2,6 milhões de parâmetros) e serve de linha de base, e a configuração B usa a variante *small* (YOLO11s, cerca de 9,4 milhões). A única alteração entre elas é a capacidade da rede, com mais canais e parâmetros. Os demais hiperparâmetros são idênticos: 30 épocas, imagens de 224 × 224, lote de 64, semente 0, otimizador AdamW escolhido automaticamente (taxa de aprendizado de 0,002 e momento de 0,9), aumento de dados padrão da Ultralytics no treino (mosaico, espelhamento horizontal e variação de cor, entre outros) e parada antecipada com paciência de 8 épocas, que não chegou a ser acionada; usaram-se os pesos da época escolhida automaticamente pelo desempenho na validação. A hipótese é que o modelo maior capture melhor mãos pequenas e fechadas, com maior risco de sobreajuste.

A implementação usa Python, OpenCV, MediaPipe, Ultralytics (versão 8.4.218) e Pandas no Google Colab, com GPU NVIDIA L4. O *notebook* de treino e avaliação está em https://colab.research.google.com/drive/1ketZOvKzCpHNpMZ60He_FoN5RDyv8jBB e o de preparação dos dados em https://colab.research.google.com/drive/1Wi1c8Zy0F_Aj75j08JfNmAsQZweEWGrj.

### 3.6 Métricas

Usam-se a precisão, P = VP / (VP + FP), a revocação, R = VP / (VP + FN), e o mAP com IoU de 0,5 (mAP@0,5) e com média entre 0,5 e 0,95 (mAP@0,5:0,95), na validação e, na avaliação final, no teste. No teste, mede-se também, por imagem e com limiar de confiança de 0,25, a proporção de positivas com ao menos uma detecção e a taxa de falso alarme (negativas com ao menos uma detecção). Essa análise por imagem não verifica a posição da caixa.

## 4 RESULTADOS E DISCUSSÕES

A Tabela 1 apresenta o desempenho das duas configurações na validação, usada para compará-las, e no teste, com quatro vídeos fora do treino.

Tabela 1: Desempenho das configurações A e B na validação e no teste.

| Configuração | Conjunto | Precisão | Revocação | mAP@0,5 | mAP@0,5:0,95 |
|---|---|---|---|---|---|
| A: YOLO11n | validação | 0,854 | 0,782 | 0,863 | 0,606 |
| A: YOLO11n | teste | 0,836 | 0,714 | 0,854 | 0,628 |
| B: YOLO11s | validação | 0,783 | 0,860 | 0,891 | 0,623 |
| B: YOLO11s | teste | 0,873 | 0,828 | 0,917 | 0,667 |

Fonte: Elaborado pelos autores (2026).

A configuração B (YOLO11s) foi escolhida por ter, na validação, mAP@0,5 (0,891 contra 0,863) e mAP@0,5:0,95 (0,623 contra 0,606) maiores. A margem é pequena: a YOLO11n chegou a mAP@0,5 de 0,892 na época 24, embora os pesos salvos dela sejam os da época 26. No teste, a vantagem de B apareceu nas duas medidas (0,917 contra 0,854 em mAP@0,5). Na validação, B teve revocação maior (0,860 contra 0,782) e precisão menor (0,783 contra 0,854). Com cerca de 3,6 vezes mais parâmetros, B teve tempo de inferência semelhante (0,7 contra 0,6 ms por imagem na GPU, medidos na validação ao fim do treino). A hipótese sobre mãos pequenas não pôde ser verificada, pois o desempenho não foi separado por tamanho da mão.

A Tabela 2 mostra a análise por imagem no teste, com 447 imagens positivas e 162 negativas.

Tabela 2: Análise por imagem no teste (limiar de confiança de 0,25).

| Configuração | Positivas com detecção | Proporção | Negativas com falso alarme | Taxa de falso alarme |
|---|---|---|---|---|
| A: YOLO11n | 335 de 447 | 0,749 | 35 de 162 | 0,216 |
| B: YOLO11s | 366 de 447 | 0,819 | 29 de 162 | 0,179 |

Fonte: Elaborado pelos autores (2026).

Os resultados devem ser lidos com cautela. O teste tem apenas quatro vídeos, as curvas de validação oscilam bastante entre épocas e foi usada uma única semente por configuração, de modo que a diferença entre A e B pode ser em parte acaso. O teste ter ficado acima da validação (0,917 contra 0,891 para B) sugere que esses quatro vídeos são mais fáceis, e não que o modelo generalize melhor. A configuração B foi treinada uma segunda vez, com a mesma semente e os mesmos hiperparâmetros, mas em outra GPU (NVIDIA T4 em vez de L4) e com outra versão da Ultralytics (8.4.225 em vez de 8.4.218). A validação deu mAP@0,5 de 0,912 e mAP@0,5:0,95 de 0,611, ainda acima dos valores de A (0,863 e 0,606), que não foi reexecutada. Já precisão e revocação se inverteram (0,904 e 0,762, contra 0,783 e 0,860). Os valores variam o bastante para desaconselhar conclusões finas a partir de uma única execução.

Para a análise de erros foram inspecionados os 12 primeiros exemplos de cada tipo, na ordem dos nomes dos arquivos, de um total de 81 positivas sem detecção e 29 negativas com falso alarme na configuração B. As positivas sem detecção inspecionadas vêm de duas cenas: uma ao entardecer, escura e com ruído, e outra com o braço diante de um armário, em parte borrada pelo movimento. Os 12 falsos alarmes são da mesma pessoa e cena, com a mão erguida de palma para a câmera, em alguns casos já com o polegar dobrado, e confiança de 0,26 a 0,90; em um deles a caixa está na parede. Parte desses erros pode ser ambiguidade do rótulo, pois o sinal é uma sequência (palma aberta, polegar dobrado e dedos fechados) e um único quadro nem sempre permite dizer se o gesto está sendo feito. Como a amostra é pequena e concentrada, ela não permite generalizar sobre todos os erros.

## 5 CONSIDERAÇÕES FINAIS

A YOLO11s obteve o melhor desempenho (mAP@0,5 de 0,891 na validação e de 0,917 no teste), por margem pequena na validação, mas ainda não detecta nada em cerca de 18% das imagens com sinal e gera alarme em cerca de 18% das imagens sem sinal, o que mostra que este detector de quadro único não basta para um alerta confiável. O objetivo de treinar, comparar e avaliar os modelos, com análise dos erros, foi alcançado; o próximo passo proposto para o HelpHer é decidir o alarme a partir de uma janela de vários quadros.

As limitações são: os rótulos gerados automaticamente, pois a avaliação mede a concordância com o MediaPipe, e não com um anotador humano; a margem ampla das caixas; a pré-anotação com uma única mão por quadro, que pode marcar a mão que não faz o gesto (nas amostras há caixas em mão parada ao lado do corpo); quadros de palma aberta nas duas classes; o descarte dos quadros em que o MediaPipe não achou a mão, que tende a excluir mãos difíceis; as imagens esticadas para 224 × 224; o número reduzido de vídeos; a divisão por vídeo, e não por pessoa, de modo que a mesma pessoa pode estar no treino e no teste; a presença de cópias aumentadas na validação e no teste; e a natureza sequencial do gesto. Como melhorias, sugerem-se anotação manual de uma amostra, mais vídeos e mais pessoas, várias sementes com validação cruzada e reconhecimento temporal do gesto.

## REFERÊNCIAS

BRASIL. Lei nº 14.188, de 28 de julho de 2021. Define o Programa de Cooperação Sinal Vermelho contra a Violência Doméstica como uma das medidas de enfrentamento da violência doméstica e familiar contra a mulher. Brasília, DF: Presidência da República, 2021. Disponível em: https://www.planalto.gov.br/ccivil_03/_ato2019-2022/2021/lei/l14188.htm. Acesso em: 3 set. 2026.

BUCCELLATO, F. *et al*. From detection to intervention: an end-to-end system for recognizing the “signal for help” gesture in real-time. **Intelligent Systems with Applications**, v. 26, p. 200536, 2025. DOI: https://doi.org/10.1016/j.iswa.2025.200536.

CANADIAN WOMEN’S FOUNDATION. **Signal for Help responder’s action guide**. Toronto: Canadian Women’s Foundation, 2025. Disponível em: https://canadianwomen.org/wp-content/uploads/2025/03/SFHR-Action-Guide_English_03.03.2025.pdf. Acesso em: 3 set. 2026.

DUONG, H.-T.; LE, V.-T.; HOANG, V. T. Deep learning-based anomaly detection in video surveillance: a survey. **Sensors**, v. 23, n. 11, p. 5024, 2023. DOI: https://doi.org/10.3390/s23115024.

JOCHER, G.; QIU, J. **Ultralytics YOLO11**. Versão 11.0.0. 2024. Disponível em: https://github.com/ultralytics/ultralytics. Acesso em: 25 nov. 2026.

LIN, T.-Y. *et al*. Microsoft COCO: common objects in context. *In*: FLEET, D. *et al*. (ed.). **Computer Vision: ECCV 2014**. Cham: Springer, 2014. p. 740-755. (Lecture Notes in Computer Science, v. 8693). DOI: https://doi.org/10.1007/978-3-319-10602-1_48.

REDMON, J. *et al*. You only look once: unified, real-time object detection. *In*: IEEE CONFERENCE ON COMPUTER VISION AND PATTERN RECOGNITION, 2016, Las Vegas. **Proceedings** [...]. Las Vegas: IEEE, 2016. p. 779-788. DOI: https://doi.org/10.1109/CVPR.2016.91.

SHAFIQUE, Umair. **SFH-Dataset**: signal for help, hand gesture detection. Kaggle, [2023]. Disponível em: https://www.kaggle.com/datasets/umairshafique/sfh-dataset. Acesso em: 2 dez. 2026.

SULTAN, M. *et al*. Intelligent video analytics for human action recognition: the state of knowledge. **Sensors**, v. 23, n. 9, p. 4258, 2023. DOI: https://doi.org/10.3390/s23094258.

VASCONCELOS, N. M. de *et al*. Subnotificação de violência contra as mulheres: uma análise de duas fontes de dados. **Ciência & Saúde Coletiva**, v. 29, e07732023, 2024. DOI: https://doi.org/10.1590/1413-812320242910.07732023.

WAGH, V. P.; SCOTT, M. W.; KRAEUTNER, S. N. Quantifying similarities between MediaPipe and a known standard for tracking 2D hand trajectories. **JMIR Formative Research**, v. 8, e56682, 2024. DOI: https://doi.org/10.2196/56682.

ZHANG, F. *et al*. **MediaPipe Hands**: on-device real-time hand tracking. arXiv preprint, arXiv:2006.10214, 2020. Disponível em: https://arxiv.org/abs/2006.10214. Acesso em: 18 set. 2026.
