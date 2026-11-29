# Totem de Satisfação Passiva

Reconhecimento de expressões faciais em tempo real, com webcam, usando uma CNN treinada na FER2013 e um pipeline de Processamento Digital de Imagens (PDI).

Trabalho final da disciplina de **Processamento Digital de Imagens** (UTFPR Apucarana, Prof. Fabio Irigon Pereira). O projeto estende o trabalho anterior de **Sistemas Inteligentes** (classificação de 5 emoções na FER2013) para uma aplicação em tempo real.

**Notebook de treino e experimentos (Google Colab):**
[abrir no Colab](https://colab.research.google.com/drive/1qp7Rbts0eUik_z9JKvK2-ulDICYtlIUr?usp=sharing)

---

## A ideia

Pesquisas de satisfação só medem quem decide responder. O totem mede quem passa pelo balcão de atendimento sem pedir nada ao cliente: a webcam lê a expressão, o sistema agrega o resultado e **nenhuma imagem é gravada ou enviada**. Todo o processamento é local.

| Princípio | Como o projeto trata |
|---|---|
| Passivo | O cliente não precisa apertar nenhum botão |
| Agregado | O interesse é o sentimento do atendimento, não a identidade da pessoa |
| Local | Inferência no próprio computador, sem nuvem |

---

## Emoções reconhecidas

`angry` · `happy` · `neutral` · `sad` · `surprise`

A ordem alfabética é a mesma usada no treino, então não a altere sem retreinar.

---

## Como funciona

```
webcam -> detecção do rosto (Haar cascade) -> recorte com margem
       -> escala de cinza -> (CLAHE e blur opcionais) -> resize 48x48
       -> CNN -> média móvel das probabilidades por rosto -> emoção na tela
```

Etapas de PDI usadas:

- **Detecção** de rostos com Haar cascade (`haarcascade_frontalface_default.xml`).
- **Recorte** da região do rosto com margem configurável.
- **Conversão** para escala de cinza e **redimensionamento** para 48x48 (`INTER_AREA`, comparável com `INTER_LINEAR`).
- **CLAHE** e **filtro gaussiano 3x3**, desligados por padrão e ativáveis em tempo real, porque o modelo foi treinado sem eles.
- **Suavização temporal**: média móvel das probabilidades de cada rosto rastreado, para a emoção não piscar de um quadro para o outro.

### Modelo

CNN sequencial em Keras: 3 blocos convolucionais (64, 128 e 256 filtros) com BatchNormalization, MaxPooling e Dropout, camada densa de 256 neurônios e saída softmax com 5 classes. Entrada 48x48x1, cerca de 3,5 milhões de parâmetros.

---

## Resultados

| Avaliação | Resultado |
|---|---|
| FER2013, 5 emoções (conjunto de teste) | **72,13%** de acurácia top-1 |

Observações:

- No treino original, o conjunto de teste também foi usado como validação, então o número pode estar levemente otimista.
- A FER2013 é uma base controlada. Fotos reais, com outra câmera e outra iluminação, tendem a ter acurácia menor, e esse é um dos motivos do pipeline de PDI.

---

## Estrutura do repositório

```
.
├── tempo_real.py          # demo em tempo real com webcam
├── fer2013_model.keras    # modelo treinado (veja a seção "Modelo treinado")
├── requirements.txt
└── README.md
```

O treinamento e os experimentos ficam no notebook do Colab linkado acima.

---

## Instalação

Requer **Python 3.10 a 3.13** e uma webcam.

```bash
# recomendado: ambiente virtual com caminho curto (no Windows, ex: C:\fer)
python -m venv venv

# windows
venv\Scripts\activate
# linux/mac
source venv/bin/activate

pip install -r requirements.txt
```

`requirements.txt`:

```
tensorflow==2.21.0
keras==3.15.1
opencv-python==4.14.0.94
numpy==2.3.2
```

> O `opencv-python` precisa ser **menor que 5** (versão 4.x). A série 5 não traz o `CascadeClassifier` e o script não roda.

### Modelo treinado

O arquivo `fer2013_model.keras` precisa estar **na mesma pasta do `tempo_real.py`**. Ele é gerado no notebook do Colab ao final do treino. Salve o arquivo no Google Drive pelo próprio notebook e baixe pelo Drive, porque o download direto do Colab costuma ser bloqueado pelo navegador.

O arquivo foi salvo com **Keras 3.13.2**, então precisa de Keras 3.13.2 ou mais novo.

---

## Uso

```bash
python tempo_real.py
```

| Tecla | Ação |
|---|---|
| `q` | Sair |
| `c` | Liga ou desliga o CLAHE |
| `g` | Liga ou desliga o desfoque gaussiano |

O canto inferior da janela mostra o FPS e o estado do CLAHE e do blur.

### Parâmetros

Ficam no começo do `tempo_real.py`:

| Constante | Padrão | Função |
|---|---|---|
| `CAM_INDEX` | `0` | Índice da webcam |
| `MARGEM` | `0.10` | Margem extra em volta da caixa do Haar |
| `MIN_FACE` | `80` | Tamanho mínimo do rosto, em pixels |
| `JANELA` | `8` | Quadros usados na média móvel |
| `DIST_MAX` | `80` | Distância máxima, em pixels, para associar um rosto ao anterior |
| `TTL` | `15` | Quadros sem ver um rosto até descartá-lo |
| `INTERP` | `INTER_AREA` | Interpolação do resize |
| `USAR_CLAHE` / `USAR_BLUR` | `False` | Estado inicial dos filtros |

---

## Problemas comuns

**`AttributeError: module 'cv2' has no attribute 'CascadeClassifier'`**
Veio o OpenCV 5. Corrija com:
```bash
pip uninstall opencv-python
pip install "opencv-python<5"
```

**`cv2.error: ... !empty()` com usuário do Windows com acento (ex: `C:\Users\João`)**
O OpenCV não abre arquivos em caminhos com acento. O `tempo_real.py` já contorna isso lendo o XML do Haar pelo Python e passando o conteúdo para o OpenCV em memória.

**Erro de import do TensorFlow ou Keras (`tensorflow.python.platform`) com Python da Microsoft Store**
O Python da Store tem problemas com caminhos longos. Instale o Python de python.org ou crie o ambiente virtual em um caminho curto, como `C:\fer`.

**Webcam não abre no Windows**
O script já usa o backend `CAP_DSHOW`. Se ainda assim não abrir, tente `CAM_INDEX = 1`.

**Lento no Windows**
O TensorFlow nativo no Windows roda só em CPU. Isso é suficiente para a demo, mas o FPS depende da máquina.

---

## Privacidade

- Nenhuma imagem é salva em disco.
- Nenhum dado sai do computador.
- A saída do sistema é a emoção estimada, sem identificação de pessoas.

Para coletar fotos de teste, peça consentimento a todos que aparecerem nelas.

---

## Equipe

- Guilherme Pança Franco
- Caio Vinícius Maciel Delgado
- Diogo Augusto Silvério Nascimento
- João Pedro Garcia Bronharo

UTFPR Apucarana · Processamento Digital de Imagens · Prof. Fabio Irigon Pereira
