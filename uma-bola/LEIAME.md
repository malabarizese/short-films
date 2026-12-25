# Uma bola: código-fonte

Curta vertical de 14,7 s (1080×1920, 30 fps) em laço, gerado inteiramente por código: imagem em C + Python, som sintetizado. Sem modelos de imagem, sem banco de sons.

Uma bola cai, dobra a cada batida até virar 256, entra em ondas, se reencontra no mesmo instante e volta a ser uma. A queda dessa última bola é a primeira batida do filme: por isso não há emenda.

## Arquivos
- `rt.c`: traçador de luz. Sol pela janela, sombra, luz rebatida, verniz, espelho, foco, desfoque de movimento, ar com poeira.
- `cena.py`: a física das batidas, a multiplicação, as ondas, a câmera e o pó. Tudo é função do tempo e se repete a cada 14,7 s.
- `render.py`: redução de ruído (Open Image Denoise), brilho de lente, cor e grão.
- `som.py`: batidas de borracha na madeira, uma nota por anel de bolas e o eco do salão, nos mesmos tempos da física.
- `filme.py`, `juntar.sh`: render em trechos e montagem.

## Como refazer
```sh
pip install numpy scipy opencv-python-headless pyoidn    # e ffmpeg
gcc -O3 -march=native -ffast-math -fno-finite-math-only -fopenmp -shared -fPIC rt.c -o rt.so -lm
python3 som.py
python3 filme.py previa && ./juntar.sh previa    # 270×480, poucos minutos
python3 filme.py && ./juntar.sh                  # final: cerca de 1h15 em 2 núcleos
```

## Como funcionam as ondas
As bolas ficam em 12 anéis. Em 6,86 s, o anel do centro bate 9 vezes, o seguinte 10, e assim até 20 no de fora. Como todos fazem um número inteiro de batidas, saem juntos, se desencontram em ondas e voltam a bater juntos no fim. A altura de cada bola sai do tempo entre as batidas: h = g·T²/8.
