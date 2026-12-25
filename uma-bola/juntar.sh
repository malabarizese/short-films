#!/bin/sh
# Junta os trechos com o som. Uso: ./juntar.sh [trechos|previa]
P=${1:-trechos}; for f in "$P"/s*.mp4; do echo "file '$f'"; done > lista.txt
ffmpeg -v error -y -f concat -safe 0 -i lista.txt -i som.wav -map 0:v -map 1:a -c:v copy -c:a aac -b:a 256k -movflags +faststart uma-bola.mp4
