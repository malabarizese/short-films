"""Renderiza o filme (1080x1920, 30 fps) em trechos e retoma de onde parou.
  python3 filme.py            um processo com todos os núcleos
  python3 filme.py previa     270x480, poucos minutos
Vários processos podem rodar juntos: cada um pega os trechos livres."""
import os, sys, subprocess
import render as r
from cena import FPS, NF
PREVIA = 'previa' in sys.argv; W, H = (270, 480) if PREVIA else (1080, 1920); PASTA = 'previa' if PREVIA else 'trechos'; PASSO = 9
os.makedirs(PASTA, exist_ok=True); r.prepara(4096 if PREVIA else 8192, 4096 if PREVIA else 8192)
for k in range(0, NF, PASSO):
    f = f'{PASTA}/s{k:04d}.mp4'
    if os.path.exists(f): continue
    try: os.close(os.open(f'{PASTA}/{k:04d}.trava', os.O_CREAT | os.O_EXCL))
    except FileExistsError: continue
    p = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-', '-vf', 'scale=out_color_matrix=bt709:out_range=tv', '-c:v', 'libx264', '-crf', '15', '-tune', 'grain', '-pix_fmt', 'yuv420p', '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709', f'{PASTA}/tmp{k:04d}.mp4'], stdin=subprocess.PIPE)
    for n in range(k, min(k + PASSO, NF)):
        t = n / FPS; p.stdin.write(r.quadro(n, W, H, 4 if PREVIA else 12 if t < 5 or t > 13.6 else 8).tobytes())
    p.stdin.close(); assert p.wait() == 0; os.rename(f'{PASTA}/tmp{k:04d}.mp4', f); print(k, flush=True)
