"""Análise offline de um arquivo de áudio com a mesma cadeia de PDS do modo em tempo real.

Uso: python offline.py gravacoes/violao_E2_01.wav [--metodo hibrido] [--N 2048] [--sem-filtro]
Gera <arquivo>_analise.csv (uma linha por bloco de 64 ms) e <arquivo>_analise.png (forma de onda, f0 e cents).
"""
import argparse
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.io import wavfile

from pds import Afinador


def ler_audio(caminho):
    """Lê um arquivo de áudio como mono, normalizado para pico 1. Formatos que não são WAV passam pelo ffmpeg."""
    caminho = Path(caminho)
    if caminho.suffix.lower() != ".wav":
        tmp = Path(tempfile.mkdtemp()) / "convertido.wav"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(caminho), "-ac", "1", str(tmp)], check=True)
        caminho = tmp
    fs, x = wavfile.read(caminho)
    x = x.astype(float)
    if x.ndim > 1:
        x = x.mean(axis=1)
    return fs, x / (np.max(np.abs(x)) + 1e-12)


def analisar(caminho, metodo="hibrido", N=2048, limiar=-50, filtro=True):
    """Percorre o arquivo em passos de 64 ms, como no tempo real, e devolve (fs, sinal, tabela de blocos)."""
    fs, x = ler_audio(caminho)
    af = Afinador(N=N, metodo=metodo, limiar_db=limiar, filtro=filtro)
    hop = int(round(fs * 0.064))
    jan = af.amostras_necessarias(fs)
    inicio = af.amostras_necessarias(fs, completo=False)
    linhas = []
    for i in range(inicio, len(x) + 1, hop):
        r = af.processar(x[max(0, i - jan):i], fs)
        linhas.append({"t_s": i / fs, "estado": r["estado"], "nota": r.get("nota"), "f0_hz": r.get("f0", 0.0),
                       "f0_estavel_hz": r.get("f0_estavel", 0.0), "cents": r.get("cents", 0.0),
                       "classe": r.get("classe"), "clareza": r.get("clareza", 0.0), "rms_db": r["rms_db"]})
    return fs, x, pd.DataFrame(linhas)


def grafico(fs, x, df, saida, titulo):
    """Salva a figura com forma de onda, f0 estimada e desvio em cents ao longo do tempo."""
    fig, axs = plt.subplots(3, 1, figsize=(9, 7), sharex=True)
    t = np.arange(len(x)) / fs
    axs[0].plot(t, x, lw=0.4, color="#555")
    axs[0].set_ylabel("Amplitude")
    notas = df[df.estado == "nota"]
    axs[1].plot(notas.t_s, notas.f0_estavel_hz, ".", ms=3, color="#1f77b4")
    axs[1].set_ylabel("f0 (Hz)")
    axs[1].set_yscale("log")
    axs[2].plot(notas.t_s, notas.cents, ".", ms=3, color="#d62728")
    axs[2].axhspan(-5, 5, color="#2ca02c", alpha=0.15)
    axs[2].set_ylim(-50, 50)
    axs[2].set_ylabel("Desvio (cents)")
    axs[2].set_xlabel("Tempo (s)")
    for a in axs:
        a.grid(alpha=0.3)
    for _, r in notas.iloc[::max(1, len(notas) // 12)].iterrows():
        axs[1].annotate(r.nota, (r.t_s, r.f0_estavel_hz), fontsize=7, xytext=(0, 5), textcoords="offset points")
    axs[0].set_title(titulo)
    fig.tight_layout()
    fig.savefig(saida, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arquivo")
    p.add_argument("--metodo", default="hibrido", choices=["hibrido", "autocorrelacao", "fft"])
    p.add_argument("--N", type=int, default=2048)
    p.add_argument("--limiar", type=float, default=-50)
    p.add_argument("--sem-filtro", action="store_true")
    a = p.parse_args()
    fs, x, df = analisar(a.arquivo, a.metodo, a.N, a.limiar, not a.sem_filtro)
    base = Path(a.arquivo).with_suffix("")
    df.to_csv(f"{base}_analise.csv", index=False, sep=";", decimal=",")
    grafico(fs, x, df, f"{base}_analise.png", f"{Path(a.arquivo).name} — método {a.metodo}")
    notas = df[df.estado == "nota"]
    if len(notas):
        print(notas.groupby("nota").agg(blocos=("cents", "size"), cents_medio=("cents", "mean"),
                                        cents_desvio=("cents", "std")).sort_values("blocos", ascending=False).head(10))
    print(f"arquivos gerados: {base}_analise.csv e {base}_analise.png")
