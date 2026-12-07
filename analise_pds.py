"""Análises teóricas de PDS que justificam os parâmetros: filtros, aliasing, janelas e modelo de erro.

Uso: python analise_pds.py [--analises 1,2,3,4]  (a análise 4 usa a tabela do teste 1 do avaliacao.py)
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import signal

from pds import (projetar_filtro_rede, aplicar_filtro, remover_dc, estimar_hibrido, estimar_autocorrelacao,
                 interp_parabolica, pico_refinado)
from sinais import FS_ENTRADA, nota_para_freq, tom, somar_ruido_snr

PASTA = Path(__file__).parent / "resultados"
TAB = PASTA / "tabelas"
FIG = PASTA / "figuras"
FS = 8000
N = 2048
NOTAS = list(range(36, 85))

plt.rcParams.update({"figure.dpi": 120, "savefig.dpi": 200, "font.size": 10, "axes.grid": True, "grid.alpha": 0.3})


def salvar(df, nome):
    """Salva a tabela em resultados/tabelas (CSV com ; e vírgula decimal) e a imprime."""
    df.to_csv(TAB / f"{nome}.csv", index=False, sep=";", decimal=",", float_format="%.4f")
    print(f"\n[{nome}]\n" + df.to_string(index=False, float_format=lambda v: f"{v:.4g}"))


def cents(f_est, f_ref):
    """Erro em cents de f_est em relação a f_ref."""
    return 1200 * np.log2(f_est / f_ref) if f_est > 0 else np.nan


def resumo_erros(e):
    """RMSE, erro máximo e taxa de falhas (|erro| > 50 cents)."""
    e = np.asarray(e, dtype=float)
    falha = np.isnan(e) | (np.abs(e) > 50)
    ok = e[~falha]
    return {"rmse_cents": np.sqrt(np.mean(ok ** 2)) if len(ok) else np.nan,
            "erro_max_cents": np.abs(ok).max() if len(ok) else np.nan, "falhas_%": 100 * falha.mean()}


def fir_decimacao(fator=6):
    """FIR passa-baixas de decimação equivalente ao do resample_poly (janela de Kaiser, beta = 5)."""
    return signal.firwin(2 * 10 * fator + 1, 1 / fator, window=("kaiser", 5.0))


def medir_fir(h, fs, fp=3200, fr=4800):
    """Ripple na banda passante e atenuação na banda de rejeição do FIR."""
    w, H = signal.freqz(h, 1, worN=16384, fs=fs)
    mag = 20 * np.log10(np.abs(H) + 1e-15)
    return np.ptp(mag[w <= fp]), -mag[w >= fr].max(), fr


def analise1():
    """Análise 1: filtro de decimação FIR x IIR elíptico (magnitude, fase, atraso de grupo, custo) e aliasing sem filtro."""
    fator = 6
    h = fir_decimacao(fator)
    rp_fir, rs_fir, ws_fir = medir_fir(h, FS_ENTRADA)
    rp_iir = max(rp_fir, 0.03)
    ordem, wn = signal.ellipord(3200, ws_fir, rp_iir, rs_fir, fs=FS_ENTRADA)
    sos_iir = signal.ellip(ordem, rp_iir, rs_fir, wn, fs=FS_ENTRADA, output="sos")
    w, Hf = signal.freqz(h, 1, worN=8192, fs=FS_ENTRADA)
    _, Hi = signal.sosfreqz(sos_iir, worN=8192, fs=FS_ENTRADA)
    _, gd_f = signal.group_delay((h, 1), w=w, fs=FS_ENTRADA)
    b_i, a_i = signal.sos2tf(sos_iir)
    gd_i = -np.gradient(np.unwrap(np.angle(Hi)), 2 * np.pi * w / FS_ENTRADA)
    imp = np.zeros(200)
    imp[0] = 1
    hi_imp = signal.sosfilt(sos_iir, imp)

    banda_mus = (w >= 60) & (w <= 1100)
    banda_util = (w >= 60) & (w <= 3200)
    linhas = [
        {"filtro": "FIR (janela de Kaiser, usado no resample_poly)", "ordem": len(h) - 1, "coeficientes": len(h),
         "mult_por_amostra_saida": len(h), "fase_linear": "sim",
         "ripple_banda_passante_dB": rp_fir, "atenuacao_rejeicao_dB": rs_fir, "borda_rejeicao_Hz": ws_fir,
         "atraso_grupo_medio_ms": 1000 * gd_f[banda_util].mean() / FS_ENTRADA,
         "variacao_atraso_60_1100Hz_ms": 1000 * np.ptp(gd_f[banda_mus]) / FS_ENTRADA,
         "variacao_atraso_60_3200Hz_ms": 1000 * np.ptp(gd_f[banda_util]) / FS_ENTRADA},
        {"filtro": "IIR elíptico (mesma especificação)", "ordem": ordem, "coeficientes": 6 * len(sos_iir),
         "mult_por_amostra_saida": 5 * len(sos_iir) * fator, "fase_linear": "não",
         "ripple_banda_passante_dB": rp_iir, "atenuacao_rejeicao_dB": rs_fir, "borda_rejeicao_Hz": ws_fir,
         "atraso_grupo_medio_ms": 1000 * gd_i[banda_util].mean() / FS_ENTRADA,
         "variacao_atraso_60_1100Hz_ms": 1000 * np.ptp(gd_i[banda_mus]) / FS_ENTRADA,
         "variacao_atraso_60_3200Hz_ms": 1000 * np.ptp(gd_i[banda_util]) / FS_ENTRADA},
    ]
    salvar(pd.DataFrame(linhas), "a1_filtros_decimacao")

    fig, axs = plt.subplots(2, 2, figsize=(10, 7))
    axs[0, 0].plot(w / 1000, 20 * np.log10(np.abs(Hf) + 1e-12), label=f"FIR ({len(h)} coef.)", color="#1f77b4")
    axs[0, 0].plot(w / 1000, 20 * np.log10(np.abs(Hi) + 1e-12), label=f"IIR elíptico (ordem {ordem})", color="#d62728")
    axs[0, 0].axvline(4, color="k", ls="--", lw=1)
    axs[0, 0].text(4.2, -20, "Nyquist\na 8 kHz", fontsize=8)
    axs[0, 0].set_ylim(-120, 5)
    axs[0, 0].set_xlim(0, 24)
    axs[0, 0].set_xlabel("Frequência (kHz)")
    axs[0, 0].set_ylabel("|H| (dB)")
    axs[0, 0].set_title("Resposta em magnitude")
    axs[0, 0].legend(fontsize=8)
    axs[0, 1].plot(w / 1000, np.unwrap(np.angle(Hf)), color="#1f77b4", label="FIR")
    axs[0, 1].plot(w / 1000, np.unwrap(np.angle(Hi)), color="#d62728", label="IIR")
    axs[0, 1].set_xlim(0, 4)
    axs[0, 1].set_ylim(-60, 2)
    axs[0, 1].set_xlabel("Frequência (kHz)")
    axs[0, 1].set_ylabel("Fase (rad)")
    axs[0, 1].set_title("Resposta em fase (banda útil)")
    axs[0, 1].legend(fontsize=8)
    axs[1, 0].plot(w / 1000, 1000 * gd_f / FS_ENTRADA, color="#1f77b4", label="FIR")
    axs[1, 0].plot(w / 1000, 1000 * gd_i / FS_ENTRADA, color="#d62728", label="IIR")
    axs[1, 0].set_xlim(0, 4)
    axs[1, 0].set_ylim(0, 3)
    axs[1, 0].axvspan(0.06, 1.1, color="#2ca02c", alpha=0.08)
    axs[1, 0].text(0.12, 2.7, "faixa das notas (60–1100 Hz)", fontsize=8, color="#2ca02c")
    axs[1, 0].set_xlabel("Frequência (kHz)")
    axs[1, 0].set_ylabel("Atraso de grupo (ms)")
    axs[1, 0].set_title("Atraso de grupo")
    axs[1, 0].legend(fontsize=8)
    n = np.arange(len(h))
    axs[1, 1].stem(n, h, linefmt="#1f77b4", markerfmt=" ", basefmt="k-", label="FIR h[n]")
    axs[1, 1].plot(np.arange(len(hi_imp)), hi_imp, color="#d62728", lw=1.2, label="IIR h[n]")
    axs[1, 1].set_xlim(0, 200)
    axs[1, 1].set_xlabel("n (amostras a 48 kHz)")
    axs[1, 1].set_ylabel("h[n]")
    axs[1, 1].set_title("Resposta ao impulso")
    axs[1, 1].legend(fontsize=8)
    fig.suptitle("Análise 1 — filtro passa-baixas de decimação (48 kHz → 8 kHz): FIR × IIR")
    fig.tight_layout()
    fig.savefig(FIG / "a1_filtro_decimacao.png")
    plt.close(fig)

    rng = np.random.default_rng(11)
    amps = 1 / np.arange(1, 60)

    def decimar(x, modo):
        if modo == "sem filtro":
            return x[::fator]
        if modo == "FIR":
            return signal.resample_poly(x, 1, fator)
        return signal.sosfilt(sos_iir, x)[::fator]

    linhas, exemplo = [], {}
    for modo in ["sem filtro", "FIR", "IIR"]:
        erros = []
        for m in NOTAS:
            f = nota_para_freq(m) * 2 ** (rng.uniform(-50, 50) / 1200)
            x = tom(f, dur=0.4, amps=amps, rng=rng)
            y = remover_dc(decimar(x, modo)[-N:])
            erros.append(cents(estimar_hibrido(y, FS)[0], f))
        linhas.append({"decimacao": modo, **resumo_erros(erros)})
        xa = tom(1046.5, dur=0.4, amps=amps, rng=np.random.default_rng(3))
        exemplo[modo] = remover_dc(decimar(xa, modo)[-N:])
    salvar(pd.DataFrame(linhas), "a1_aliasing")

    fig, ax = plt.subplots(figsize=(9, 3.8))
    for modo, cor in [("sem filtro", "#d62728"), ("FIR", "#1f77b4")]:
        y = exemplo[modo]
        X = np.abs(np.fft.rfft(y * np.hanning(N), 8 * N))
        f = np.fft.rfftfreq(8 * N, 1 / FS)
        ax.plot(f, 20 * np.log10(X / X.max() + 1e-9), color=cor, lw=0.9, label=f"decimação {modo}")
    for hh in range(1, 4):
        ax.axvline(hh * 1046.5, color="#2ca02c", ls="--", lw=1)
    ax.text(1080, 3, "harmônicos verdadeiros (1046,5 · h)", color="#2ca02c", fontsize=8)
    ax.set_xlim(0, 4000)
    ax.set_ylim(-90, 10)
    ax.set_xlabel("Frequência (Hz)")
    ax.set_ylabel("Magnitude (dB)")
    ax.set_title("Análise 1 — aliasing: dente de serra de 1046,5 Hz decimado para 8 kHz com e sem filtro")
    ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(FIG / "a1_aliasing.png")
    plt.close(fig)


def analise2():
    """Análise 2: filtro IIR de rede (polos e zeros, resposta em frequência, constantes de tempo e impacto nas notas)."""
    sos = projetar_filtro_rede(FS)
    z, p, k = signal.sos2zpk(sos)
    w, H = signal.sosfreqz(sos, worN=2 ** 16, fs=FS)
    imp = np.zeros(int(1.0 * FS))
    imp[0] = 1
    hi = signal.sosfilt(sos, imp)

    secoes = []
    nomes = ["passa-altas Butterworth 2ª ordem (40 Hz)", "notch 60 Hz (Q = 30)", "notch 120 Hz (Q = 30)", "notch 180 Hz (Q = 30)"]
    for nome, s in zip(nomes, sos):
        zs, ps, _ = signal.tf2zpk(s[:3], s[3:])
        secoes.append({"secao": nome, "b0": s[0], "b1": s[1], "b2": s[2], "a1": s[4], "a2": s[5],
                       "raio_polos": np.abs(ps).max(), "angulo_polos_Hz": np.abs(np.angle(ps)).max() * FS / (2 * np.pi),
                       "raio_zeros": np.abs(zs).max()})
    salvar(pd.DataFrame(secoes), "a2_secoes_iir")

    def ganho(f):
        return 20 * np.log10(np.abs(signal.sosfreqz(sos, worN=[f], fs=FS)[1][0]))

    pontos = [("rede", 60), ("rede", 120), ("rede", 180), ("C2", 65.41), ("A#2", 116.54), ("B2", 123.47),
              ("F3", 174.61), ("F#3", 185.0), ("G3", 196.0), ("A3", 220.0), ("A4", 440.0)]
    salvar(pd.DataFrame([{"ponto": n, "freq_Hz": f, "ganho_dB": ganho(f)} for n, f in pontos]), "a2_ganho_pontos")
    tau = pd.DataFrame([{"notch_Hz": f0, "largura_banda_Hz": f0 / 30, "constante_tempo_ms": 1000 * 30 / (np.pi * f0)}
                        for f0 in (60, 120, 180)])
    salvar(tau, "a2_constantes_tempo")

    fig = plt.figure(figsize=(11, 7.5))
    g = fig.add_gridspec(2, 3)
    ax = fig.add_subplot(g[0, 0])
    t = np.linspace(0, 2 * np.pi, 400)
    ax.plot(np.cos(t), np.sin(t), "k", lw=0.8)
    ax.plot(z.real, z.imag, "o", mfc="none", mec="#1f77b4", ms=7, label="zeros")
    ax.plot(p.real, p.imag, "x", color="#d62728", ms=7, label="polos")
    ax.set_aspect("equal")
    ax.set_xlim(-1.2, 1.2)
    ax.set_ylim(-1.2, 1.2)
    ax.set_xlabel("Re{z}")
    ax.set_ylabel("Im{z}")
    ax.set_title("Plano z (completo)")
    ax.legend(fontsize=8, loc="lower left")
    ax2 = fig.add_subplot(g[0, 1])
    ax2.plot(np.cos(t), np.sin(t), "k", lw=0.8)
    ax2.plot(z.real, z.imag, "o", mfc="none", mec="#1f77b4", ms=8)
    ax2.plot(p.real, p.imag, "x", color="#d62728", ms=8)
    for f0 in (60, 120, 180):
        a = 2 * np.pi * f0 / FS
        ax2.annotate(f"{f0} Hz", (np.cos(a), np.sin(a)), xytext=(8, 4), textcoords="offset points", fontsize=8)
    ax2.set_xlim(0.94, 1.01)
    ax2.set_ylim(-0.005, 0.16)
    ax2.set_xlabel("Re{z}")
    ax2.set_title("Plano z (ampliado perto de z = 1)")
    ax3 = fig.add_subplot(g[0, 2])
    ax3.plot(np.arange(len(hi)) / FS * 1000, hi, lw=0.8, color="#444")
    ax3.set_xlim(0, 600)
    ax3.set_ylim(-0.05, 0.05)
    ax3.set_xlabel("Tempo (ms)")
    ax3.set_ylabel("h[n]")
    ax3.set_title("Resposta ao impulso (detalhe)")
    ax4 = fig.add_subplot(g[1, 0:2])
    ax4.plot(w, 20 * np.log10(np.abs(H) + 1e-12), color="#1f77b4")
    for n_, f in pontos[3:9]:
        ax4.axvline(f, color="#2ca02c", lw=0.8, ls=":")
        ax4.text(f + 1, -55, n_, fontsize=7, color="#2ca02c", rotation=90)
    ax4.set_xlim(0, 260)
    ax4.set_ylim(-60, 3)
    ax4.set_xlabel("Frequência (Hz)")
    ax4.set_ylabel("|H| (dB)")
    ax4.set_title("Resposta em magnitude (0–260 Hz) com as notas vizinhas")
    ax5 = fig.add_subplot(g[1, 2])
    ax5.plot(w, np.degrees(np.angle(H)), color="#d62728", lw=0.9)
    ax5.set_xlim(0, 260)
    ax5.set_xlabel("Frequência (Hz)")
    ax5.set_ylabel("Fase (graus)")
    ax5.set_title("Resposta em fase")
    fig.suptitle("Análise 2 — filtro IIR de rede: passa-altas 40 Hz + notches 60/120/180 Hz (fs = 8 kHz)")
    fig.tight_layout()
    fig.savefig(FIG / "a2_filtro_rede_iir.png")
    plt.close(fig)

    rng = np.random.default_rng(12)
    linhas = []
    for filtro in (False, True):
        erros = []
        for m in NOTAS:
            f = nota_para_freq(m) * 2 ** (rng.uniform(-50, 50) / 1200)
            x = somar_ruido_snr(tom(f, dur=1.2, rng=rng), 20, rng)
            y = remover_dc(signal.resample_poly(x, 1, 6))
            if filtro:
                y = aplicar_filtro(sos, y)
            erros.append(cents(estimar_hibrido(remover_dc(y[-N:]), FS)[0], f))
        linhas.append({"filtro_iir": "com" if filtro else "sem", **resumo_erros(erros)})
    salvar(pd.DataFrame(linhas), "a2_impacto_nas_notas")


def analise3():
    """Análise 3: janelas (retangular, Hann, Hamming, Blackman) e zero-padding no erro da FFT."""
    janelas = {"retangular": "boxcar", "Hann": "hann", "Hamming": "hamming", "Blackman": "blackman"}
    cores = {"retangular": "#7f7f7f", "Hann": "#2ca02c", "Hamming": "#1f77b4", "Blackman": "#9467bd"}
    M = 64
    linhas = []
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.9))
    for nome, jan in janelas.items():
        wj = signal.get_window(jan, M, fftbins=False)
        W = np.fft.fftshift(np.abs(np.fft.fft(wj, 64 * M)))
        Wdb = 20 * np.log10(W / W.max() + 1e-12)
        bins = (np.arange(len(W)) - len(W) // 2) / 64
        c = len(W) // 2
        nulo = c + np.argmax(np.diff(Wdb[c:]) > 0)
        lobo3 = 2 * bins[c + np.argmax(Wdb[c:] < -3)]
        lateral = Wdb[nulo:].max()
        linhas.append({"janela": nome, "largura_lobo_3dB_bins": lobo3, "largura_lobo_principal_bins": 2 * bins[nulo],
                       "maior_lobo_lateral_dB": lateral})
        axs[0].plot(bins, Wdb, color=cores[nome], lw=1.1, label=nome)
    axs[0].set_xlim(-8, 8)
    axs[0].set_ylim(-110, 3)
    axs[0].set_xlabel("Frequência (bins)")
    axs[0].set_ylabel("|W| (dB)")
    axs[0].set_title("DTFT das janelas")
    axs[0].legend(fontsize=8)
    salvar(pd.DataFrame(linhas), "a3_janelas_teoria")

    t = np.arange(N) / FS
    x = np.sin(2 * np.pi * 440 * t) + 10 ** (-50 / 20) * np.sin(2 * np.pi * 462 * t + 0.7)
    for nome, jan in janelas.items():
        wj = signal.get_window(jan, N, fftbins=False)
        X = np.abs(np.fft.rfft(x * wj, 8 * N))
        f = np.fft.rfftfreq(8 * N, 1 / FS)
        axs[1].plot(f, 20 * np.log10(X / X.max() + 1e-12), color=cores[nome], lw=1, label=nome)
    axs[1].axvline(462, color="#d62728", ls="--", lw=1)
    axs[1].text(464, -10, "tom fraco\n462 Hz (−50 dB)", fontsize=8, color="#d62728")
    axs[1].set_xlim(400, 500)
    axs[1].set_ylim(-120, 3)
    axs[1].set_xlabel("Frequência (Hz)")
    axs[1].set_title("Vazamento: 440 Hz + 462 Hz a −50 dB (N = 2048)")
    fig.suptitle("Análise 3 — janelas e resolução espectral")
    fig.tight_layout()
    fig.savefig(FIG / "a3_janelas.png")
    plt.close(fig)

    rng = np.random.default_rng(13)
    sinais = []
    for _ in range(60):
        f = rng.uniform(65, 1047)
        sinais.append((f, somar_ruido_snr(np.sin(2 * np.pi * f * t + rng.uniform(0, 6.28)), 30, rng)))
    linhas = []
    for nome, jan in janelas.items():
        wj = signal.get_window(jan, N, fftbins=False)
        for zp in (1, 2, 4, 8):
            nfft = zp * N
            fx = np.fft.rfftfreq(nfft, 1 / FS)
            erros, erros_lin = [], []
            for f, s in sinais:
                X = np.abs(np.fft.rfft(s * wj, nfft))
                i = int(np.argmax(X))
                erros.append(cents(pico_refinado(20 * np.log10(X + 1e-12), fx, i), f))
                erros_lin.append(cents(fx[i], f))
            linhas.append({"janela": nome, "zero_padding": f"{zp}x (NFFT = {nfft})",
                           "rmse_sem_interp_cents": np.sqrt(np.mean(np.square(erros_lin))),
                           "rmse_com_interp_cents": np.sqrt(np.mean(np.square(erros))),
                           "erro_max_com_interp_cents": np.max(np.abs(erros))})
    df = pd.DataFrame(linhas)
    salvar(df, "a3_janela_zero_padding")
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8), sharey=False)
    zps = [1, 2, 4, 8]
    for nome in janelas:
        r = df[df.janela == nome]
        axs[0].semilogy(zps, r.rmse_sem_interp_cents, "o-", color=cores[nome], label=nome)
        axs[1].semilogy(zps, r.rmse_com_interp_cents, "o-", color=cores[nome], label=nome)
    for a, tit in zip(axs, ["Só o pico da FFT", "Pico + interpolação parabólica (log)"]):
        a.set_xscale("log", base=2)
        a.set_xticks(zps)
        a.set_xticklabels(["1×", "2×", "4×", "8×"])
        a.set_xlabel("Fator de zero-padding")
        a.set_title(tit)
        a.axhline(5, color="k", ls="--", lw=1)
    axs[0].set_ylabel("RMSE (cents)")
    axs[1].legend(fontsize=8)
    fig.suptitle("Análise 3 — erro da estimativa pela FFT: janela × zero-padding (N = 2048, SNR 30 dB)")
    fig.tight_layout()
    fig.savefig(FIG / "a3_erro_janela_zp.png")
    plt.close(fig)


def modelo_erro_ac(f, fs, amps=(1, 0.5, 0.33, 0.25, 0.2), interpolar=True):
    """Erro teórico da autocorrelação causado pelo atraso inteiro, com ou sem interpolação parabólica."""
    tau0 = fs / f
    a2 = np.array([a ** 2 for h, a in enumerate(amps, 1) if h * f < fs / 2])
    hs = np.arange(1, len(a2) + 1)
    r = lambda tau: np.sum(a2 * np.cos(2 * np.pi * hs * tau / tau0)) / a2.sum()
    i = int(round(tau0))
    if not interpolar:
        return 1200 * np.log2(tau0 / i)
    y = np.array([r(i - 1), r(i), r(i + 1)])
    d, _ = interp_parabolica(y, 1)
    return 1200 * np.log2(tau0 / (i - 1 + d))


def analise4():
    """Análise 4: modelo teórico do erro da autocorrelação comparado ao erro medido no teste 1."""
    bruto = TAB / "t1_tons_sinteticos_bruto.csv"
    df = pd.read_csv(bruto, sep=";", decimal=",") if bruto.exists() else None
    fs_grade = np.geomspace(60, 1100, 1500)
    fig, ax = plt.subplots(figsize=(9, 4.4))
    ax.semilogy(fs_grade, [abs(modelo_erro_ac(f, FS, interpolar=False)) + 1e-4 for f in fs_grade], color="#bbbbbb", lw=0.8,
                label="modelo sem interpolação (8 kHz)")
    ax.semilogy(fs_grade, [abs(modelo_erro_ac(f, FS)) + 1e-4 for f in fs_grade], color="#1f77b4", lw=1,
                label="modelo com interpolação parabólica (8 kHz)")
    ax.semilogy(fs_grade, [abs(modelo_erro_ac(f, 16000)) + 1e-4 for f in fs_grade], color="#9467bd", lw=1, ls="--",
                label="modelo com interpolação (16 kHz)")
    linhas = []
    if df is not None:
        ac = df[df.metodo == "autocorrelacao"].copy()
        ac["modelo"] = [modelo_erro_ac(f, FS) for f in ac.f_ref]
        ax.semilogy(ac.f_ref, np.abs(ac.erro_cents) + 1e-4, "o", ms=3, color="#d62728", label="medido no teste 1")
        valido = ac.erro_cents.notna()
        r = np.corrcoef(ac.modelo[valido], ac.erro_cents[valido])[0, 1]
        dif = ac.erro_cents[valido] - ac.modelo[valido]
        linhas.append({"comparacao": "modelo × medido (autocorrelação, 8 kHz)", "correlacao": r,
                       "diferenca_media_cents": dif.mean(), "diferenca_rms_cents": np.sqrt(np.mean(dif ** 2))})
        ac["oitava"] = (ac.midi // 12) - 1
        for o, g in ac.groupby("oitava"):
            linhas.append({"comparacao": f"oitava {o} ({g.f_ref.min():.0f}–{g.f_ref.max():.0f} Hz)",
                           "erro_max_medido_cents": g.erro_cents.abs().max(),
                           "erro_max_modelo_cents": g.modelo.abs().max(),
                           "amostras_por_periodo": f"{FS / g.f_ref.max():.1f}–{FS / g.f_ref.min():.1f}"})
    ax.axhline(5, color="k", ls="--", lw=1)
    ax.text(62, 6, "meta 5 cents", fontsize=8)
    ax.set_xscale("log")
    ax.set_ylim(1e-3, 200)
    ax.set_xlabel("Frequência fundamental (Hz)")
    ax.set_ylabel("|erro| (cents)")
    ax.set_title("Análise 4 — erro da autocorrelação: modelo teórico × medição")
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG / "a4_modelo_erro_autocorrelacao.png")
    plt.close(fig)
    if linhas:
        salvar(pd.DataFrame(linhas), "a4_modelo_erro")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--analises", default="1,2,3,4")
    a = p.parse_args()
    TAB.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    funcs = {"1": analise1, "2": analise2, "3": analise3, "4": analise4}
    for k in a.analises.split(","):
        t0 = time.time()
        funcs[k.strip()]()
        print(f"(análise {k} em {time.time() - t0:.1f} s)")
