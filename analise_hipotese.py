"""Teste da hipótese da seção V-D: por que o híbrido difere da FFT de 1 s em 2 a 4 cents?

A FFT de 1 s mede só a fundamental. O híbrido faz a média de f_h/h dos 5 primeiros harmônicos, ponderada
pela amplitude. Se os harmônicos não são múltiplos exatos da fundamental, as duas leituras discordam.

Testes (todos com as gravações já feitas, sem gravar de novo):
  H1  previsão: com f_h e A_h medidos na FFT de 1 s, a média ponderada prevê a diferença observada?
  H2  ablação: o afinador usando só a fundamental (1 harmônico) ainda difere da FFT de 1 s?
  H3  filtro: o filtro de rede (notches 60/120/180 Hz) contribui para a diferença?
  H4  forma: o desvio dos harmônicos cresce com h (rigidez, f_n = n f0 sqrt(1+B n^2))
      ou é um deslocamento só da fundamental (acoplamento corda-corpo)?
  H5  estabilidade: o padrão se repete entre batidas, entre baterias (afinações diferentes) e ao longo da nota?
  H6  batimento: a fundamental do G3 se comporta como a soma de duas componentes próximas? Nesse caso, o envelope
      oscila e os desvios de frequência instantânea coincidem com os vales do envelope.

Uso: python analise_hipotese.py   (gera resultados/tabelas/h*.csv e resultados/figuras/h_hipotese.png)
"""
import argparse
import functools

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import pds
import analise_gravacoes as ag
from offline import ler_audio

H = 5


def harmonicos_batida(x, fs, t0, f1_ref, a=0.8, dur=1.0):
    """f_h e amplitude dos 5 primeiros harmônicos num trecho de 1 s a 48 kHz (mesma referência da FFT de 1 s)."""
    f, X = ag.espectro_longo(x[int((t0 + a) * fs):int((t0 + a + dur) * fs)], fs)
    f1, _ = ag.pico(f, X, f1_ref, tol=0.01)
    out = []
    for h in range(1, H + 1):
        fh, A = ag.pico(f, X, h * f1, tol=0.01)
        out.append((h, fh, A, ag.cents(fh / h, f1)))
    return f1, out


def trajetoria(x, fs, t0, f1, t_fim, passo=0.25):
    """Fundamental e média de f_h/h (h = 2..5) em janelas curtas de 0,25 s (como o bloco do afinador)."""
    out = []
    for a in np.arange(0.3, 2.55, passo):
        if t0 + a + passo > t_fim:
            break
        f, X = ag.espectro_longo(x[int((t0 + a) * fs):int((t0 + a + passo) * fs)], fs, zp=32)
        p1 = ag.pico(f, X, f1, tol=0.01)[0]
        ph = np.mean([ag.pico(f, X, h * f1, tol=0.01)[0] / h for h in range(2, H + 1)])
        out.append((a + passo / 2, ag.cents(p1, f1), ag.cents(ph, f1)))
    return out


def batimento(arqs):
    """H6: envelope e frequência instantânea de cada harmônico (h = 1, 2, 3) entre 0,4 e 2,5 s após o ataque.

    Para cada harmônico: banda estreita em torno de h*f1, sinal analítico (Hilbert), envelope em dB sem a tendência
    do decaimento, frequência instantânea suavizada em 50 ms e correlação entre o desvio de frequência e a queda do
    envelope. Duas componentes de frequências próximas produzem batimento: o envelope oscila na diferença das
    frequências e a frequência instantânea salta nos vales do envelope (correlação positiva).
    """
    from scipy.signal import butter, sosfiltfilt, hilbert
    linhas, exemplos = [], {}
    for caminho, corda, bat in arqs:
        if bat == "04":
            continue
        fs, x = ler_audio(caminho)
        t_at = ag.ataques(x, fs)
        for k, t0 in enumerate(t_at):
            t1 = t_at[k + 1] if k + 1 < len(t_at) else len(x) / fs
            if t1 - t0 < 2.6:
                continue
            f1 = _f1_nominal(x, fs, t0, corda)
            seg = x[int((t0 + 0.4) * fs):int((t0 + 2.5) * fs)]
            for h in (1, 2, 3):
                bw = min(0.25 * f1, 12.0)
                sos = butter(2, [h * f1 - bw, h * f1 + bw], "band", fs=fs, output="sos")
                z = hilbert(sosfiltfilt(sos, seg))
                env = 20 * np.log10(np.abs(z) + 1e-12)
                tt = np.arange(len(env)) / fs
                m = (tt > 0.1) & (tt < tt[-1] - 0.1)
                resid = env[m] - np.polyval(np.polyfit(tt[m], env[m], 2), tt[m])
                fi = np.gradient(np.unwrap(np.angle(z))) * fs / (2 * np.pi) / h
                L = int(0.05 * fs)
                dc = 1200 * np.log2(np.convolve(fi, np.ones(L) / L, "same")[m] / f1)
                r = np.corrcoef(np.abs(dc - np.median(dc)), -resid)[0, 1]
                R = resid[::48]
                F = np.abs(np.fft.rfft((R - R.mean()) * np.hanning(len(R)), 8192))
                ff = np.fft.rfftfreq(8192, 48 / fs)
                mm = (ff > 0.3) & (ff < 8)
                linhas.append({"arquivo": caminho.name, "corda": corda, "batida": k + 1, "h": h,
                               "ondulacao_envelope_db": resid.std(), "dp_freq_inst_cents": np.std(dc),
                               "correlacao_freq_vale": r, "freq_modulacao_hz": ff[mm][np.argmax(F[mm])]})
                if h == 1 and corda in ("G3", "D3") and bat == "01" and k == 1:
                    exemplos[corda] = (tt[m] + 0.4, resid, dc - np.median(dc))
    return pd.DataFrame(linhas), exemplos


def fig_batimento(bt, exemplos):
    """Figura H6: um exemplo de G3 e de D3 e o resumo por corda e harmônico."""
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.6), gridspec_kw={"width_ratios": [1.3, 1]})
    ax = axs[0]
    for c, cor in [("G3", ag.COR["G3"]), ("D3", "#7f7f7f")]:
        if c not in exemplos:
            continue
        t, env, dc = exemplos[c]
        ax.plot(t, env, color=cor, lw=1.2, label=f"{c}: envelope (dB)")
        ax.plot(t, dc, color=cor, lw=0.9, ls=":", label=f"{c}: frequência instantânea (cents)")
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xlabel("Tempo após a batida (s)")
    ax.set_ylabel("Desvio (dB ou cents)")
    ax.set_title("Fundamental: G3 bate, D3 não (uma batida)")
    ax.legend(fontsize=7, loc="lower left")
    ax = axs[1]
    res = bt.groupby(["corda", "h"]).agg(ond=("ondulacao_envelope_db", "median"), r=("correlacao_freq_vale", "median")).reset_index()
    x0 = np.arange(len(ag.ORDEM))
    for j, h in enumerate((1, 2, 3)):
        g = res[res.h == h].set_index("corda").reindex(ag.ORDEM)
        ax.bar(x0 + (j - 1) * 0.27, g.ond, 0.27, label=f"{h}º harmônico", color=["#2b8cbe", "#a6bddb", "#ece7f2"][j], edgecolor="#555")
    ax.set_xticks(x0)
    ax.set_xticklabels(ag.ORDEM)
    ax.set_ylabel("Ondulação do envelope (dB)")
    ax.set_title("Batimento por corda e harmônico (mediana)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(ag.FIG / "h_batimento.png")
    plt.close(fig)


def rodar_variante(arqs, nome, harmonicos=5, filtro=True):
    """Roda o afinador nas gravações com uma variante e devolve a diferença afinador − FFT 1 s por batida."""
    original = pds.refinar_harmonicos
    if harmonicos != 5:
        pds.refinar_harmonicos = functools.partial(original, harmonicos=harmonicos)
    try:
        args = argparse.Namespace(clareza=0.85, sem_filtro=not filtro)
        bat, _, _ = ag.analisar_batidas(arqs, {}, args)
    finally:
        pds.refinar_harmonicos = original
    return bat[["arquivo", "corda", "bateria", "batida", "dif_afinador_fft"]].rename(columns={"dif_afinador_fft": nome})


def main():
    arqs = ag.ler_gravacoes(ag.Path(__file__).parent / "gravacoes")

    # H6: batimento
    bt, exemplos = batimento(arqs)
    ag.salvar(bt, "h6_batimento")
    res6 = bt.groupby(["corda", "h"])[["ondulacao_envelope_db", "dp_freq_inst_cents", "correlacao_freq_vale", "freq_modulacao_hz"]].median()
    ag.salvar(res6.reset_index(), "h6_batimento_resumo")
    fig_batimento(bt, exemplos)

    # H2 e H3: variantes do afinador
    var = rodar_variante(arqs, "hibrido")
    for nome, kw in [("so_fundamental", dict(harmonicos=1)), ("sem_filtro", dict(filtro=False)),
                     ("so_fund_sem_filtro", dict(harmonicos=1, filtro=False))]:
        var = var.merge(rodar_variante(arqs, nome, **kw), on=["arquivo", "corda", "bateria", "batida"], how="outer")

    # H1, H4, H5: harmônicos medidos na FFT de 1 s, em três trechos da nota
    linhas, harm, traj = [], [], []
    for caminho, corda, bat in arqs:
        fs, x = ler_audio(caminho)
        t_at = ag.ataques(x, fs)
        for k, t0 in enumerate(t_at):
            if t0 + ag.FIM_ESTAVEL > len(x) / fs:
                continue
            for trecho, a in [("0,3–1,3 s", 0.3), ("0,8–1,8 s", 0.8), ("1,5–2,5 s", 1.5)]:
                if t0 + a + 1.0 > (t_at[k + 1] if k + 1 < len(t_at) else len(x) / fs):
                    continue
                f1, hs = harmonicos_batida(x, fs, t0, _f1_nominal(x, fs, t0, corda), a)
                for h, fh, A, d in hs:
                    harm.append({"arquivo": caminho.name, "corda": corda, "bateria": bat, "batida": k + 1,
                                 "trecho": trecho, "h": h, "amp": A, "desvio_cents": d})
                if a == 0.8:
                    t_fim = t_at[k + 1] if k + 1 < len(t_at) else len(x) / fs
                    for tc, c1, ch in trajetoria(x, fs, t0, f1, t_fim):
                        traj.append({"arquivo": caminho.name, "corda": corda, "bateria": bat, "batida": k + 1,
                                     "t": tc, "fundamental": c1, "harmonicos_2a5": ch})
                    A = np.array([v[2] for v in hs])
                    fh_h = np.array([v[1] / v[0] for v in hs])
                    linhas.append({"arquivo": caminho.name, "corda": corda, "bateria": bat, "batida": k + 1,
                                   "previsto": ag.cents(np.sum(A * fh_h) / np.sum(A), f1)})
    harm = pd.DataFrame(harm)
    prev = pd.DataFrame(linhas)
    df = var.merge(prev, on=["arquivo", "corda", "bateria", "batida"], how="inner")

    # ---- tabelas ----
    porc = df.groupby("corda")[["hibrido", "previsto", "so_fundamental", "sem_filtro", "so_fund_sem_filtro"]].median().reindex(ag.ORDEM)
    porc["n"] = df.groupby("corda").size()
    ag.salvar(porc.reset_index(), "h1_diferenca_por_variante")

    est = harm[harm.trecho == "0,8–1,8 s"]
    forma = est.groupby(["corda", "h"]).desvio_cents.agg(["median", "std"]).reset_index()
    ag.salvar(forma.pivot(index="corda", columns="h", values="median").reindex(ag.ORDEM).reset_index(), "h4_desvio_harmonicos_mediana")
    ag.salvar(forma.pivot(index="corda", columns="h", values="std").reindex(ag.ORDEM).reset_index(), "h4_desvio_harmonicos_dp")

    # ajuste dos dois modelos aos desvios d_h (h = 2..5) de cada corda
    aj = []
    for c, g in est[est.h > 1].groupby("corda"):
        m = g.groupby("h").desvio_cents.median()
        hh = m.index.values.astype(float)
        # rigidez: f_h/(h f1) = sqrt((1+B h^2)/(1+B)) -> d_h ≈ 600/ln2 * B (h^2 - 1)
        xb = 600 / np.log(2) * (hh ** 2 - 1)
        B = float(np.sum(xb * m.values) / np.sum(xb ** 2))
        res_rig = m.values - B * xb
        res_off = m.values - m.values.mean()
        aj.append({"corda": c, "B_ajustado": B, "rms_resid_rigidez": np.sqrt(np.mean(res_rig ** 2)),
                   "deslocamento_fund": -m.values.mean(), "rms_resid_deslocamento": np.sqrt(np.mean(res_off ** 2))})
    aj = pd.DataFrame(aj).set_index("corda").reindex(ag.ORDEM).reset_index()
    ag.salvar(aj, "h4_modelos")

    porbat = est[est.h > 1].groupby(["corda", "bateria", "arquivo", "batida"]).desvio_cents.mean().groupby(["corda", "bateria"]).agg(["median", "std", "count"]).reset_index()
    ag.salvar(porbat, "h5_deslocamento_por_bateria")
    portrecho = harm[harm.h > 1].groupby(["corda", "trecho", "arquivo", "batida"]).desvio_cents.mean().groupby(["corda", "trecho"]).median().unstack().reindex(ag.ORDEM).reset_index()
    ag.salvar(portrecho, "h5_deslocamento_por_trecho")

    traj = pd.DataFrame(traj)
    ag.salvar(traj, "h5_trajetorias")
    jan = traj[(traj.t >= ag.INICIO_ESTAVEL) & (traj.t <= ag.FIM_ESTAVEL)]
    estab = jan.groupby(["corda", "arquivo", "batida"])[["fundamental", "harmonicos_2a5"]].std().groupby("corda").median()
    estab.columns = ["dp_fundamental_cents", "dp_harmonicos_cents"]
    ag.salvar(estab.reindex(ag.ORDEM).reset_index(), "h5_estabilidade_janelas_curtas")

    r = np.corrcoef(df.previsto, df.hibrido)[0, 1]
    resid = df.hibrido - df.previsto
    print(f"\nH1: correlação previsto x observado (por batida) = {r:.2f}; resíduo mediano {resid.median():+.2f}, dp {resid.std():.2f} cents (n={len(df)})")
    print(f"H2: |dif| mediana: híbrido {df.hibrido.abs().median():.2f}, só fundamental {df.so_fundamental.abs().median():.2f} cents")
    ag.salvar(df, "h1_batidas")

    # ---- figura ----
    fig, axs = plt.subplots(1, 3, figsize=(13.5, 4.0))
    ax = axs[0]
    for c in ag.ORDEM:
        g = df[df.corda == c]
        ax.plot(g.previsto, g.hibrido, "o", ms=4, color=ag.COR[c], label=c, alpha=0.8)
    lim = [min(df.previsto.min(), df.hibrido.min()) - 1, max(df.previsto.max(), df.hibrido.max()) + 1]
    ax.plot(lim, lim, "k--", lw=0.8)
    ax.set_xlabel("Previsto pela ponderação dos harmônicos (cents)")
    ax.set_ylabel("Observado: afinador − FFT 1 s (cents)")
    s3 = df[df.corda != "G3"]
    r3 = np.corrcoef(s3.previsto, s3.hibrido)[0, 1]
    ax.set_title(f"H1: ponderação prevê a diferença (r = {r3:.2f} sem G3)")
    ax.legend(fontsize=7, ncol=2)

    ax = axs[1]
    x0 = np.arange(len(ag.ORDEM))
    for j, (col, rot, cor) in enumerate([("hibrido", "híbrido (5 harmônicos)", "#3182bd"), ("so_fundamental", "só a fundamental", "#fd8d3c"),
                                         ("sem_filtro", "híbrido sem filtro", "#9e9ac8")]):
        ax.bar(x0 + (j - 1) * 0.27, porc[col].values, 0.27, color=cor, label=rot)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(x0)
    ax.set_xticklabels(ag.ORDEM)
    ax.set_ylabel("Afinador − FFT 1 s, mediana (cents)")
    ax.set_title("H2/H3: de onde vem a diferença")
    ax.legend(fontsize=7)

    ax = axs[2]
    for c, cor in [("G3", ag.COR["G3"]), ("D3", "#7f7f7f")]:
        g = traj[traj.corda == c].groupby("t")[["fundamental", "harmonicos_2a5"]]
        q = g.quantile([0.25, 0.5, 0.75]).unstack()
        t = q.index.values
        ax.plot(t, q[("fundamental", 0.5)], "o-", color=cor, ms=3, label=f"{c}: fundamental")
        ax.fill_between(t, q[("fundamental", 0.25)], q[("fundamental", 0.75)], color=cor, alpha=0.15)
        ax.plot(t, q[("harmonicos_2a5", 0.5)], "s--", color=cor, ms=3, label=f"{c}: f_h/h, h = 2 a 5")
    ax.axvspan(ag.INICIO_ESTAVEL, ag.FIM_ESTAVEL, color="#ddd", alpha=0.5, zorder=0)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("Tempo após a batida (s), janelas de 0,25 s")
    ax.set_ylabel("Relativo à FFT de 1 s (cents)")
    ax.set_title("G3: a fundamental oscila, os harmônicos não")
    ax.legend(fontsize=7)
    fig.suptitle("Teste da hipótese: diferença entre o híbrido e a FFT de 1 s nas gravações reais")
    fig.tight_layout()
    fig.savefig(ag.FIG / "h_hipotese.png")
    plt.close(fig)


def _f1_nominal(x, fs, t0, corda):
    """Fundamental da batida pela FFT de 1 s (0,8–1,8 s), procurada perto da corda nominal, como em analise_gravacoes."""
    f, X = ag.espectro_longo(x[int((t0 + ag.INICIO_ESTAVEL) * fs):int((t0 + ag.INICIO_ESTAVEL + 1.0) * fs)], fs)
    return ag.pico(f, X, ag.CORDAS[corda], tol=0.045)[0]


if __name__ == "__main__":
    main()
