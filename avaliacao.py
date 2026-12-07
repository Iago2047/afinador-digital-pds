"""Bateria de testes com sinais sintéticos (testes 1, 2 e 4 a 9) e com as gravações reais (teste 3).

Uso: python avaliacao.py [--testes 1,2,7] [--gravacoes pasta]
Saídas em resultados/tabelas e resultados/figuras.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pds import (Afinador, reamostrar, remover_dc, estimar_autocorrelacao, estimar_fft, estimar_hibrido,
                 frequencia_para_nota, pre_processar, projetar_filtro_rede)
from sinais import FS_ENTRADA, nota_para_freq, tom, corda, ruido_branco, ruido_rosa, somar_ruido_snr

PASTA = Path(__file__).parent / "resultados"
TAB = PASTA / "tabelas"
FIG = PASTA / "figuras"
METODOS = ["autocorrelacao", "fft", "hibrido"]
ROTULO = {"autocorrelacao": "Autocorrelação", "fft": "FFT", "hibrido": "Híbrido"}
COR = {"autocorrelacao": "#1f77b4", "fft": "#ff7f0e", "hibrido": "#2ca02c"}
NOTAS = list(range(36, 85))

plt.rcParams.update({"figure.dpi": 120, "savefig.dpi": 200, "font.size": 10, "axes.grid": True, "grid.alpha": 0.3})


SOS = {}


def estimar(x, fs_in, metodo, N=2048, fs_proc=8000, filtro=True):
    """Aplica a mesma cadeia do afinador (pré-processamento + método) a um sinal e devolve f0."""
    if fs_proc not in SOS:
        SOS[fs_proc] = projetar_filtro_rede(fs_proc)
    y = pre_processar(x, fs_in, fs_proc, N, SOS[fs_proc] if filtro else None)
    if metodo == "autocorrelacao":
        return estimar_autocorrelacao(y, fs_proc)[0]
    if metodo == "fft":
        return estimar_fft(y, fs_proc)
    return estimar_hibrido(y, fs_proc)[0]


def erro_cents(f_est, f_ref):
    """Erro em cents de f_est em relação a f_ref; NaN se não houve estimativa."""
    if f_est <= 0:
        return np.nan
    return 1200 * np.log2(f_est / f_ref)


def metricas(erros, limite_falha=50):
    """Erro médio, desvio-padrão, RMSE e erro máximo; |erro| > 50 cents conta como falha e fica fora das métricas."""
    e = np.asarray(erros, dtype=float)
    falha = np.isnan(e) | (np.abs(e) > limite_falha)
    ok = e[~falha]
    if len(ok) == 0:
        return {"n": len(e), "erro_medio": np.nan, "desvio_padrao": np.nan, "rmse": np.nan, "erro_max": np.nan,
                "taxa_falhas_%": 100.0}
    return {"n": len(e), "erro_medio": ok.mean(), "desvio_padrao": ok.std(), "rmse": np.sqrt(np.mean(ok ** 2)),
            "erro_max": np.abs(ok).max(), "taxa_falhas_%": 100 * falha.mean()}


def salvar(df, nome):
    """Salva a tabela em resultados/tabelas (CSV com ; e vírgula decimal) e a imprime."""
    df.to_csv(TAB / f"{nome}.csv", index=False, sep=";", decimal=",", float_format="%.4f")
    print(f"\n[{nome}]\n" + df.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


def teste1():
    """Teste 1: tons sintéticos de C2 a C6 com desvios de -50 a +50 cents (erro em função da frequência)."""
    rng = np.random.default_rng(1)
    desvios = [-50, -25, -10, 0, 10, 25, 50]
    linhas = []
    for m in NOTAS:
        for d in desvios:
            f = nota_para_freq(m) * 2 ** (d / 1200)
            x = tom(f, rng=rng)
            for met in METODOS:
                linhas.append({"midi": m, "f_ref": f, "desvio_aplicado": d, "metodo": met,
                               "erro_cents": erro_cents(estimar(x, FS_ENTRADA, met), f)})
    df = pd.DataFrame(linhas)
    df.to_csv(TAB / "t1_tons_sinteticos_bruto.csv", index=False, sep=";", decimal=",")
    salvar(pd.DataFrame([{"metodo": ROTULO[m], **metricas(df[df.metodo == m].erro_cents)} for m in METODOS]),
           "t1_tons_sinteticos")
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for met in METODOS:
        g = df[df.metodo == met].groupby("f_ref").erro_cents.apply(lambda s: np.abs(s).max())
        ax.semilogy(g.index, g.values + 1e-4, "o-", ms=2.5, lw=1, color=COR[met], label=ROTULO[met])
    ax.axhline(5, color="k", ls="--", lw=1, label="meta (5 cents)")
    ax.set_xscale("log")
    ax.set_xlabel("Frequência de referência (Hz)")
    ax.set_ylabel("|erro| máximo (cents)")
    ax.set_title("Teste 1 — tons sintéticos de 65 a 1047 Hz (desvios de ±50 cents)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "t1_erro_vs_frequencia.png")
    plt.close(fig)


def teste2():
    """Teste 2: robustez a ruído branco, com SNR de 30 a -10 dB."""
    rng = np.random.default_rng(2)
    snrs = [30, 20, 10, 5, 0, -5, -10]
    linhas = []
    for snr in snrs:
        for m in NOTAS[::2]:
            for _ in range(4):
                f = nota_para_freq(m) * 2 ** (rng.uniform(-50, 50) / 1200)
                amps = rng.uniform(0.2, 1.0, 6)
                x = somar_ruido_snr(tom(f, amps=amps, rng=rng), snr, rng)
                for met in METODOS:
                    linhas.append({"snr_db": snr, "metodo": met, "erro_cents": erro_cents(estimar(x, FS_ENTRADA, met), f)})
    df = pd.DataFrame(linhas)
    res = pd.DataFrame([{"snr_db": s, "metodo": ROTULO[m], **metricas(df[(df.snr_db == s) & (df.metodo == m)].erro_cents)}
                        for s in snrs for m in METODOS])
    salvar(res, "t2_ruido_branco")
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.6))
    for met in METODOS:
        r = res[res.metodo == ROTULO[met]]
        axs[0].semilogy(r.snr_db, r.rmse, "o-", color=COR[met], label=ROTULO[met])
        axs[1].plot(r.snr_db, r["taxa_falhas_%"], "o-", color=COR[met], label=ROTULO[met])
    axs[0].set_ylabel("RMSE (cents)")
    axs[1].set_ylabel("Taxa de falhas (%)")
    for a in axs:
        a.set_xlabel("SNR (dB)")
        a.invert_xaxis()
    axs[0].axhline(5, color="k", ls="--", lw=1)
    axs[0].legend()
    fig.suptitle("Teste 2 — robustez a ruído branco")
    fig.tight_layout()
    fig.savefig(FIG / "t2_ruido.png")
    plt.close(fig)


def teste3(pasta):
    """Teste 3: gravações reais (nome fonte_NOTA_numero.*); mede o acerto de nota por bloco."""
    extensoes = {".wav", ".mp3", ".m4a", ".mp4", ".ogg", ".flac", ".opus"}
    arquivos = sorted(a for a in Path(pasta).iterdir() if a.suffix.lower() in extensoes) if pasta and Path(pasta).exists() else []
    if not arquivos:
        print("\n[t3_gravacoes] nenhuma gravacao encontrada em", pasta)
        return
    from offline import ler_audio
    linhas = []
    for arq in arquivos:
        partes = arq.stem.split("_")
        nota_ref = partes[1]
        fs, x = ler_audio(arq)
        for met in METODOS:
            af = Afinador(metodo=met)
            hop = int(fs * 0.064)
            jan = af.amostras_necessarias(fs)
            for i in range(af.amostras_necessarias(fs, completo=False), len(x), hop):
                r = af.processar(x[max(0, i - jan):i], fs)
                if r["estado"] == "nota":
                    linhas.append({"arquivo": arq.name, "fonte": partes[0], "nota_ref": nota_ref, "metodo": met,
                                   "nota": r["nota"], "cents": r["cents"], "acerto": r["nota"] == nota_ref})
    df = pd.DataFrame(linhas)
    df.to_csv(TAB / "t3_gravacoes_bruto.csv", index=False, sep=";", decimal=",")
    res = df.groupby(["fonte", "metodo"]).agg(blocos=("acerto", "size"), acerto_pct=("acerto", lambda s: 100 * s.mean()),
                                               cents_medio=("cents", "mean"), cents_desvio=("cents", "std")).reset_index()
    salvar(res, "t3_gravacoes")


def teste4():
    """Teste 4: harmônicos fortes, fundamental fraca ou ausente e corda dedilhada (erros de oitava)."""
    rng = np.random.default_rng(4)
    casos = {
        "harmônicos fortes (2º = 3× fund.)": (1, 3, 1.5, 1, 0.5),
        "fundamental fraca (10%)": (0.1, 1, 0.8, 0.6, 0.4),
        "fundamental ausente": (0, 1, 0.8, 0.6, 0.4),
    }
    configs = [(m, 8000, 2048, ROTULO[m]) for m in METODOS] + [("hibrido", 16000, 4096, "Híbrido 16 kHz")]
    cores = {**{ROTULO[m]: COR[m] for m in METODOS}, "Híbrido 16 kHz": "#9467bd"}
    linhas = []
    for nome, amps in casos.items():
        for m in NOTAS:
            f = nota_para_freq(m)
            x = tom(f, amps=amps, rng=rng)
            for met, fsp, N, rot in configs:
                linhas.append({"caso": nome, "metodo": rot, "erro_cents": erro_cents(estimar(x, FS_ENTRADA, met, N, fsp), f)})
    for m in [40, 45, 50, 55, 59, 64]:
        f = nota_para_freq(m)
        x = corda(f, rng=rng)[int(0.1 * FS_ENTRADA):int(0.5 * FS_ENTRADA)]
        for met, fsp, N, rot in configs:
            linhas.append({"caso": "corda dedilhada (Karplus-Strong)", "metodo": rot,
                           "erro_cents": erro_cents(estimar(x, FS_ENTRADA, met, N, fsp), f)})
    df = pd.DataFrame(linhas)
    res = []
    for caso in df.caso.unique():
        for *_, rot in configs:
            e = df[(df.caso == caso) & (df.metodo == rot)].erro_cents.values
            oit = np.mean(np.isfinite(e) & (np.abs(np.abs(e) - 1200) < 50)) * 100
            res.append({"caso": caso, "metodo": rot, "erro_oitava_%": oit, **metricas(e)})
    res = pd.DataFrame(res)
    salvar(res, "t4_harmonicos")
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    casos_l = list(df.caso.unique())
    larg = 0.2
    for k, (*_, rot) in enumerate(configs):
        v = [res[(res.caso == c) & (res.metodo == rot)]["taxa_falhas_%"].values[0] for c in casos_l]
        barras = ax.bar(np.arange(len(casos_l)) + (k - 1.5) * larg, v, larg, color=cores[rot], label=rot)
        ax.bar_label(barras, fmt="%.0f", fontsize=7, padding=1)
    ax.set_xticks(np.arange(len(casos_l)))
    ax.set_xticklabels([c.replace(" (", "\n(") for c in casos_l], fontsize=8)
    ax.set_ylabel("Taxa de falhas (%)")
    ax.set_title("Teste 4 — harmônicos fortes e erros de oitava")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "t4_harmonicos.png")
    plt.close(fig)


def teste5():
    """Teste 5: silêncio, ruído branco, ruído rosa e zumbido de rede, com e sem filtro IIR (notas falsas)."""
    rng = np.random.default_rng(5)
    linhas = []
    niveis = [-80, -70, -60, -50, -40, -30, -20]
    n = int(1.2 * FS_ENTRADA)
    t = np.arange(n) / FS_ENTRADA
    fontes = {
        "ruído branco": lambda nv: ruido_branco(n, nv, rng),
        "ruído rosa (ambiente)": lambda nv: ruido_rosa(n, nv, rng),
        "zumbido de rede (60/120/180 Hz)": lambda nv: 10 ** (nv / 20) * np.sqrt(2) * (
            np.sin(2 * np.pi * 60 * t) + 0.5 * np.sin(2 * np.pi * 120 * t + 1) + 0.3 * np.sin(2 * np.pi * 180 * t + 2))
            / np.sqrt(1.34) + ruido_branco(n, nv - 30, rng),
    }
    for nome, gerar in fontes.items():
        for nv in niveis:
            for filtro in (False, True):
                for met in METODOS:
                    det = 0
                    for _ in range(20):
                        af = Afinador(metodo=met, filtro=filtro)
                        r = af.processar(gerar(nv), FS_ENTRADA)
                        det += r["estado"] == "nota"
                    linhas.append({"fonte": nome, "nivel_dbfs": nv, "filtro_iir": "com" if filtro else "sem",
                                   "metodo": ROTULO[met], "falsos_positivos_%": 100 * det / 20})
    df = pd.DataFrame(linhas)
    salvar(df.pivot_table(index=["fonte", "filtro_iir", "nivel_dbfs"], columns="metodo",
                          values="falsos_positivos_%").reset_index(), "t5_silencio_ruido")
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    estilos = {"ruído branco": "-", "ruído rosa (ambiente)": "--", "zumbido de rede (60/120/180 Hz)": ":"}
    for ax, filtro in zip(axs, ("sem", "com")):
        for nome in fontes:
            for met in ["hibrido", "fft"]:
                r = df[(df.fonte == nome) & (df.metodo == ROTULO[met]) & (df.filtro_iir == filtro)]
                ax.plot(r.nivel_dbfs, r["falsos_positivos_%"], estilos[nome], marker="o", ms=3, color=COR[met],
                        label=f"{ROTULO[met]} — {nome}")
        ax.axvline(-50, color="k", lw=1)
        ax.set_xlabel("Nível do sinal sem nota (dBFS)")
        ax.set_title(f"{filtro.capitalize()} filtro IIR de rede")
    axs[0].set_ylabel("Blocos com nota falsa (%)")
    axs[1].legend(fontsize=7)
    fig.suptitle("Teste 5 — silêncio e ruído de ambiente")
    fig.tight_layout()
    fig.savefig(FIG / "t5_silencio.png")
    plt.close(fig)


def teste6():
    """Teste 6: duas notas simultâneas em cinco intervalos (qual frequência cada método devolve)."""
    rng = np.random.default_rng(6)
    intervalos = {"2ª menor": 1, "3ª maior": 4, "4ª justa": 5, "5ª justa": 7, "oitava": 12}
    linhas = []
    for nome, st in intervalos.items():
        for m in range(40, 70, 3):
            f1, f2 = nota_para_freq(m), nota_para_freq(m + st)
            x = tom(f1, rng=rng) + tom(f2, rng=rng)
            for met in METODOS:
                f = estimar(x, FS_ENTRADA, met)
                e1, e2 = erro_cents(f, f1), erro_cents(f, f2)
                if abs(e1) < 50:
                    res = "nota grave"
                elif abs(e2) < 50:
                    res = "nota aguda"
                elif f > 0 and abs(erro_cents(f, f1 / 2)) < 50 or f > 0 and abs(erro_cents(f, f2 / 2)) < 50:
                    res = "oitava abaixo"
                else:
                    res = "outra frequência"
                linhas.append({"intervalo": nome, "metodo": ROTULO[met], "resultado": res})
    df = pd.DataFrame(linhas)
    tab = pd.crosstab([df.intervalo, df.metodo], df.resultado, normalize="index").mul(100).reset_index()
    salvar(tab, "t6_duas_notas")


def teste7():
    """Teste 7: métodos x tamanho do bloco N x taxa de processamento (precisão e custo)."""
    rng = np.random.default_rng(7)
    linhas = []
    for fs_proc in [8000, 16000]:
        for N in [512, 1024, 2048, 4096]:
            for met in METODOS:
                erros, tempos = [], []
                for m in NOTAS[::2]:
                    f = nota_para_freq(m) * 2 ** (rng.uniform(-50, 50) / 1200)
                    x = somar_ruido_snr(tom(f, dur=max(0.4, 1.2 * N / fs_proc), amps=rng.uniform(0.2, 1.0, 6), rng=rng), 10, rng)
                    if fs_proc not in SOS:
                        SOS[fs_proc] = projetar_filtro_rede(fs_proc)
                    y = pre_processar(x, FS_ENTRADA, fs_proc, N, SOS[fs_proc])
                    t0 = time.perf_counter()
                    if met == "autocorrelacao":
                        fe = estimar_autocorrelacao(y, fs_proc)[0]
                    elif met == "fft":
                        fe = estimar_fft(y, fs_proc)
                    else:
                        fe = estimar_hibrido(y, fs_proc)[0]
                    tempos.append((time.perf_counter() - t0) * 1000)
                    erros.append(erro_cents(fe, f))
                linhas.append({"fs_proc": fs_proc, "N": N, "janela_ms": 1000 * N / fs_proc, "metodo": ROTULO[met],
                               **metricas(erros), "tempo_ms": np.mean(tempos)})
    df = pd.DataFrame(linhas)
    salvar(df, "t7_comparacao_metodos")
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.6))
    for met in METODOS:
        for fs_proc, est in [(8000, "-"), (16000, "--")]:
            r = df[(df.metodo == ROTULO[met]) & (df.fs_proc == fs_proc)]
            lab = f"{ROTULO[met]} {fs_proc // 1000} kHz"
            axs[0].plot(r.janela_ms, r.rmse, est, marker="o", ms=3, color=COR[met], label=lab)
            axs[1].plot(r.janela_ms, r.erro_max, est, marker="o", ms=3, color=COR[met], label=lab)
            axs[2].plot(r.janela_ms, r.tempo_ms, est, marker="o", ms=3, color=COR[met], label=lab)
    axs[0].set_ylabel("RMSE (cents)")
    axs[0].set_yscale("log")
    axs[1].set_ylabel("|erro| máximo (cents)")
    axs[1].set_yscale("log")
    axs[1].axhline(5, color="k", ls="--", lw=1)
    axs[2].set_ylabel("Tempo por bloco (ms)")
    for a in axs:
        a.set_xlabel("Duração da janela (ms)")
        a.set_xscale("log", base=2)
        a.set_xticks([32, 64, 128, 256, 512])
        a.set_xticklabels(["32", "64", "128", "256", "512"])
    axs[0].legend(fontsize=7)
    fig.suptitle("Teste 7 — métodos × tamanho do bloco N × taxa de processamento (SNR 10 dB)")
    fig.tight_layout()
    fig.savefig(FIG / "t7_metodos_N_fs.png")
    plt.close(fig)


def teste8():
    """Teste 8: latência do processamento, do WebSocket em loopback e até a leitura estável."""
    linhas = []
    for met in METODOS:
        af = Afinador(metodo=met)
        x = tom(196.0, dur=0.3)
        tempos = []
        for _ in range(300):
            t0 = time.perf_counter()
            af.processar(x, FS_ENTRADA)
            tempos.append((time.perf_counter() - t0) * 1000)
        t = np.array(tempos[20:])
        linhas.append({"etapa": "processamento no servidor (reamostragem + PDS)", "metodo": ROTULO[met],
                       "media_ms": t.mean(), "p95_ms": np.percentile(t, 95), "max_ms": t.max()})
    rtt = rede_loopback()
    if rtt is not None:
        linhas.append({"etapa": "ida e volta pelo WebSocket (loopback)", "metodo": "Híbrido", "media_ms": rtt.mean(),
                       "p95_ms": np.percentile(rtt, 95), "max_ms": rtt.max()})
    estab = tempo_estabilizacao()
    linhas.append({"etapa": "do início da nota até leitura estável (±5 cents)", "metodo": "Híbrido",
                   "media_ms": estab.mean(), "p95_ms": np.percentile(estab, 95), "max_ms": estab.max()})
    df = pd.DataFrame(linhas)
    salvar(df, "t8_latencia")
    hop, meia = 64, 128
    proc = df[(df.metodo == "Híbrido") & df.etapa.str.startswith("processamento")].media_ms.values[0]
    rede = rtt.mean() if rtt is not None else 0
    orc = pd.DataFrame([
        {"componente": "acúmulo de um bloco de envio (hop de 512 amostras a 8 kHz)", "ms": hop},
        {"componente": "atraso de grupo da janela de análise (N/2 = 1024 amostras)", "ms": meia},
        {"componente": "ida e volta pelo WebSocket (medido)", "ms": rede},
        {"componente": "processamento no servidor (medido)", "ms": proc},
        {"componente": "total estimado", "ms": hop + meia + rede + proc},
    ])
    salvar(orc, "t8_orcamento_latencia")


def rede_loopback(n=300):
    """Sobe um servidor numa porta separada e mede a ida e volta de n blocos pelo WebSocket."""
    from cliente_teste import ClienteWS
    porta = 8799
    proc = subprocess.Popen([sys.executable, str(Path(__file__).parent / "servidor.py"), "--porta", str(porta),
                             "--sem-navegador"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(50):
            try:
                c = ClienteWS(porta=porta)
                break
            except OSError:
                time.sleep(0.1)
        else:
            return None
        c.configurar(FS_ENTRADA)
        hop = int(FS_ENTRADA * 0.064)
        x = tom(196.0, dur=hop * (n + 20) / FS_ENTRADA)
        rtt = []
        for i in range(n + 20):
            r = c.bloco(x[i * hop:(i + 1) * hop])
            if r.get("estado") == "nota":
                rtt.append(r["rtt_ms"])
        c.fechar()
        return np.array(rtt[10:])
    finally:
        proc.terminate()


def tempo_estabilizacao():
    """Tempo do início de uma nota até a leitura ficar na nota certa dentro de ±5 cents."""
    rng = np.random.default_rng(8)
    hop = int(FS_ENTRADA * 0.064)
    jan = Afinador().amostras_necessarias(FS_ENTRADA)
    tempos = []
    for m in NOTAS[::3]:
        f = nota_para_freq(m) * 2 ** (rng.uniform(-30, 30) / 1200)
        silencio = ruido_branco(jan, -70, rng)
        nota = somar_ruido_snr(tom(f, dur=1.5, rng=rng), 30, rng)
        x = np.concatenate((silencio, nota))
        af = Afinador()
        ref = frequencia_para_nota(f)
        for i in range(jan, len(x), hop):
            r = af.processar(x[i - jan:i], FS_ENTRADA)
            if r["estado"] == "nota" and r["nota"] == ref[0] and abs(r["cents"] - ref[3]) <= 5:
                tempos.append((i - jan) / FS_ENTRADA * 1000)
                break
    return np.array(tempos)


def teste9():
    """Teste 9: repetibilidade em 20 repetições da mesma nota com ruído."""
    rng = np.random.default_rng(9)
    linhas = []
    for nome, f in [("A2 (110 Hz)", 110.0), ("E4 (329,6 Hz)", 329.63), ("C6 (1046,5 Hz)", 1046.5)]:
        for met in METODOS:
            e = [erro_cents(estimar(somar_ruido_snr(tom(f, rng=rng), 20, rng), FS_ENTRADA, met), f) for _ in range(20)]
            linhas.append({"nota": nome, "metodo": ROTULO[met], **metricas(e)})
    salvar(pd.DataFrame(linhas), "t9_repetibilidade")


def resumo():
    """Confere as metas da ficha com os resultados dos testes 1, 2 e 8."""
    t1 = pd.read_csv(TAB / "t1_tons_sinteticos.csv", sep=";", decimal=",")
    t2 = pd.read_csv(TAB / "t2_ruido_branco.csv", sep=";", decimal=",")
    t8 = pd.read_csv(TAB / "t8_latencia.csv", sep=";", decimal=",")
    h1 = t1[t1.metodo == "Híbrido"].iloc[0]
    h2 = t2[(t2.metodo == "Híbrido") & (t2.snr_db == 10)].iloc[0]
    proc = t8[t8.etapa.str.startswith("processamento") & (t8.metodo == "Híbrido")].media_ms.values[0]
    linhas = [
        ("Erro máximo ≤ 5 cents (tons sintéticos)", f"{h1.erro_max:.3f} cents", h1.erro_max <= 5),
        ("Acerto ≥ 95% (SNR 10 dB)", f"{100 - h2['taxa_falhas_%']:.1f} %", 100 - h2["taxa_falhas_%"] >= 95),
        ("Latência de processamento < 100 ms", f"{proc:.2f} ms", proc < 100),
    ]
    df = pd.DataFrame(linhas, columns=["meta", "resultado (híbrido)", "atendida"])
    salvar(df, "resumo_metas")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--testes", default="1,2,3,4,5,6,7,8,9")
    p.add_argument("--gravacoes", default=str(Path(__file__).parent / "gravacoes"))
    a = p.parse_args()
    TAB.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    funcs = {"1": teste1, "2": teste2, "3": lambda: teste3(a.gravacoes), "4": teste4, "5": teste5, "6": teste6,
             "7": teste7, "8": teste8, "9": teste9}
    for k in a.testes.split(","):
        t0 = time.time()
        funcs[k.strip()]()
        print(f"(teste {k} em {time.time() - t0:.1f} s)")
    if all(k in a.testes for k in "128"):
        resumo()
