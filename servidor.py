"""Servidor do afinador: entrega a página (HTTP) e recebe o áudio do navegador (WebSocket).

Usa só a biblioteca padrão do Python (asyncio) e NumPy, sem framework web. Cada mensagem binária do
navegador traz 8 bytes com o carimbo de tempo do cliente seguidos das amostras em float32; a resposta é um
JSON com nota, f0, cents, clareza, nível, tempo de processamento e o espectro do bloco.

Uso: python servidor.py [--clareza 0.85] [--metodo hibrido] [--sem-filtro] [--porta 8765]
"""
import asyncio
import base64
import hashlib
import json
import struct
import time
import argparse
import webbrowser
from pathlib import Path

import numpy as np

from pds import Afinador, espectro_visual

PASTA_WEB = Path(__file__).parent / "web"
# constante do protocolo WebSocket (RFC 6455) usada para calcular a resposta do handshake
GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
TIPOS = {".html": "text/html; charset=utf-8", ".js": "application/javascript", ".css": "text/css"}


async def ler_frame(reader):
    """Lê um frame WebSocket e devolve (opcode, dados). Os frames do cliente vêm mascarados (XOR)."""
    cab = await reader.readexactly(2)
    opcode = cab[0] & 0x0F
    mascarado = cab[1] & 0x80
    tam = cab[1] & 0x7F
    if tam == 126:
        tam = struct.unpack(">H", await reader.readexactly(2))[0]
    elif tam == 127:
        tam = struct.unpack(">Q", await reader.readexactly(8))[0]
    mascara = await reader.readexactly(4) if mascarado else b"\x00\x00\x00\x00"
    dados = bytearray(await reader.readexactly(tam))
    if mascarado:
        m = np.frombuffer(mascara * (tam // 4 + 1), dtype=np.uint8)[:tam]
        dados = (np.frombuffer(bytes(dados), dtype=np.uint8) ^ m).tobytes()
    return opcode, bytes(dados)


def montar_frame(dados, opcode=1):
    """Monta um frame WebSocket do servidor (sem máscara). opcode 1 = texto, 2 = binário."""
    if isinstance(dados, str):
        dados = dados.encode()
    tam = len(dados)
    if tam < 126:
        cab = struct.pack(">BB", 0x80 | opcode, tam)
    elif tam < 65536:
        cab = struct.pack(">BBH", 0x80 | opcode, 126, tam)
    else:
        cab = struct.pack(">BBQ", 0x80 | opcode, 127, tam)
    return cab + dados


class Sessao:
    """Estado de uma conexão: taxa de amostragem do navegador, afinador e buffer de áudio."""

    def __init__(self, args):
        self.args = args
        self.fs = 48000
        self.afinador = Afinador(N=args.N, metodo=args.metodo, limiar_db=args.limiar, K=args.K, filtro=not args.sem_filtro,
                                 clareza_min=args.clareza)
        self.buffer = np.zeros(0, dtype=np.float32)
        self.tempos = []

    def configurar(self, msg):
        """Aplica a configuração enviada pela página (fs, método, limiar, filtro) e zera o estado."""
        self.fs = int(msg.get("fs", 48000))
        if "metodo" in msg:
            self.afinador.metodo = msg["metodo"]
        if "limiar" in msg:
            self.afinador.limiar_db = float(msg["limiar"])
        if "filtro" in msg:
            self.afinador.filtro = bool(msg["filtro"])
        self.afinador.historico = []
        self.buffer = np.zeros(0, dtype=np.float32)

    def processar(self, dados):
        """Acrescenta o bloco recebido ao buffer, processa a janela mais recente e devolve o JSON de resposta."""
        t_cliente = struct.unpack("<d", dados[:8])[0]
        amostras = np.frombuffer(dados[8:], dtype=np.float32)
        janela = self.afinador.amostras_necessarias(self.fs)
        self.buffer = np.concatenate((self.buffer, amostras))[-janela:]
        t0 = time.perf_counter()
        if len(self.buffer) < self.afinador.amostras_necessarias(self.fs, completo=False):
            r = {"estado": "carregando"}
        else:
            r = self.afinador.processar(self.buffer, self.fs)
        t_proc = (time.perf_counter() - t0) * 1000
        if self.afinador.ultimo_bloco is not None and r["estado"] != "carregando":
            r["espectro"] = espectro_visual(self.afinador.ultimo_bloco, self.afinador.fs_proc, r.get("f0", 0.0))
        self.tempos.append(t_proc)
        r.update({"t_cliente": t_cliente, "t_proc_ms": t_proc, "metodo": self.afinador.metodo, "filtro": self.afinador.filtro})
        return json.dumps({k: (float(v) if isinstance(v, (np.floating,)) else v) for k, v in r.items()})


async def websocket(reader, writer, chave, args):
    """Completa o handshake WebSocket e atende as mensagens até o cliente fechar a conexão."""
    aceite = base64.b64encode(hashlib.sha1((chave + GUID).encode()).digest()).decode()
    writer.write(("HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                  f"Sec-WebSocket-Accept: {aceite}\r\n\r\n").encode())
    await writer.drain()
    sessao = Sessao(args)
    print("cliente conectado")
    try:
        while True:
            opcode, dados = await ler_frame(reader)
            if opcode == 8:
                break
            if opcode == 9:
                writer.write(montar_frame(dados, 10))
            elif opcode == 1:
                sessao.configurar(json.loads(dados))
                print("configuracao:", dados.decode())
            elif opcode == 2:
                writer.write(montar_frame(sessao.processar(dados)))
            await writer.drain()
    except (asyncio.IncompleteReadError, ConnectionResetError):
        pass
    if sessao.tempos:
        t = np.array(sessao.tempos)
        print(f"cliente desconectado: {len(t)} blocos, processamento medio {t.mean():.2f} ms, p95 {np.percentile(t, 95):.2f} ms")
    writer.close()


async def atender(reader, writer, args):
    """Atende uma conexão: pedido de WebSocket em /ws ou arquivo estático da pasta web/."""
    try:
        pedido = await reader.readuntil(b"\r\n\r\n")
    except (asyncio.IncompleteReadError, asyncio.LimitOverrunError):
        writer.close()
        return
    linhas = pedido.decode(errors="ignore").split("\r\n")
    caminho = linhas[0].split(" ")[1] if len(linhas[0].split(" ")) > 1 else "/"
    cabecalhos = {l.split(":", 1)[0].strip().lower(): l.split(":", 1)[1].strip() for l in linhas[1:] if ":" in l}
    if caminho == "/ws" and cabecalhos.get("upgrade", "").lower() == "websocket":
        await websocket(reader, writer, cabecalhos["sec-websocket-key"], args)
        return
    nome = "index.html" if caminho in ("/", "") else caminho.lstrip("/").split("?")[0]
    arquivo = (PASTA_WEB / nome).resolve()
    # só serve arquivos de dentro de web/ (impede caminhos como /../pds.py)
    if PASTA_WEB.resolve() in arquivo.parents and arquivo.is_file():
        corpo = arquivo.read_bytes()
        tipo = TIPOS.get(arquivo.suffix, "application/octet-stream")
        writer.write(f"HTTP/1.1 200 OK\r\nContent-Type: {tipo}\r\nContent-Length: {len(corpo)}\r\nCache-Control: no-store\r\n\r\n".encode() + corpo)
    else:
        writer.write(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n")
    await writer.drain()
    writer.close()


async def principal(args):
    servidor = await asyncio.start_server(lambda r, w: atender(r, w, args), args.host, args.porta)
    url = f"http://localhost:{args.porta}"
    print(f"afinador rodando em {url}  (Ctrl+C para sair)")
    if not args.sem_navegador:
        webbrowser.open(url)
    async with servidor:
        await servidor.serve_forever()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--porta", type=int, default=8765)
    p.add_argument("--metodo", default="hibrido", choices=["hibrido", "autocorrelacao", "fft"])
    p.add_argument("--N", type=int, default=2048)
    p.add_argument("--K", type=int, default=5)
    p.add_argument("--limiar", type=float, default=-50)
    p.add_argument("--clareza", type=float, default=0.85, help="clareza mínima para aceitar uma nota")
    p.add_argument("--sem-filtro", action="store_true")
    p.add_argument("--sem-navegador", action="store_true")
    try:
        asyncio.run(principal(p.parse_args()))
    except KeyboardInterrupt:
        pass
