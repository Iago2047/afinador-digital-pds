"""Cliente WebSocket mínimo, usado no teste de latência (teste 8) e para testar o servidor sem navegador.

Uso: python cliente_teste.py (com o servidor rodando) -> envia um Lá de 110 Hz e imprime as respostas.
"""
import base64
import json
import os
import socket
import struct
import time

import numpy as np


class ClienteWS:
    """Conecta em /ws, envia blocos de áudio no mesmo formato do navegador e lê as respostas JSON."""

    def __init__(self, host="127.0.0.1", porta=8765):
        self.s = socket.create_connection((host, porta))
        self.s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        chave = base64.b64encode(os.urandom(16)).decode()
        self.s.sendall((f"GET /ws HTTP/1.1\r\nHost: {host}:{porta}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                        f"Sec-WebSocket-Key: {chave}\r\nSec-WebSocket-Version: 13\r\n\r\n").encode())
        resposta = b""
        while b"\r\n\r\n" not in resposta:
            resposta += self.s.recv(1024)
        if b"101" not in resposta.split(b"\r\n")[0]:
            raise RuntimeError("handshake recusado")

    def enviar(self, dados, opcode):
        if isinstance(dados, str):
            dados = dados.encode()
        mascara = os.urandom(4)
        tam = len(dados)
        if tam < 126:
            cab = struct.pack(">BB", 0x80 | opcode, 0x80 | tam)
        elif tam < 65536:
            cab = struct.pack(">BBH", 0x80 | opcode, 0x80 | 126, tam)
        else:
            cab = struct.pack(">BBQ", 0x80 | opcode, 0x80 | 127, tam)
        m = np.frombuffer(mascara * (tam // 4 + 1), dtype=np.uint8)[:tam]
        self.s.sendall(cab + mascara + (np.frombuffer(dados, dtype=np.uint8) ^ m).tobytes())

    def ler(self, n):
        b = b""
        while len(b) < n:
            b += self.s.recv(n - len(b))
        return b

    def receber(self):
        cab = self.ler(2)
        tam = cab[1] & 0x7F
        if tam == 126:
            tam = struct.unpack(">H", self.ler(2))[0]
        elif tam == 127:
            tam = struct.unpack(">Q", self.ler(8))[0]
        return json.loads(self.ler(tam))

    def configurar(self, fs, metodo="hibrido", limiar=-50):
        self.enviar(json.dumps({"fs": fs, "metodo": metodo, "limiar": limiar}), 1)

    def bloco(self, amostras):
        t = time.perf_counter() * 1000
        self.enviar(struct.pack("<d", t) + np.asarray(amostras, dtype=np.float32).tobytes(), 2)
        r = self.receber()
        r["rtt_ms"] = time.perf_counter() * 1000 - t
        return r

    def fechar(self):
        self.enviar(b"", 8)
        self.s.close()


if __name__ == "__main__":
    fs = 48000
    hop = int(fs * 0.064)
    t = np.arange(fs * 2) / fs
    x = 0.3 * (np.sin(2 * np.pi * 110 * t) + 0.5 * np.sin(2 * np.pi * 220 * t))
    c = ClienteWS()
    c.configurar(fs)
    for i in range(0, len(x) - hop, hop):
        r = c.bloco(x[i:i + hop])
        if r.get("estado") == "nota":
            print(r["nota"], round(r["f0_estavel"], 3), round(r["cents"], 2), r["classe"], f"{r['rtt_ms']:.2f} ms")
    c.fechar()
