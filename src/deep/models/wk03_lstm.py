"""Modelos recurrentes: celdas LSTM, Peephole LSTM, GRU y arquitecturas Seq2Seq."""

import torch
import torch.nn as nn


# === Celdas recurrentes ===

class LSTMCell(nn.Module):
    def __init__(self, dim_in: int, dim_h: int) -> None:
        super().__init__()
        self.wf = nn.Linear(dim_in + dim_h, dim_h)  # Forget gate
        self.wi = nn.Linear(dim_in + dim_h, dim_h)  # Input gate
        self.wc = nn.Linear(dim_in + dim_h, dim_h)  # Candidate cell state
        self.wo = nn.Linear(dim_in + dim_h, dim_h)  # Output gate

    def forward(
        self, x: torch.Tensor, prev: tuple[torch.Tensor, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # x: [B, D_in], h_prev/c_prev: [B, D_h]
        h_prev, c_prev = prev
        cat = torch.cat([x, h_prev], dim=-1)        # [B, D_in + D_h]

        f = torch.sigmoid(self.wf(cat))             # [B, D_h]
        i = torch.sigmoid(self.wi(cat))             # [B, D_h]
        c_tilde = torch.tanh(self.wc(cat))          # [B, D_h]
        o = torch.sigmoid(self.wo(cat))             # [B, D_h]

        c = f * c_prev + i * c_tilde                # Nuevo cell state
        h = torch.tanh(c) * o                       # Nuevo hidden state
        return h, c


class PeepholeLSTM(nn.Module):
    """Celda LSTM donde las compuertas también observan el estado de celda c."""

    def __init__(self, dim_in: int, dim_h: int) -> None:
        super().__init__()
        self.linear_1 = nn.Linear(dim_in + 2 * dim_h, 3 * dim_h)  # f, i, c_tilde
        self.linear_2 = nn.Linear(dim_in + 2 * dim_h, dim_h)      # o (usa c actualizado)

    def forward(
        self, x: torch.Tensor, prev: tuple[torch.Tensor, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # x: [B, D_in], h_prev/c_prev: [B, D_h]
        h_prev, c_prev = prev
        cat_1 = torch.cat([x, h_prev, c_prev], dim=-1)  # [B, D_in + 2*D_h]
        wf, wi, wc = self.linear_1(cat_1).chunk(3, dim=-1)

        f = torch.sigmoid(wf)
        i = torch.sigmoid(wi)
        c_tilde = torch.tanh(wc)
        c = c_prev * f + i * c_tilde                    # [B, D_h]

        cat_2 = torch.cat([x, h_prev, c], dim=-1)       # [B, D_in + 2*D_h]
        o = torch.sigmoid(self.linear_2(cat_2))
        h = torch.tanh(c) * o
        return h, c


class GRUCell(nn.Module):
    """Celda GRU: combina estado oculto y memoria usando compuertas update (z) y reset (r)."""

    def __init__(self, dim_in: int, dim_h: int) -> None:
        super().__init__()
        self.linear_zr = nn.Linear(dim_in + dim_h, 2 * dim_h)
        self.linear_h = nn.Linear(dim_in + dim_h, dim_h)

    def forward(self, x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        # x: [B, D_in], h: [B, D_h]
        cat_1 = torch.cat([x, h], dim=-1)               # [B, D_in + D_h]
        z_logits, r_logits = self.linear_zr(cat_1).chunk(2, dim=-1)
        z = torch.sigmoid(z_logits)                     # Update gate
        r = torch.sigmoid(r_logits)                     # Reset gate

        cat_2 = torch.cat([x, r * h], dim=-1)
        h_tilde = torch.tanh(self.linear_h(cat_2))      # Estado candidato
        return (1.0 - z) * h + z * h_tilde              # [B, D_h]


# === Arquitecturas LSTM ===

class MultiLayerLSTM(nn.Module):
    def __init__(self, dim_in: int, dim_h: int, dim_out: int, n_layers: int) -> None:
        super().__init__()
        self.dim_h = dim_h
        self.n_layers = n_layers
        # Capa 0 recibe D_in; capas superiores reciben D_h de la capa anterior
        self.cells = nn.ModuleList(
            [LSTMCell(dim_in if l == 0 else dim_h, dim_h) for l in range(n_layers)]
        )
        self.head = nn.Linear(dim_h, dim_out)

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor]]:
        # x: [B, T, D_in]
        B, T, _ = x.shape
        h_t = [torch.zeros(B, self.dim_h, device=x.device) for _ in range(self.n_layers)]
        c_t = [torch.zeros(B, self.dim_h, device=x.device) for _ in range(self.n_layers)]

        outputs = []
        for t in range(T):
            x_t = x[:, t, :]                            # [B, D_in]
            for layer in range(self.n_layers):
                h, c = self.cells[layer](x_t, (h_t[layer], c_t[layer]))
                h_t[layer], c_t[layer] = h, c
                x_t = h                                 # Salida de esta capa -> entrada de la siguiente
            outputs.append(self.head(x_t))              # [B, D_out]

        return torch.stack(outputs, dim=1), h_t, c_t    # [B, T, D_out]


class LSTMManyToOne(nn.Module):
    """Clasificación de secuencias: toma únicamente el último estado temporal."""

    def __init__(self, dim_in: int, dim_h: int, dim_out: int, n_layers: int) -> None:
        super().__init__()
        self.lstm = nn.LSTM(dim_in, dim_h, num_layers=n_layers, batch_first=True)
        self.linear = nn.Linear(dim_h, dim_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, D_in] -> h: [B, T, D_h]
        h, _ = self.lstm(x)
        return self.linear(h[:, -1, :])                 # [B, D_out]


class LSTMOneToMany(nn.Module):
    """Generación autorregresiva de una secuencia a partir de un único vector."""

    def __init__(self, dim_in: int, dim_h: int, dim_out: int, n_layers: int) -> None:
        super().__init__()
        self.dim_h = dim_h
        self.n_layers = n_layers
        self.lstm = nn.LSTM(dim_h, dim_h, num_layers=n_layers, batch_first=True)
        self.proj_h = nn.Linear(dim_in, n_layers * dim_h)
        self.proj_c = nn.Linear(dim_in, n_layers * dim_h)
        self.predictor = nn.Linear(dim_h, dim_out)

    def forward(self, x: torch.Tensor, n_sequence: int) -> torch.Tensor:
        # x: [B, D_in] -> estados iniciales h, c: [L, B, D_h]
        B = x.shape[0]
        h = self.proj_h(x).view(B, self.n_layers, self.dim_h).transpose(0, 1).contiguous()
        c = self.proj_c(x).view(B, self.n_layers, self.dim_h).transpose(0, 1).contiguous()

        y_t = torch.zeros(B, 1, self.dim_h, device=x.device)  # [B, 1, D_h]
        results = []
        for _ in range(n_sequence):
            y_t, (h, c) = self.lstm(y_t, (h, c))
            results.append(self.predictor(y_t))               # [B, 1, D_out]

        return torch.cat(results, dim=1)                      # [B, T_out, D_out]


class LSTMManyToMany(nn.Module):
    """Etiquetado paso a paso: proyecta cada paso temporal de la secuencia."""

    def __init__(self, dim_in: int, dim_h: int, dim_out: int, n_layers: int) -> None:
        super().__init__()
        self.lstm = nn.LSTM(dim_in, dim_h, num_layers=n_layers, batch_first=True)
        self.linear = nn.Linear(dim_h, dim_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, D_in] -> h: [B, T, D_h] -> [B, T, D_out]
        h, _ = self.lstm(x)
        return self.linear(h)


# === Encoder-Decoder (Seq2Seq) ===

class Seq2SeqEncoder(nn.Module):
    def __init__(self, dim_in: int, dim_h: int, n_layers: int) -> None:
        super().__init__()
        self.lstm = nn.LSTM(dim_in, dim_h, num_layers=n_layers, batch_first=True)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x: [B, T_in, D_in] -> context = (h_n, c_n) de [L, B, D_h]
        _, context = self.lstm(x)
        return context


class Seq2SeqDecoder(nn.Module):
    def __init__(self, dim_out: int, dim_h: int, n_layers: int) -> None:
        super().__init__()
        self.dim_out = dim_out
        self.lstm = nn.LSTM(dim_out, dim_h, num_layers=n_layers, batch_first=True)
        self.linear = nn.Linear(dim_h, dim_out)

    def forward(
        self, n_sequence: int, context: tuple[torch.Tensor, torch.Tensor]
    ) -> torch.Tensor:
        h, _ = context
        B = h.shape[1]
        x_t = torch.zeros(B, 1, self.dim_out, device=h.device)  # Token inicial <BOS>

        results = []
        for _ in range(n_sequence):
            y_t, context = self.lstm(x_t, context)              # [B, 1, D_h]
            pred = self.linear(y_t)                             # [B, 1, D_out]
            x_t = pred                                          # Realimentación autorregresiva
            results.append(pred)

        return torch.cat(results, dim=1)                        # [B, T_out, D_out]


class SeqToSeq(nn.Module):
    def __init__(self, dim_in: int, dim_h: int, dim_out: int, n_layers: int) -> None:
        super().__init__()
        self.encoder = Seq2SeqEncoder(dim_in, dim_h, n_layers)
        self.decoder = Seq2SeqDecoder(dim_out, dim_h, n_layers)

    def forward(self, x: torch.Tensor, out_sequence: int) -> torch.Tensor:
        # x: [B, T_in, D_in] -> [B, T_out, D_out]
        context = self.encoder(x)
        return self.decoder(out_sequence, context)
