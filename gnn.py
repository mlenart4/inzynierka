import numpy as np
from data_split import krawedzie 
import torch
import torch.nn as nn
import torch.optim
from copy import deepcopy
from data_split import zaslon_pary, zasloniecie_do_epoki
from torch_geometric.nn import HeteroConv, GraphConv


class GNN(nn.Module):
    def __init__(self, typy_krawedzi, n_cech, wymiar=64, n_warstwy=2, dropout=0.5):
        super().__init__()
        self.typy_krawedzi = typy_krawedzi
        self.warstwy = nn.ModuleList()
        self.dropout = nn.Dropout(dropout)
        for n in range(n_warstwy):
            if n == 0:
                wejscie = n_cech
            else:
                wejscie = wymiar
            self.warstwy.append(HeteroConv({typ: GraphConv(wejscie, wymiar, aggr="mean") for typ in typy_krawedzi}, aggr="sum"))

        self.klasyfikator = nn.Sequential(
            nn.Linear(2 * wymiar, wymiar),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(wymiar, 1))    

    def forward(self, graf, nadawcy, odbiorcy):
        h = {"posel": graf["posel"].x}
        wagi = {typ: graf[typ].edge_attr.squeeze(1) for typ in graf.edge_types}

        for warstwa in self.warstwy:
            h = warstwa(h, graf.edge_index_dict, edge_weight_dict=wagi)
            h = {k: self.dropout(torch.relu(v)) for k, v in h.items()}

        z = h["posel"]
        para = torch.cat([z[nadawcy], z[odbiorcy]], dim=1)
        return self.klasyfikator(para).squeeze(1)





def model_GNN(p, y_trening, ziarno, X):


    return {"walidacja": walidacja, "test": test}