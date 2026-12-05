import numpy as np
from data_split import krawedzie, podzialy_walidacyjne, zaslon_pary, zasloniecie_do_epoki 
import torch
import torch.nn as nn
import torch.optim
from copy import deepcopy
from torch_geometric.nn import HeteroConv, GraphConv
from model_graph import build_graph
from ocena import etykieta_liczbowa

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


def test_poprawnosci(X, tasowanie = False, ziarno = 42):
    p = podzialy_walidacyjne[(21, 0)]
    rand = np.random.RandomState(seed=ziarno)
    idx = rand.choice(p["trening"], size=50, replace=False) # false zeby sie nie powtarzaly
    torch.manual_seed(ziarno)

    widoczne = zaslon_pary(krawedzie, p)
    widoczne_test = widoczne[~widoczne["grupa"].isin(krawedzie.loc[idx, "grupa"])]
    graf = build_graph(widoczne_test, X)

    nadawcy = torch.as_tensor(krawedzie.loc[idx, "nadawca"].values)
    odbiorcy = torch.as_tensor(krawedzie.loc[idx, "odbiorca"].values)
    
    etykiety_50 = etykieta_liczbowa(idx)
    etykiety = torch.as_tensor(etykiety_50, dtype=torch.float32)
    etykiety_prawdziwe = etykiety.clone()
    if tasowanie:
        etykiety = etykiety[torch.as_tensor(rand.permutation(50))]
        etykiety_tasowane = etykiety.clone()

        # czy tasowanie faktycznie zmienia etykiety?
        print((etykiety_prawdziwe != etykiety_tasowane).sum())   # powinno być > 0, zwykle ok. 20

    model = GNN(graf.edge_types, X.shape[1], dropout=0.0)
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    strata_f = nn.BCEWithLogitsLoss()

    stoprocent = None
    
    for epoka in range(500):
        model.train()
        opt.zero_grad()
        logity = model(graf, nadawcy, odbiorcy)
        strata = strata_f(logity, etykiety)
        strata.backward()
        opt.step()
        
        trafnosc = ((logity > 0).float() == etykiety).float().mean().item()
        if trafnosc == 1.0 and stoprocent == None:
                stoprocent = epoka

        if epoka < 5:
            print(epoka, round(strata.item(), 4), trafnosc)

    # print("strata: ",strata.item())
    # print("Stoprocent:", stoprocent)

    return {"trafnosc": trafnosc, "strata": strata.item(), "pierwsze100": stoprocent}