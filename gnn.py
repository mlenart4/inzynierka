import numpy as np
from data_split import krawedzie, podzialy_walidacyjne, zaslon_pary, zasloniecie_do_epoki 
import torch
import torch.nn as nn
import torch.optim
from copy import deepcopy
from torch_geometric.nn import HeteroConv, GraphConv
from model_graph import build_graph
from ocena import etykieta_liczbowa
import pandas as pd
from test_wycieku import czy_wycieka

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
    return trenuj(p, y_trening, ziarno, X, n_warstwy=2, dropout=0.5)


def test_poprawnosci(X, tasowanie = False, ziarno = 0):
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

        # czy tasowanie dziala
        print(("ilosc etykiet rozniacych sie od startowych", (etykiety_prawdziwe != etykiety_tasowane).sum()))  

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

        # if epoka < 5:
        #     print(epoka, round(strata.item(), 4), trafnosc)

    # print("strata: ",strata.item())
    # print("Stoprocent:", stoprocent)

    return {"trafnosc": trafnosc, "strata": strata.item(), "pierwsze100": stoprocent}



def trenuj(p, y_trening, ziarno, X, n_warstwy=2, dropout=0.5):
    widoczne = zaslon_pary(krawedzie, p)

    nadawca_w = torch.as_tensor(krawedzie.loc[p["walidacja"], "nadawca"].values)
    odbiorca_w = torch.as_tensor(krawedzie.loc[p["walidacja"], "odbiorca"].values)  
    nadawca_t = torch.as_tensor(krawedzie.loc[p["test"], "nadawca"].values)
    odbiorca_t = torch.as_tensor(krawedzie.loc[p["test"], "odbiorca"].values)

    y_t = torch.as_tensor(y_trening, dtype=torch.float32)
    waga = (len(y_t) - y_t.sum()) / y_t.sum()
    y_walidacja = torch.as_tensor(etykieta_liczbowa(p["walidacja"]), dtype=torch.float32)

    torch.manual_seed(ziarno)
    rng = np.random.default_rng(ziarno)

    graf_ocena = build_graph(widoczne, X)
    czy_wycieka(graf_ocena, krawedzie, p) 

    etykiety = pd.Series(y_trening, index=p["trening"])

    model = GNN(graf_ocena.edge_types, X.shape[1], n_warstwy=n_warstwy, dropout=dropout)

    opt = torch.optim.Adam(model.parameters(), lr=0.005, weight_decay=0.0005)
    strata_f = nn.BCEWithLogitsLoss(pos_weight=waga)

    straty = []
    najlepsza_strata = np.inf
    najlepsze_wagi = None
    bez_poprawy = 0

    for epoka in range(1000):
        grafowa_tabela, do_nauki, grupy_strat = zasloniecie_do_epoki(p, krawedzie, widoczne, rng, procent=0.7)
        graf = build_graph(grafowa_tabela, X)

        nadawca_n = torch.as_tensor(do_nauki["nadawca"].values)
        odbiorca_n = torch.as_tensor(do_nauki["odbiorca"].values)
        y_n = torch.as_tensor(etykiety.loc[do_nauki.index].values, dtype=torch.float32)

        model.train()
        opt.zero_grad()
        logity = model(graf, nadawca_n, odbiorca_n)
        strata = strata_f(logity, y_n)
        strata.backward()
        opt.step()
        straty.append(strata.item())

        if epoka == 0:
            czy_wycieka(graf, krawedzie, p)

            # print("wspólne grupy:", len(set(do_nauki["grupa"]) & set(grafowa_tabela["grupa"])))   # ma byc 0
            assert not (set(do_nauki["grupa"]) & set(grafowa_tabela["grupa"])), "wyciek par do nauki"
                
        model.eval()
        with torch.no_grad():
            strata_walidacja = strata_f(model(graf_ocena, nadawca_w, odbiorca_w), y_walidacja).item()

        if strata_walidacja < najlepsza_strata:
            najlepsza_strata = strata_walidacja
            najlepsze_wagi = deepcopy(model.state_dict())
            bez_poprawy = 0
        else:
            bez_poprawy += 1
            if bez_poprawy >= 300:
                break

    model.load_state_dict(najlepsze_wagi)
    model.eval()
    with torch.no_grad():
        oceny_w = torch.sigmoid(model(graf_ocena, nadawca_w, odbiorca_w)).numpy()
        oceny_t = torch.sigmoid(model(graf_ocena, nadawca_t, odbiorca_t)).numpy()

    return {"walidacja": oceny_w, "test": oceny_t, "straty": straty, "epoki": epoka + 1, "strata_walidacja": najlepsza_strata}