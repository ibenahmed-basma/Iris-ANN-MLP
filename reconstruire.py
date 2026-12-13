"""Étape facultative. Reconstruire le CSV à partir de la copie locale de scikit-learn."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.datasets import load_iris

X,y = load_iris(return_X_y=True)
# Reprendre la structure attendue dans les captures : biais, mesures, sorties.
lignes = np.c_[np.ones(len(y)), X, np.eye(3)[y]]
df = pd.DataFrame(lignes, columns='biais LS lS LP lP setosa versicolor virginica'.split())
csv = df.to_csv(sep=';',index=False,lineterminator='\n').encode('utf-8')
chemin = Path(__file__).with_name('NewIris.csv')
if chemin.exists():
    assert chemin.read_bytes()==csv, 'Le fichier existant diffère. Aucun remplacement effectué.'
    print('CSV fourni identique à la reconstruction.')
else:
    chemin.write_bytes(csv)
