"""Recalcul indépendant des métriques de test à partir des fichiers produits."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import (precision_recall_fscore_support, accuracy_score,
                             confusion_matrix, roc_auc_score, average_precision_score)

dossier = Path(__file__).resolve().parent / 'resultats'
classes = ['setosa','versicolor','virginica']
pred = pd.read_csv(dossier/'predictions.csv')
scores = pd.read_csv(dossier/'scores.csv').query("lot == 'test'").set_index('modele')
details = pd.read_csv(dossier/'classes_matrices.csv').query("lot == 'test'")
assert set(pred.modele) == set(scores.index)
for nom, groupe in pred.groupby('modele'):
    # Les captures produisent trois sigmoïdes indépendantes. Le code one-hot
    # permet de contrôler leur classement sans exiger une somme de 1.
    p = groupe[classes].to_numpy()
    Y = np.array([classes]) == groupe.reel.to_numpy()[:,None]
    assert groupe.ligne.nunique() == len(groupe) == 30
    assert np.array_equal(np.array(classes)[p.argmax(1)],groupe.predit)
    if nom != 'Captures':
        assert np.allclose(p.sum(1),1)
    pr,rec,f1,_ = precision_recall_fscore_support(groupe.reel,groupe.predit,
        labels=classes,average='macro',zero_division=0)
    calcul = [pr,rec,f1,accuracy_score(groupe.reel,groupe.predit),
              roc_auc_score(Y,p),average_precision_score(Y,p)]
    attendu = scores.loc[nom,['precision','rappel','f1','accuracy','auc','ap']]
    np.testing.assert_allclose(calcul,attendu.to_numpy(dtype=float),atol=1e-10)
    C = confusion_matrix(groupe.reel,groupe.predit,labels=classes)
    np.testing.assert_array_equal(C,details[details.modele==nom][classes].to_numpy())
print(len(scores),'modèles vérifiés. Les prédictions, matrices et métriques de test concordent.')

# Comparer les résultats de fin d'entraînement avec les historiques.
reglages = pd.read_csv(dossier/'reglages.csv').set_index('modele')
historique = pd.read_csv(dossier/'historique.csv')
tous = pd.read_csv(dossier/'scores.csv').set_index(['modele','lot'])
assert set(reglages.index) == set(scores.index) == set(historique.modele)
for nom, h in historique.groupby('modele'):
    np.testing.assert_array_equal(h.epoque, np.arange(reglages.loc[nom,'epochs']+1))
    for lot, suffixe in [('train','train'), ('validation','val')]:
        mesure = tous.loc[(nom,lot)]
        np.testing.assert_allclose([mesure.loss, mesure.accuracy],
                                   [h.iloc[-1]['loss_'+suffixe], h.iloc[-1]['acc_'+suffixe]])
    assert h.loss_val.argmin() == reglages.loc[nom,'epoque_min_val']
# Chaque partition conserve les trois espèces et chaque profil reste dans un lot.
donnees = pd.read_csv(dossier.parent/'NewIris.csv',sep=';')
lots = pd.read_csv(dossier/'partitions.csv').sort_values('ligne')
np.testing.assert_array_equal(lots.ligne,np.arange(1,len(donnees)+1))
donnees['lot'] = lots.lot.to_numpy()
assert donnees.groupby(['LS','lS','LP','lP']).lot.nunique().max() == 1
for lot,n in [('train',30),('validation',10),('test',10)]:
    assert (donnees[donnees.lot==lot][classes].sum()==n).all()
print('Historique, minima de validation et séparation des lots vérifiés.')
