"""Produire un bilan graphique de test pour n'importe quel modèle déjà entraîné."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (roc_curve,roc_auc_score,precision_recall_curve,
                             average_precision_score,ConfusionMatrixDisplay)

racine = Path(__file__).resolve().parent / 'resultats'
classes = ['setosa','versicolor','virginica']
scores = pd.read_csv(racine/'scores.csv')
pred = pd.read_csv(racine/'predictions.csv')
hist = pd.read_csv(racine/'historique.csv')
# Sans argument, créer les cinq fiches à réglages comparables.
choix = sys.argv[1:] or [f+'_Xavier_0.1' for f in ['Sigmoid','Tanh','ReLU','Leaky ReLU','ELU']]
for nom in choix:
    if nom not in scores.modele.values:
        raise SystemExit('Identifiant inconnu. Voir la colonne modele dans scores.csv.')
    z = pred[pred.modele==nom]
    h = hist[hist.modele==nom]
    fig,axs = plt.subplots(2,2,figsize=(11,8),layout='constrained')
    fig.suptitle(nom.replace('_','  •  '),fontsize=16,fontweight='bold')
    loss,mat,roc,pr = axs.ravel()
    for k,label in [('train','Entraînement'),('val','Validation')]:
        loss.plot(h.epoque,h['loss_'+k],label=label)
    loss.set(title='Apprentissage',xlabel='Époque',ylabel='Perte moyenne',ylim=(0,None))
    loss.legend()
    ConfusionMatrixDisplay.from_predictions(z.reel,z.predit,labels=classes,
                                             colorbar=False,ax=mat,cmap='Blues')
    mat.set(title='Matrice de confusion du test',xlabel='Prédiction',ylabel='Vérité')
    # Les décisions utilisent argmax. Les courbes utilisent les scores continus.
    for k,c in enumerate(classes):
        y = (z.reel==c).astype(int)
        fp,tp,_ = roc_curve(y,z[c])
        p,r,_ = precision_recall_curve(y,z[c])
        roc.step(fp,tp,where='post',lw=3-k*.8,label=f'{c}  AUC {roc_auc_score(y,z[c]):.3f}')
        pr.step(r,p,where='post',lw=3-k*.8,label=f'{c}  AP {average_precision_score(y,z[c]):.3f}')
    roc.plot([0,1],[0,1],'--',color='gray')
    pr.axhline(1/3,color='gray',ls='--')
    roc.set(title='ROC sur le test',xlabel='Taux de faux positifs',ylabel='Rappel')
    pr.set(title='Précision–rappel sur le test',xlabel='Rappel',ylabel='Précision')
    for ax in [roc,pr]:
        ax.legend(loc='lower left')
        ax.set_ylim(-.04,1.04)
    fig.savefig(racine/('fiche_'+nom.replace(' ','_')+'.png'),dpi=140)
    plt.close(fig)
    print(scores[scores.modele==nom].round(4).to_string(index=False))
