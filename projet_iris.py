"""Étude reproductible ANN / MLP. Exécuter avec Python depuis le dossier du projet."""
from pathlib import Path
from time import perf_counter
import numpy as np
import pandas as pd
from scipy.special import expit, log_softmax
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (confusion_matrix, roc_auc_score, average_precision_score,
                             roc_curve, precision_recall_curve)
import matplotlib
matplotlib.use("Agg")  # Création des images même sans interface graphique.
import matplotlib.pyplot as plt

racine = Path(__file__).resolve().parent
out = racine / "resultats"
out.mkdir(exist_ok=True)
noms = ['setosa', 'versicolor', 'virginica']
data = pd.read_csv(racine/'NewIris.csv', sep=';')
# La colonne constante est remplacée par des biais appris séparément.
X = data.iloc[:, 1:5].to_numpy()
Y = data[noms].to_numpy()
y = Y.argmax(1)
assert data.shape == (150, 8) and np.isfinite(data.values).all()
assert np.array_equal(Y, np.eye(3)[y]) and (data.biais == 1).all()
# Deux tirages stratifiés, puis regroupement du profil répété dans le train.
a, t = train_test_split(np.arange(len(y)), test_size=30, stratify=y, random_state=42)
a, v = train_test_split(a, test_size=30, stratify=y[a], random_state=42)
assert np.array_equal(X[101], X[142]) and 101 in a and 142 in v
i, j = np.where(y[a] == 2)[0][0], np.where(v == 142)[0][0]
if a[i] == 101:
    i = np.where(y[a] == 2)[0][1]
a[i], v[j] = v[j], a[i]
lots = dict(train=a, validation=v, test=t)
assert len(np.unique(np.r_[a,v,t])) == 150
for u in lots.values():
    assert np.all(np.bincount(y[u]) == len(u)//3)
    for w in lots.values():
        if u is not w:
            assert set(map(tuple,X[u])).isdisjoint(map(tuple,X[w]))
pd.DataFrame([(k+1,s) for s,u in lots.items() for k in u],
             columns=['ligne','lot']).to_csv(out/'partitions.csv',index=False)
sc = StandardScaler().fit(X[a])
Z = sc.transform(X)
print("Moyennes et écarts-types du train", sc.mean_, sc.scale_)
print(data.iloc[a,1:5].corr())
# L'audit retrouve les statistiques du rapport. Les bornes des valeurs
# atypiques sont ajustées uniquement sur les quatre mesures du train.
train = data.iloc[a, 1:5]
q1, q3 = train.quantile(.25), train.quantile(.75)
borne_inf, borne_sup = q1 - 1.5*(q3-q1), q3 + 1.5*(q3-q1)
qualite = pd.DataFrame(dict(moyenne=train.mean(), ecart_type=train.std(ddof=0),
                            q1=q1, q3=q3, limite_basse=borne_inf, limite_haute=borne_sup,
                            atypiques=((train<borne_inf)|(train>borne_sup)).sum(),
                            manquantes_train=train.isna().sum()))
qualite.to_csv(out/'qualite_train.csv')
print("Profils répétés, lignes à partir de 1", data.index[data.duplicated(keep=False)]+1)
print(qualite)
train.groupby(data.iloc[a][noms].idxmax(axis=1)).mean().to_csv(out/'moyennes_especes.csv')
# Matrice issue des captures. Chaque ligne correspond à une espèce.
W0 = np.array([[-.6,.75,.5,.3,.6],[.5,.6,.5,.3,-.7],[.3,.25,.5,.8,-.1]])
actifs = ['Sigmoid','Tanh','ReLU','Leaky ReLU','ELU']
inits = ['petit','normal','grand','Xavier','He']
pas = [.001,.01,.1,.5]

def activation(z, nom):
    """Retourne l'activation et sa dérivée, à réutiliser au retour."""
    if nom == 'Sigmoid':
        h = expit(z)
        return h, h*(1-h)
    if nom == 'Tanh':
        h = np.tanh(z)
        return h, 1-h*h
    if nom == 'ReLU':
        return np.maximum(z,0), z>0
    if nom == 'Leaky ReLU':
        return np.maximum(z,.01*z), np.where(z>0,1.,.01)
    if nom == 'ELU':
        # expm1 est évaluée uniquement sur des arguments non positifs.
        h = np.where(z>0,z,np.expm1(np.minimum(z,0)))
        return h, np.where(z>0,1.,1+h)
    assert nom == 'Lineaire'
    return z, np.ones_like(z)

def propagation(x, params, f, binaire=False):
    """Les paramètres alternent matrice et biais. Garder les états pour le gradient."""
    couches, derivees = [x], []
    for W,b in zip(params[:-2:2], params[1:-2:2]):
        h,d = activation(couches[-1]@W+b,f)
        couches.append(h)
        derivees.append(d)
    z = couches[-1]@params[-2]+params[-1]
    # log_softmax reste stable même pour de très grands poids.
    p = expit(z) if binaire else np.exp(log_softmax(z,axis=1))
    return p,z,couches,derivees

def evaluer(indices, params, f, binaire):
    p,z,_,_ = propagation(Z[indices],params,f,binaire)
    # BCE moyenne pour les captures, entropie croisée catégorielle sinon.
    loss = (np.mean(np.logaddexp(0,z)-Y[indices]*z) if binaire else
            -np.mean(np.sum(Y[indices]*log_softmax(z,axis=1),axis=1)))
    return loss, np.mean(p.argmax(1)==y[indices]), p

def entrainer(f='Tanh', init='Xavier', eta=.1, seed=42, cachees=(8,),
              epochs=200, batch=90, opt='SGD', indices=a, binaire=False):
    """Apprendre sur indices sans jamais corriger les poids avec validation ou test."""
    debut = perf_counter()
    rng = np.random.default_rng(seed)
    params = []
    dims = (4,*cachees,3)
    for m,n in zip(dims,dims[1:]):
        # À graine égale, la direction des poids est identique, seule l'échelle change.
        sigma = dict(petit=.01,normal=1,grand=5,Xavier=np.sqrt(2/(m+n)),
                     He=np.sqrt(2/m),zero=0)[init]
        params.extend([rng.normal(size=(m,n))*sigma, np.zeros(n)])
    if binaire:
        params = [W0[:,1:].T.copy(),W0[:,0].copy()]
    depart = [w.copy() for w in params]
    M,V = [[np.zeros_like(w) for w in params] for _ in range(2)]
    hist, step = [], 0
    for e in range(epochs+1):
        # L'époque 0 décrit le modèle avant toute mise à jour.
        lt,at,_ = evaluer(indices,params,f,binaire)
        lv,av,_ = evaluer(v,params,f,binaire)
        hist.append([e,lt,lv,at,av])
        if e == epochs:
            break
        ordre = rng.permutation(indices) if batch < len(indices) else indices
        for k in range(0,len(indices),batch):
            u = ordre[k:k+batch]
            p,_,h,d = propagation(Z[u],params,f,binaire)
            # Gradient par observation. Pour les trois BCE, la somme des
            # sorties reprend le pas des captures (coût affiché divisé par 3).
            delta = (p-Y[u])/len(u)
            grads = []
            for l in reversed(range(len(h))):
                grads[0:0] = [h[l].T@delta, delta.sum(0)]
                if l:
                    delta = (delta@params[2*l].T)*d[l-1]
            # Attendre la fin du retour avant de modifier les matrices.
            step += 1
            for l,g in enumerate(grads):
                if opt == 'Adam':
                    M[l] = .9*M[l]+.1*g
                    V[l] = .999*V[l]+.001*g*g
                    g = (M[l]/(1-.9**step))/(np.sqrt(V[l]/(1-.999**step))+1e-8)
                elif opt == 'RMSprop':
                    V[l] = .9*V[l]+.1*g*g
                    g = g/(np.sqrt(V[l])+1e-8)
                params[l] -= eta*g
    assert np.isfinite(hist).all()
    return params, np.array(hist), perf_counter()-debut, depart

# Enregistrer le plan avant toute mesure sur le test.
plans = {}
for f in actifs:
    for ini in inits:
        for lr in pas:
            plans[f'{f}_{ini}_{lr}'] = dict(f=f,init=ini,eta=lr)
    for seed in [7,21,84,123]:
        plans[f'{f}_seed{seed}'] = dict(f=f,seed=seed)
plans.update(ANN=dict(cachees=()), Captures=dict(cachees=(),binaire=True),
             Lineaire=dict(f='Lineaire'), Zero=dict(init='zero'),
             Profond=dict(cachees=(8,8)), Etroit=dict(cachees=(2,)),
             Large=dict(cachees=(32,)), Lot15=dict(batch=15), Lot30=dict(batch=30),
             Court=dict(epochs=20), Long=dict(epochs=800),
             Adam=dict(opt='Adam',eta=.01), RMSprop=dict(opt='RMSprop',eta=.01),
             Sous=dict(f='Sigmoid',init='petit',eta=.001,epochs=10))
# Surapprentissage provoqué sur 15 vraies fleurs, étiquettes intactes.
petit = np.concatenate([a[y[a]==c][:5] for c in range(3)])
plans['Sur'] = dict(cachees=(64,64),indices=petit,epochs=1500,opt='Adam',eta=.01)
modeles, histoires, poids = {}, [], {}
for nom,cfg in plans.items():
    P,H,temps,D = entrainer(**cfg)
    modeles[nom] = P,H,temps
    for stade,params in [('initial',D),('final',P)]:
        for k,w in enumerate(params):
            poids[f'{nom}_{stade}_{k}'] = w
    histoires.extend([[nom,*r] for r in H])
# Arrêt anticipé simulé : patienter 20 époques sans progrès, restaurer le
# meilleur état en rejouant exactement la même trajectoire déterministe.
serie = modeles['Sur'][1][:,2]
meilleur = 0
for e,perte in enumerate(serie):
    if perte < serie[meilleur]:
        meilleur = e
    if e-meilleur >= 20:
        break
print("Arrêt détecté", e, "état restauré", meilleur)
plans['Arret'] = dict(plans['Sur'], epochs=meilleur)
P,H,temps,D = entrainer(**plans['Arret'])
assert np.allclose(H,modeles['Sur'][1][:meilleur+1])
modeles['Arret'] = P,H,temps
histoires.extend([['Arret',*r] for r in H])
for stade,params in [('initial',D),('final',P)]:
    for k,w in enumerate(params):
        poids[f'Arret_{stade}_{k}'] = w
refs = [f+'_Xavier_0.1' for f in actifs]
# Choix limité aux cinq activations à budget et hyperparamètres identiques.
gagnant = min(refs,key=lambda n:modeles[n][1][-1,2])
print("Choix par perte de validation",gagnant)
# Documenter les réglages réellement utilisés, y compris les valeurs par défaut.
# Critère descriptif calculé après l'entraînement. Pour chaque fenêtre de 20
# époques, comparer la perte à celle de 20 époques plus tôt. On rapporte
# le début de la séquence finale respectant un écart strictement inférieur à 0,005.
from inspect import signature
journal = []
for nom, cfg in plans.items():
    args = signature(entrainer).bind(**cfg)
    args.apply_defaults()
    reg = dict(args.arguments)
    n_train = len(reg.pop('indices'))
    reg['batch'] = min(n_train, reg['batch'])
    couches = reg.pop('cachees')
    if not couches:
        reg['f'] = 'aucune'
    if reg.pop('binaire'):
        reg.update(init='W0', sortie='sigmoïdes', perte='BCE')
    else:
        reg.update(sortie='softmax', perte='entropie catégorielle')
    courbe = modeles[nom][1][:,2]
    ecart = np.abs(courbe[20:]-courbe[:-20])
    stable = None
    if len(ecart) and ecart[-1] < .005:
        echecs = np.flatnonzero(ecart >= .005)
        stable = 20 if not len(echecs) else int(echecs[-1])+21
    journal.append(dict(modele=nom, architecture='-'.join(map(str,(4,*couches,3))),
                        effectif=n_train, **reg, stabilisation=stable,
                        epoque_min_val=int(courbe.argmin())))
pd.DataFrame(journal).to_csv(out/'reglages.csv',index=False)
np.savez_compressed(out/'poids.npz', **poids)
pd.DataFrame(histoires,columns=['modele','epoque','loss_train','loss_val','acc_train','acc_val']).to_csv(out/'historique.csv',index=False)
# À partir d'ici les paramètres sont figés. Le test sert au bilan final.
def bilan(nom,lot,u,p):
    """Une ligne par classe réelle. Sa colonne contient toutes ses prédictions."""
    pred = p.argmax(1)
    C = confusion_matrix(y[u],pred,labels=[0,1,2])
    tp = C.diagonal()
    fp,fn = C.sum(0)-tp,C.sum(1)-tp
    tn = len(u)-tp-fp-fn
    # Si une espèce n'est jamais prédite, fixer sa précision à zéro.
    pr = tp/np.maximum(1,tp+fp)
    rec = tp/(tp+fn)
    f1 = 2*tp/(2*tp+fp+fn)
    sp = tn/(tn+fp)
    auc = roc_auc_score(Y[u],p,average=None)
    ap = average_precision_score(Y[u],p,average=None)
    for k,c in enumerate(noms):
        details.append([nom,lot,c,tp[k],fp[k],fn[k],tn[k],pr[k],rec[k],sp[k],f1[k],auc[k],ap[k],*C[k]])
    acc = tp.sum()/len(u)
    return dict(accuracy=acc,erreur=1-acc,precision=pr.mean(),rappel=rec.mean(),
                specificite=sp.mean(),f1=f1.mean(),auc=auc.mean(),ap=ap.mean())

details, lignes, predictions = [], [], []
for nom,(P,H,temps) in modeles.items():
    cfg = plans[nom]
    f = cfg.get('f','Tanh')
    b = cfg.get('binaire',False)
    seuil = np.flatnonzero(H[:,2]<=.2)
    for lot,u in dict(lots,train=cfg.get('indices',a)).items():
        perte,acc,p = evaluer(u,P,f,b)
        met = bilan(nom,lot,u,p)
        assert np.isclose(acc,met['accuracy'])
        lignes.append(dict(modele=nom,lot=lot,loss=perte,**met,secondes=temps,
                           parametres=sum(w.size for w in P),minimum_val=H[:,2].argmin(),
                           seuil_02=seuil[0] if len(seuil) and not b else None))
        if lot=='test':
            for k,q in zip(u,p):
                predictions.append([nom,k+1,noms[y[k]],noms[q.argmax()],*q])
R = pd.DataFrame(lignes)
R.to_csv(out/'scores.csv',index=False)
pd.DataFrame(details,columns=['modele','lot','classe','VP','FP','FN','VN','precision','rappel','specificite','f1','auc','ap',*noms]).to_csv(out/'classes_matrices.csv',index=False)
pd.DataFrame(predictions,columns=['modele','ligne','reel','predit',*noms]).to_csv(out/'predictions.csv',index=False)
print(R[R.modele==gagnant].round(4).to_string(index=False))

# Figures issues exclusivement des historiques et des scores calculés ci-dessus.
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.titleweight':'bold','axes.titlecolor':'#123450','axes.grid':True,
                     'grid.alpha':.16,'axes.axisbelow':True})
bleu,orange = '#155386','#cc5024'
couleurs = ['#087f79',orange,bleu,'#864a99','#b07d09']
def sauver(nom):
    plt.tight_layout()
    plt.savefig(out/(nom+'.png'),dpi=190,bbox_inches='tight')
    plt.close()

def pertes(n,ax,titre):
    H = modeles[n][1]
    ax.plot(H[:,0],H[:,1],color=bleu,label='Entraînement')
    ax.plot(H[:,0],H[:,2],color=orange,label='Validation')
    ax.set(title=titre,xlabel='Époque',ylabel='Perte moyenne',ylim=(0,None))
    ax.legend(fontsize=8)
fig,axs = plt.subplots(1,2,figsize=(9,3.1))
for n,ax,label in zip(['Captures','ANN'],axs,['Sigmoïdes • BCE','Softmax • perte catégorielle']):
    pertes(n,ax,label)
sauver('ann')
fig,axs = plt.subplots(1,3,figsize=(11,3.5))
for ax,n,title in zip(axs,['Sous',gagnant,'Sur'],['Sous-apprentissage','Modèle retenu','Surapprentissage']):
    pertes(n,ax,title)
axs[0].set_ylim(0,1.3)
axs[2].set_xscale('symlog',linthresh=10)
axs[2].set_xticks([0,10,100,1000],['0','10','100','1000'])
sauver('diagnostic')
fig,axs = plt.subplots(1,2,figsize=(9,3.6))
x = np.linspace(-4,4,301)
for n,f,c in zip(refs,actifs,couleurs):
    axs[0].plot(x,activation(x,f)[0],color=c,label=f)
    axs[1].plot(modeles[n][1][:,2],color=c,label=f)
axs[0].set(title='Réponse du neurone',xlabel='Entrée z',ylabel='Activation')
axs[1].set(title='Validation à réglages identiques',xlabel='Époque',ylabel='Perte')
for ax in axs: ax.legend(fontsize=8)
sauver('activations')
fig,axs = plt.subplots(1,2,figsize=(9,3.6))
for ax,(i,j),titre in zip(axs,[(0,1),(2,3)],['Sépales','Pétales']):
    for k,c in enumerate(noms):
        u = a[y[a]==k]
        ax.scatter(X[u,i],X[u,j],color=couleurs[k],label=c,alpha=.78,s=24)
    ax.set(title=titre+' • entraînement',xlabel='Longueur (cm)',ylabel='Largeur (cm)')
    ax.legend(fontsize=8)
sauver('mesures')
fig,axs = plt.subplots(1,2,figsize=(9,3.6))
for n,ax in zip(['ANN',gagnant],axs):
    # Coupe du modèle 4D en maintenant les sépales à leur moyenne du train.
    U,V = np.meshgrid(np.linspace(.5,7.5,180),np.linspace(0,2.8,140))
    grille = np.tile(sc.mean_,(U.size,1))
    grille[:,2:] = np.c_[U.ravel(),V.ravel()]
    dec = propagation(sc.transform(grille),modeles[n][0],plans[n].get('f','Tanh'))[0].argmax(1)
    ax.contourf(U,V,dec.reshape(U.shape),levels=[-.5,.5,1.5,2.5],colors=couleurs[:3],alpha=.24)
    for k,c in enumerate(noms):
        u = a[y[a]==k]
        ax.scatter(X[u,2],X[u,3],color=couleurs[k],s=16,label=c)
    ax.set(xlabel='Longueur du pétale (cm)',ylabel='Largeur (cm)',title=n.split('_')[0])
    ax.legend(fontsize=8)
sauver('frontieres')
fig,axs = plt.subplots(1,2,figsize=(9,3.9))
p = evaluer(t,modeles[gagnant][0],plans[gagnant]['f'],False)[2]
for k,c in enumerate(noms):
    cible,score = Y[t,k],p[:,k]
    fp,tp,_ = roc_curve(cible,score)
    pr,re,_ = precision_recall_curve(cible,score)
    axs[0].step(fp,tp,where='post',color=couleurs[k],lw=2.5-k*.6,
                label=f'{c}   {roc_auc_score(cible,score):.3f}')
    axs[1].step(re,pr,where='post',color=couleurs[k],lw=2.5-k*.6,
                label=f'{c}   {average_precision_score(cible,score):.3f}')
axs[0].plot([0,1],[0,1],'--',color='gray',label='Hasard')
axs[1].axhline(1/3,color='gray',ls='--',label='Prévalence')
axs[0].set(title='ROC • AUC par espèce',xlabel='Taux de faux positifs',ylabel='Rappel')
axs[1].set(title='Précision–rappel • AP',xlabel='Rappel',ylabel='Précision')
for ax in axs:
    ax.set(xlim=(-.025,1.025),ylim=(-.025,1.04))
    ax.legend(loc='lower left',fontsize=8)
sauver('roc_pr')
fig,axs = plt.subplots(1,2,figsize=(8,3.6))
for ax,n in zip(axs,['ANN',gagnant]):
    q = evaluer(t,modeles[n][0],plans[n].get('f','Tanh'),False)[2]
    C = confusion_matrix(y[t],q.argmax(1))
    ax.grid(False)
    ax.imshow(C,cmap='Blues',vmin=0,vmax=10)
    ax.set(xticks=range(3),yticks=range(3),xticklabels=noms,yticklabels=noms,
           xlabel='Prédiction',ylabel='Espèce réelle',title=n.split('_')[0]+' • test')
    ax.tick_params(labelsize=8)
    for (i,j),val in np.ndenumerate(C):
        ax.text(j,i,str(val),ha='center',va='center',color='white' if val>5 else bleu,fontsize=13)
sauver('matrices')
# Tableau complet de la grille. Une couleur sombre indique une faible perte.
fig,axs = plt.subplots(1,5,figsize=(12,3.2),sharey=True)
valeurs = R[R.lot=='validation'].set_index('modele')
for ax,f in zip(axs,actifs):
    G = np.array([[valeurs.loc[f'{f}_{i}_{r}','loss'] for r in pas] for i in inits])
    ax.grid(False)
    ax.imshow(np.log1p(G),cmap='YlGnBu_r',vmin=0,vmax=1.1,aspect='auto')
    ax.set(xticks=range(4),xticklabels=['.001','.01','.1','.5'],yticks=range(5),
           yticklabels=inits,title=f,xlabel='Pas')
    for (i,j),val in np.ndenumerate(G):
        ax.text(j,i,f'{val:.2f}',ha='center',va='center',fontsize=8,
                color='white' if val<.62 else '#112a43')
axs[0].set_ylabel("Initialisation")
fig.suptitle("Perte de validation après 200 époques",fontweight="bold",color=bleu)
sauver('grille')

# Schéma topologique : chaque trait est un poids, son tracé ne code pas sa valeur.
fig, axes = plt.subplots(1,2,figsize=(10,4.1))
for ax, dims, titre in zip(axes, [(4,3),(4,8,3)], ["ANN  •  15 paramètres","MLP  •  67 paramètres"]):
    xs = np.linspace(.16,.80,len(dims))
    ys = [np.linspace(.5+.056*(m-1),.5-.056*(m-1),m) for m in dims]
    for j in range(len(xs)-1):
        for u in ys[j]:
            for w in ys[j+1]:
                ax.plot(xs[j:j+2],[u,w],lw=.85,color='#91aebf',zorder=1)
    for j,x in enumerate(xs):
        ax.scatter([x]*dims[j],ys[j],s=210,color=bleu if j==0 else orange if j==len(xs)-1 else couleurs[0],zorder=2)
        ax.text(x,.02,['Entrées','Softmax'][j] if len(xs)==2 else ['Entrées','Leaky ReLU','Softmax'][j],ha='center',fontsize=10)
    for k, lib in enumerate(['LS','lS','LP','lP']):
        ax.text(.115,ys[0][k],lib,ha='right',va='center')
    for k, lib in enumerate(noms):
        ax.text(.84,ys[-1][k],lib,va='center',fontsize=9)
    ax.set(xlim=(0,1.05),ylim=(-.02,1),title=titre)
    ax.axis('off')
sauver('architectures')
