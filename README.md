# Classification Iris avec NumPy

Le rapport PDF et sa version Word figurent dans ce dossier. Les essais déjà exécutés sont disponibles dans resultats. Pour une lecture rapide, ouvrir les cinq images fiche_*.png. Elles réunissent les pertes, la matrice de confusion, la ROC et la précision–rappel.

## Exécution sous Windows

Extraire toute l’archive, ouvrir un terminal dans Iris et utiliser Python 3.12. Ces commandes créent un environnement local qui ne modifie pas les autres projets.

```powershell
py -3.12 -m venv env
.\env\Scripts\python.exe -m pip install -r requirements.txt
.\env\Scripts\python.exe projet_iris.py
.\env\Scripts\python.exe verifier.py
.\env\Scripts\python.exe explorer.py
```

Sous macOS ou Linux, créer l’environnement avec python3.12 -m venv env puis remplacer le chemin vers python.exe par env/bin/python. Une connexion est utile pour installer les paquets. Les expériences fonctionnent ensuite hors ligne.

## Comprendre les essais

- projet_iris.py contient les fonctions, leurs dérivées, la propagation, les gradients, les optimiseurs, les expériences et les figures. Une nouvelle exécution remplace les résultats calculés, sans modifier le rapport.
- La liste inits règle les échelles, pas définit les quatre vitesses et plans regroupe les essais. Ajouter par exemple une entrée plans['MonEssai'] = dict(f='ELU', init='He', eta=.05, cachees=(16,), epochs=300) juste avant la boucle d’entraînement. Conserver les cinq références pour la comparaison contrôlée.
- Les noms de la grille indiquent activation, initialisation et pas. Les autres variantes partent de Tanh, Xavier, 0,1, 8 unités cachées, lot 90, 200 époques et graine 42. Les exceptions sont définies dans plans. La variante Sur emploie les cinq premiers indices de chaque espèce du train dans partitions.csv. Arret rejoue les deux premières époques. Sa durée correspond au rejeu.
- Le programme choisit parmi les cinq références sur la perte de validation. Ne pas changer les choix à partir du test publié. Pour une nouvelle étude indépendante, prévoir un nouveau test externe.
- verifier.py compare les résultats de chaque modèle avec les fonctions de scikit-learn. explorer.py accepte aussi les identifiants exacts de scores.csv, par exemple python explorer.py "ELU_grand_0.1" "Leaky ReLU_Xavier_0.1" Sur Sous.
- Les huit figures principales sont commentées dans le rapport. Les fiches supplémentaires emploient les mêmes conventions. Pour comparer deux modèles, examiner la perte de validation, puis les erreurs hors diagonale et les courbes par espèce. Une courbe ROC proche du coin supérieur gauche indique un meilleur classement.
- Dans poids.npz, les indices pairs sont les matrices et les impairs les biais. Exemple avec NumPy : np.load('resultats/poids.npz')['Tanh_Xavier_0.1_final_0']. Les fichiers de résultats utilisent la virgule comme séparateur et le point décimal.

## Provenance

Iris, R. A. Fisher, UCI, https://doi.org/10.24432/C56C76, CC BY 4.0, https://creativecommons.org/licenses/by/4.0/. Version corrigée de sklearn.datasets.load_iris, reformatée en ajoutant biais et indicateurs de classe. reconstruire.py permet de vérifier ou créer NewIris.csv. Ce fichier remplace celui mentionné dans les captures, non fourni. Les références, les adaptations du code de cours et l’assistance de ChatGPT sont détaillées en annexe du rapport.

## Retrouver les éléments du devoir

Les pages 2 et 3 décrivent les données et le partage. Les pages 4 à 9 couvrent les modèles et les tableaux A, B et C. Les pages 10 à 14 expliquent le diagnostic et les résultats. Les pages 15 à 17 documentent le code, les architectures, les prédictions et le critère de stabilisation. La page 18 rassemble les réponses aux treize questions.

- reglages.csv donne une ligne par variante. Le champ f décrit la fonction cachée, eta le pas et opt l’optimiseur. La stabilisation indique la première époque à partir de laquelle la différence absolue entre les pertes de validation à 20 époques d’intervalle reste sous 0,005 jusqu’à la fin. Une case vide indique que le critère n’est pas atteint. Cela peut aussi arriver lorsque l’essai dure moins de 20 époques.
- qualite_train.csv donne les quartiles et les bornes de détection des observations atypiques. moyennes_especes.csv donne les moyennes par espèce sur le train.
- architectures.png compare les deux réseaux. Chaque trait est un coefficient et chaque point est une entrée ou un neurone. Les biais sont comptés dans les totaux.
- Le diaporama de soutenance accompagne le dossier séparément. Les scripts s’exécutent sans ce diaporama.
