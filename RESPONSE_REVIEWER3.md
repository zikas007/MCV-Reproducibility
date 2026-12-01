# Réponse au reviewer 3 — révision majeure

## 1. Positionnement et nouveauté — traité dans le texte, vérification partielle
La comparaison conceptuelle a été étendue à CVNN, DBCV, DCVI, DCSI et GPVI. La revendication est limitée à la combinaison spécifique B, E, F et multiéchelle. CVNN-L, GPVI-R et deux conventions DCSI ont été calculés sur les 1 807 candidats externes. Ces réimplémentations ne sont pas certifiées par les auteurs ; DCVI reste une comparaison conceptuelle. DBCV officiel : installation impossible ici, script et workflow fournis, non exécutés.

## 2. Validation externe et cas d'échec — traités sur le périmètre ciblé
MCV reproduit 16/26, RMSE 1,0328, ARI 0,7822. CVNN-L et GPVI-R ont des RMSE inférieurs. Analyse des composantes et courbes pour Parabolic, MK2, TwoSplashes ; extension Kmax 10 à 30 pour ces trois jeux et DS1. MK2 passe de 8 à 12 clusters ; autres sélections stables. Cette analyse n'est pas une extension exhaustive à 30 sur 26 datasets. Pas de retouche de MCV.

## 3. Ablation et sensibilité — traitées
B seul, sans B, sans E, sans F, pondération uniforme/taille, cinq échelles isolées, grilles réduites, contacts 5/10/20 %, taille de composante 2/3/5, taille minimale de cluster 3/5/10. L'ablation montre un effet positif de F sur l'ARI par rapport à l'agrégation pondérée sans F, mais une dégradation du RMSE. La supériorité systématique du multiéchelle n'est pas établie.

## 4. Statistiques — traitées avec réserves
Tests exacts appariés de McNemar et Holm sur huit comparaisons : aucune significative à 5 %. Bootstrap par quatre collections (5 000 réplications), interprétation exploratoire. Ne pas assimiler les 42 cas ayant participé à la sélection à une validation indépendante finale.

## 5. Extension du champ — partiellement traitée
Iris, Wine, Breast Cancer : 205 nouveaux candidats ; les classes ne garantissent pas les structures géométriques. Glass (60 candidats archivés) non vérifié contre UCI. Aucun nouveau corpus géométrique indépendant au-delà des 26 cas déjà utilisés. DS10/DS11 et annotations alternatives non évalués : limites explicites.

## 6. Reproductibilité et dépôt — calculs traités, dépôt non réalisé
124 cas synthétiques, 9 389 candidats rejoués avec différence numérique nulle pour MCV et ARI archivés ; 127 cas et 9 594 affectations rejouées en incluant les trois nouveaux jeux réels. Sauvegarde des vecteurs, paramètres, graines, hashes, temps et RSS, 127 panneaux graphiques, courbes de tous les indices en CSV. Les mesures de ressources ne constituent pas une comparaison isolée par indice. Glass conservé séparément et non rejoué. Dossier GitHub prêt à importer sous réserve de contrôle des droits et métadonnées. Aucun dépôt accessible au connecteur GitHub ; aucun DOI ou dépôt public créé. Les auteurs doivent valider les métadonnées et autoriser la publication, puis exécuter les vérifications officielles encore ouvertes. Voir PUBLISH_FR.md.

## Conclusion
Révision substantielle du texte et du protocole accomplie. Les six remarques ont été traitées dans la rédaction et/ou par expériences, mais plusieurs restent scientifiquement ouvertes. Le manuscrit est une version de travail, non une version prête pour soumission finale.
