# Publication sur GitHub et Zenodo

Ce dossier est une préversion à contrôler. Avant publication publique, valider avec les coauteurs les métadonnées, les droits sur les données et leurs dérivés, la licence du code original (MIT envisageable si tous les titulaires l'approuvent), ainsi que la vérification officielle des comparateurs. Aucune licence ni aucun DOI ne sont attribués par ce dossier.

1. Se connecter à https://github.com/new sous le compte souhaité. Créer `MCV-Reproducibility`, initialement privé, vide (sans README ni licence initiale). Donner au connecteur ChatGPT accès à ce dépôt si l'on souhaite le modifier depuis ChatGPT. Alternative : GitHub Desktop ou terminal Git.
2. Extraire le ZIP du dépôt dans un dossier. Ouvrir Git Bash / PowerShell dans le dossier contenant README.md. Vérifier `git --version`. Exécuter :

```bash
git init -b main
git add .
git commit -m "Add MCV reproducibility artifact for reviewer revision"
git remote add origin https://github.com/zikas007/MCV-Reproducibility.git
git push -u origin main
```

Adapter le compte et le nom si différents. Authentification GitHub Desktop, Git Credential Manager ou `gh auth login` si disponible ; ne pas partager de mot de passe ou token avec ChatGPT. Si Git réclame identité, configurer `git config user.name` et `git config user.email` avec ses propres valeurs. Si `origin` existe, utiliser `git remote set-url origin ...`. Ne jamais forcer un push sur un dépôt existant.

3. GitHub > Actions > Official DBCV numerical verification > Run workflow. Télécharger l'artefact `official-dbcv-verification`, vérifier 1 807 scores finis sur 26 datasets et analyser les différences. L'exécution n'a pas encore été faite. Vérifier aussi les autres comparateurs contre leurs sources de référence.
4. Compléter CITATION.cff (auteurs, ORCID, titre, version, licence validée), contrôler les droits sur les fichiers `labels.npz`, les plots et les résultats dérivés, retirer les contenus non redistribuables, puis passer le dépôt en public lorsque prêt. Créer une release `v1.0.0` après validation (ne pas appeler la préversion finale).
5. Option recommandée GitHub + Zenodo : se connecter sur https://zenodo.org/ avec GitHub, activer le dépôt dans le panneau GitHub de Zenodo, puis créer/publier une release GitHub. Zenodo archive la release et attribue un DOI lorsque le dépôt est effectivement publié. Vérifier le record, les auteurs, la version et les droits. Pour une release existante, une nouvelle release peut être nécessaire après activation.
6. Alternative : déposer manuellement sur https://zenodo.org/ via New upload, sélectionner Software, ajouter le ZIP validé, le titre, les créateurs, ORCID, description, version, licence et URL GitHub. Réserver un DOI dans le brouillon si nécessaire ; publier uniquement après vérification. Ne pas citer un DOI réservé comme un record publié. Ne pas créer deux records concurrents pour la même version sans raison.
7. Ajouter au manuscrit la véritable URL du dépôt et le DOI de la version archivée. Exécuter les vérifications encore ouvertes avant de présenter le dépôt comme entièrement reproductible.

Documentation officielle : https://docs.github.com/en/repositories/working-with-files/managing-files/adding-a-file-to-a-repository ; https://docs.github.com/en/repositories/archiving-a-github-repository/referencing-and-citing-content ; https://help.zenodo.org/docs/deposit/create-new-upload/ .
