# PROJET DE VISION PAR ORDINATEUR AVANCÉE

## VisionQC AI — Détection et Localisation Industrielle de Défauts par Apprentissage Profond

> **Sous-titre :** Inspection visuelle automatisée sans exemples de défauts à l'entraînement (détection d'anomalies *one-class*) avec génération de cartes de chaleur, localisation pixel-par-pixel et comparaison multi-modèles sur le benchmark industriel MVTec AD.

- **Auteurs :** `[Prénom NOM]` · `[Prénom NOM]`
- **Formation :** 3e année cycle ingénieur en informatique · `[Filière / Groupe]`
- **Année universitaire :** `2025–2026`
- **Dépôt du projet :** `[Lien vers votre dépôt GitHub / GitLab]`

---

## Plan de la présentation

1. **Problème et objectifs**
2. **Idée et approche proposée**
3. **Étapes de réalisation**
4. **Ressources et reproductibilité**
5. **Résultats et démonstration**
6. **Erreurs et solutions**
7. **Conclusion et perspectives**

---

# PARTIE 1 · PROBLÈME ET OBJECTIFS

## 1.1 Domaine d’application et problème à résoudre

- **Domaine d’application :** Industrie 4.0 — Contrôle qualité visuel automatisé (*Automated Optical Inspection*, AOI) sur chaînes de production manufacturières.
- **Contexte réel :**
  - **Qui a ce problème ?** Les usines de fabrication (emballage verre, visserie/fixations, métallurgie, électronique, automobile).
  - **Où et pourquoi ?** En fin de ligne de production, l'inspection humaine est lente, coûteuse, fatigante et sujette aux erreurs sur des micro-défauts (fissures, rayures, contaminations, pièces déformées). Par ailleurs, les défauts industriels sont **rares, imprévisibles et très variés**, ce qui rend presque impossible la constitution d'un dataset supervisé couvrant tous les défauts possibles.

### Architecture fonctionnelle (Entrée → Système → Sortie)

| Composant | Description précise dans VisionQC AI |
|---|---|
| **Entrée** | Image RGB ou niveaux de gris (`.png`, `.jpg`, `.bmp`, `.webp`, `.tiff`, max 10 Mo) d'une pièce industrielle prise en vue fixe (`700×700` à `1024×1024`, redimensionnée en `256×256`), accompagnée de sa catégorie (`bottle`, `screw`, `metal_nut`) et du modèle choisi. |
| **Système** | Pipeline de détection d'anomalies *one-class* basé sur **PyTorch + Anomalib 2.8.0**, intégrant trois architectures de référence (**PatchCore**, **PaDiM**, **EfficientAD**) exposées via une API **FastAPI** (cache mémoire LRU GPU) et une interface SaaS **React + TypeScript**. |
| **Sortie** | Décision binaire (**Normal** / **Defective**), **score d'anomalie** vs **seuil calibré**, **carte de chaleur (heatmap)**, **superposition de localisation (overlay avec contours)**, **surface défectueuse (%)**, **nombre de régions**, **sévérité** (*None / Minor / Moderate / Severe*), **temps d'inférence (ms)**, et **historique auditable SQLite** + **certificat PDF imprimable**. |

### Problème à résoudre et contraintes
Le système doit automatiquement classifier une pièce industrielle comme **normale** ou **défectueuse** et **localiser précisément la zone anormale au niveau pixel**, sous les contraintes suivantes :
1. **Apprentissage uniquement sur images normales (*one-class*) :** aucune image défectueuse n'est disponible durant l'entraînement.
2. **Aucune fuite de données (*zero test leakage*) :** les seuils de décision ne doivent jamais être calibrés sur le jeu de test.
3. **Défauts minuscules et variés :** sur la catégorie `screw`, la surface moyenne d'un défaut représente seulement **0,34 %** de l'image.
4. **Contrainte matérielle réaliste :** entraînement et inférence en temps quasi réel sur un GPU grand public de **4 Go de VRAM** (NVIDIA GeForce GTX 1650).

---

## 1.2 Intérêt, difficultés et objectifs du projet

### Intérêt et enjeux
- **Qualité & sécurité :** réduire les pièces défectueuses livrées aux clients (zéro défaut) et automatiser un contrôle répétitif 24/7.
- **Coût d'annotation quasi nul :** déployer un modèle sur une nouvelle ligne industrielle ne nécessite que ~200 images de pièces *saines*, sans annoter manuellement des défauts rares.
- **Explicabilité visuelle :** fournir à l'opérateur qualité une carte de chaleur et un contour précis du défaut plutôt qu'une simple décision boîte noire.

### Difficultés scientifiques et techniques
1. **Déséquilibre extrême / absence d'anomalies à l'entraînement** (problème *unsupervised / one-class*).
2. **Hétérogénéité des catégories :** objets alignés en couleur (`bottle`, `metal_nut`) vs objets en niveaux de gris avec rotations arbitraires et micro-défauts (`screw`).
3. **Calibration de seuil sans jeu de test :** choisir un seuil statistique robuste à partir uniquement d'images normales de validation.
4. **Compromis précision / vitesse / mémoire :** concilier de gros modèles mémoire (PatchCore ~300 Mo, PaDiM ~326 Mo) avec une VRAM limitée à 4 Go lors de la comparaison simultanée de 3 modèles.

### Objectifs mesurables du projet
1. **Pipeline de données rigoureux :** valider 100 % des images et masques vérité terrain (`0` corruption, `0` masque manquant) et isoler strictement train / validation / test.
2. **Performance de détection :** atteindre un **Image AUROC moyen ≥ 0,95** et un **Pixel AUROC moyen ≥ 0,95** sur les 3 catégories (`bottle`, `screw`, `metal_nut`).
3. **Comparaison scientifique équitable :** implémenter et comparer 3 approches officielles (**PatchCore**, **PaDiM**, **EfficientAD**) sur le même protocole expérimental (AUROC image/pixel, F1, AUPRO, latence GPU, taille checkpoint).
4. **Application complète déployable localement :** livrer une plateforme web interactive (FastAPI + SQLite + React/TypeScript) permettant l'upload, l'inspection temps réel, la comparaison 3 modèles, l'audit historique et l'export PDF/CSV/JSON.

### Résultats attendus
- Rapports automatisés de validation de dataset et graphiques EDA.
- 9 modèles entraînés et sauvegardés (`3 architectures × 3 catégories`) avec métriques réelles non fabriquées.
- Application web industrielle **VisionQC AI** complète, testée de bout en bout.

---

# PARTIE 2 · IDÉE ET APPROCHE PROPOSÉE

## 2.1 Principe général de la solution

### Idée directrice
Au lieu d'apprendre à reconnaître chaque type de défaut (ce qui est impossible en milieu industriel), nos modèles apprennent une **représentation compacte de la « normalité »** à partir d'images saines extraites par des réseaux convolutifs pré-entraînés (ou par distillation Student-Teacher). Lors de l'inspection d'une nouvelle pièce, toute région locale dont les caractéristiques s'écartent significativement de la distribution normale reçoit un **score d'anomalie élevé**, permettant simultanément la **détection image** et la **localisation pixel**.

### Schéma du pipeline complet

```mermaid
flowchart LR
    A["Image d'entrée\n(PNG/JPG, 700-1024px)"] --> B["Validation & Prétraitement\n(RGB, Resize 256×256,\nNormalisation ImageNet*)"]
    B --> C{"Modèle sélectionné\n(Anomalib 2.8.0 / PyTorch)"}
    C --> C1["PatchCore\nWideResNet50-2 + Coreset + k-NN"]
    C --> C2["PaDiM\nResNet18 + Gaussienne + Mahalanobis"]
    C --> C3["EfficientAD\nTeacher-Student + Autoencodeur"]
    C1 & C2 & C3 --> D["Post-traitement\nScore vs Seuil (val_normal)\nHeatmap JET + Contours OpenCV\nSurface % & Sévérité"]
    D --> E["Sorties VisionQC AI\nNormal/Defective + Visualisation\n+ Historique SQLite + PDF/JSON"]
```
*\*Note : PatchCore et PaDiM appliquent la normalisation ImageNet en entrée ; EfficientAD reçoit des tenseurs `[0, 1]` car il normalise en interne dans son `forward()`.*

---

## 2.2 Choix techniques, apports personnels et limites

### Justification des choix (3 architectures complémentaires)

| Modèle | Principe algorithmique | Pourquoi ce choix ? |
|---|---|---|
| **PatchCore** *(Roth et al., CVPR 2022)* | Extraction multi-échelles (`layer2`, `layer3` de `WideResNet50-2`), banque de mémoire sous-échantillonnée par **Greedy Coreset**, distance **k-NN** (`k=9`). | État de l'art en précision et localisation ; **invariant aux translations/rotations** grâce à la recherche globale sur les patchs (crucial pour `screw`). |
| **PaDiM** *(Defard et al., ICPR 2021)* | Extraction (`layer1–3` de `ResNet18`, réduction aléatoire à `d=100` features), modélisation par **Gaussienne multivariée par patch**, distance de **Mahalanobis**. | **Ultra-rapide à l'inférence (~9 ms/image)** et léger à ajuster ; excellente baseline probabiliste sur objets bien alignés. |
| **EfficientAD** *(Batzner et al., WACV 2024)* | Architecture **Student-Teacher (PDN-Small) + Autoencodeur**, entraînée par descente de gradient sur images normales uniquement. | **Checkpoint ultra-compact (30,8 Mo, ~10× plus petit)**, chargement quasi instantané (`0,11 s`), très forte capacité à détecter les anomalies structurelles et logiques. |

### Alternatives envisagées et raisons de leur rejet
- **Classification supervisée classique (ResNet / YOLO entraîné sur défauts) :** rejetée car nécessite des centaines d'exemples annotés pour chaque type de défaut et échoue sur tout nouveau défaut inconnu.
- **Autoencodeur simple (reconstruction pixel L2/SSIM) :** rejeté car reconstruit souvent trop bien les petits défauts et produit des cartes floues avec un AUROC inférieur aux méthodes à features profondes.
- **Ré-implémentation naïve "from scratch" :** rejetée au profit des implémentations officielles **Anomalib 2.8.0** (Intel Open Edge Platform) pour garantir la fidélité scientifique des algorithmes.

### Nos modifications et ajouts personnels
1. **Protocole strict anti-fuite de données (`splits.json` + `calibrate_normal_threshold`) :** remplacement du comportement par défaut d'Anomalib (`val_split_mode="same_as_test"`) par un split reproductible 85/15 sur `train/good` uniquement, avec calibration statistique des seuils (`max(mean + 3σ, p99)`).
2. **Adaptation GPU 4 Go VRAM :** utilisation de **PatchCore-1%** (`coreset_sampling_ratio=0.01`) sur `screw` et conception d'un **`ModelRegistry` thread-safe avec cache LRU GPU** (`max_gpu_models=3`, déchargement intelligent vers la RAM CPU sans jamais relire le disque).
3. **Statistiques de localisation temps réel :** calcul OpenCV de la surface défectueuse (`defect_area_pct`), du nombre de régions connexes (`defect_region_count`) et du niveau de sévérité (*None / Minor / Moderate / Severe*).
4. **Plateforme SaaS complète VisionQC AI :** backend FastAPI (8 endpoints REST + SQLite avec persistance des heatmaps/overlays) + frontend React/TypeScript (5 pages + Settings, slider de comparaison avant/après, zoom Lightbox, sélecteur d'échantillons en 1 clic, galerie ROC/Matrice de confusion, export CSV/JSON/PDF).

### Limites identifiées
- **Sensibilité au changement de domaine (*Domain Shift*) :** une photo prise hors du banc caméra fixe (ex. photo Google avec éclairage/fond différent) est classée *Defective* (comportement attendu d'un modèle *one-class*).
- **Rappel conservateur sur micro-défauts (`screw`) :** le seuil normal-only `mean + 3σ` privilégie une très haute précision (`93–100 %`) au détriment du rappel sur PaDiM et EfficientAD.

---

# PARTIE 3 · ÉTAPES DE RÉALISATION

## 3.1 Les 6 étapes de réalisation

1. **Audit matériel & Recherche du dataset :** inspection de l'environnement Windows/Python 3.11/GTX 1650 (4 Go VRAM) et sélection de 3 catégories complémentaires de **MVTec AD** (`bottle`, `screw`, `metal_nut`).
2. **Préparation & validation des données (`ml/data/`) :** vérification d'intégrité des 1 107 images et 275 masques vérité terrain, détection de corruption/dimensions, génération de graphiques EDA et création du split reproductible `ml/data/splits.json` (`seed=42`).
3. **Environnement technique isolé :** création d'un `.venv` Python 3.11 avec **PyTorch 2.14.1+cu126** (CUDA activé sur GTX 1650), **Anomalib 2.8.0**, **OpenCV**, **FastAPI**, et frontend **React 19 + TypeScript + Vite 6 + Tailwind v4**.
4. **Mise en place des modèles (`ml/models/`) :** implémentation modulaire unifiée de **PatchCore**, **PaDiM** et **EfficientAD** (fit/train, calibration validation, sauvegarde/rechargement checkpoint, inférence chronométrée).
5. **Exécution et expérimentations (`ml/evaluation/`) :** entraînement/ajustement des **9 checkpoints** (`3 modèles × 3 catégories`), évaluation unifiée (Image/Pixel AUROC, Precision, Recall, F1, AUPRO, latence, VRAM) et génération des courbes ROC, matrices de confusion et grilles visuelles.
6. **Intégration applicative, UI/UX & tests (`backend/`, `frontend/`) :** développement de l'API FastAPI + SQLite, refonte complète du dashboard industriel **VisionQC AI**, et exécution de suites automatisées de tests d'intégration et cas limites (`backend/test_api.py`, `backend/test_integration.py`, `backend/test_upgrades.py`).

---

## 3.2 Dataset et prétraitement des données

| Élément | Détails exacts du projet |
|---|---|
| **Source et lien** | **MVTec Anomaly Detection (MVTec AD)** — https://www.mvtec.com/company/research/datasets/mvtec-ad |
| **Licence** | **CC BY-NC-SA 4.0** (usage académique et recherche non commerciale) |
| **Taille (3 catégories)** | **1 107 images** + **275 masques binaires** : `bottle` (`292` img, `900×900` RGB, 3 types de défauts, aire défaut moy. **7,62 %**), `screw` (`480` img, `1024×1024` niveaux de gris `L`, 5 types de défauts, aire moy. **0,34 %**), `metal_nut` (`335` img, `700×700` RGB, 4 types de défauts, aire moy. **14,49 %**). **0 fichier corrompu, 0 masque manquant.** |
| **Annotations** | Organisation officielle MVTec AD : dossiers `train/good/`, `test/good/`, `test/<type_defaut>/`, et masques binaires pixel-par-pixel `ground_truth/<type_defaut>/<id>_mask.png` annotés par MVTec Software GmbH. |
| **Découpage** | `train/good` (749 images normales) découpé de manière reproductible (`seed=42`) en **85 % Train Normal (637)** et **15 % Val Normal (112)** (`bottle`: 178/31, `screw`: 272/48, `metal_nut`: 187/33). **Jeu de test strictement isolé :** `83` normales + `275` défectueuses (**358 images**). |
| **Prétraitements** | Conversion forcée en **RGB** (gère nativement le mode `L` de `screw`), redimensionnement bilinéaire **`256×256`** pour les images et plus proche voisin (`NEAREST`) + binarisation `{0, 1}` pour les masques. Normalisation ImageNet (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`) pour PatchCore/PaDiM ; tenseurs `[0, 1]` pour EfficientAD. |
| **Augmentations** | Aucune augmentation destructive sur PatchCore/PaDiM (préserve la distribution spatiale exacte). Pour **EfficientAD** : augmentations de luminosité/contraste/saturation (`U(0.8, 1.2)`) sur l'autoencodeur + génération de patchs hors-distribution (*patch shuffle 4×4 + ColorJitter + permutation de canaux*) pour le terme de pénalité *student*. |

---

# PARTIE 4 · RESSOURCES ET REPRODUCTIBILITÉ

## 4.1 Ressources utilisées

| Ressource | Lien ou référence exacte |
|---|---|
| **Librairie Deep Learning (Anomalib)** | Intel Open Edge Platform — Anomalib v2.8.0 : https://github.com/open-edge-platform/anomalib |
| **Dataset** | MVTec AD : https://www.mvtec.com/company/research/datasets/mvtec-ad |
| **Articles scientifiques** | 1) Bergmann et al., *MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection*, CVPR 2019.<br>2) Roth et al., *Towards Total Recall in Industrial Anomaly Detection (PatchCore)*, CVPR 2022.<br>3) Defard et al., *PaDiM: a Patch Distribution Modeling Framework for Anomaly Detection and Localization*, ICPR 2021.<br>4) Batzner et al., *EfficientAD: Accurate Visual Anomaly Detection at Millisecond-Level Latencies*, WACV 2024. |
| **Environnement technique exact** | Windows 10/11 · **Python 3.11.3** · **PyTorch 2.14.1+cu126** · **torchvision 0.29.1+cu126** · **Anomalib 2.8.0** · **timm 1.0.31** · **OpenCV 5.1.0** · **scikit-learn 1.9.1** · **FastAPI 0.165.0** · **Node.js v24.21.0** · **React 19.1** · **TypeScript 5.8** · **Vite 6.4** · **Tailwind CSS 4.1** · **Recharts 2.15** · GPU **NVIDIA GeForce GTX 1650 (4 Go VRAM)**. |
| **Notre dépôt** | `[URL GitHub]` — Structure modulaire : `ml/data/`, `ml/models/{patchcore,padim,efficientad}/`, `ml/evaluation/`, `ml/inference/`, `backend/`, `frontend/`, `reports/`, `requirements.txt`, `README.md`. |

## 4.2 Distinction : Développé par nous vs Ressources externes

### Développé par nous
- **Pipeline données (`ml/data/`) :** `config.py`, `validator.py`, `dataset.py`, `visualizer.py`, `prepare_dataset.py` (validation complète, splits reproductibles, EDA, rapports Markdown/JSON).
- **Pipelines modèles & évaluation (`ml/models/`, `ml/evaluation/`) :** `common.py` (calibration normal-only, métriques image/pixel/AUPRO, rendu heatmap/overlay, courbes ROC & matrices de confusion), `patchcore/`, `padim/`, `efficientad/` (wrapper d'entraînement, sauvegarde/rechargement checkpoints), `compare_models.py`.
- **Inférence & Backend (`ml/inference/`, `backend/`) :** `registry.py` (cache LRU GPU 4 Go, calcul surface défectueuse & sévérité), `database.py` (SQLite + migrations), `image_service.py` (validation uploads & persistance PNG), `routes/api.py`, `schemas/api.py`, `main.py`, suites de tests (`test_api.py`, `test_integration.py`, `test_upgrades.py`).
- **Frontend VisionQC AI (`frontend/src/`) :** design system complet, `Layout.tsx`, `Toast.tsx`, `ImageLightbox.tsx`, `ImageComparisonSlider.tsx`, `ImageDropzone.tsx`, `SampleStrip.tsx`, et les 6 pages (`DashboardPage`, `InspectPage`, `ComparePage`, `HistoryPage`, `PerformancePage`, `SettingsPage`).

### Provenant de ressources externes
- **Architectures & poids pré-entraînés :** classes `Patchcore`, `Padim`, `EfficientAdModel` et métrique `_AUPRO` de la librairie **Anomalib 2.8.0** ; poids ImageNet `wide_resnet50_2` et `resnet18` via `timm` / HuggingFace ; poids pré-entraînés du *Teacher* PDN-Small (`pretrained_teacher_small.pth`) fournis par Anomalib.
- **Données :** images et masques vérité terrain du dataset **MVTec AD** (MVTec Software GmbH).

## 4.3 Commandes de reproductibilité

```powershell
# 1. Validation & préparation du dataset
.\.venv\Scripts\python.exe -m ml.data.prepare_dataset

# 2. Entraînement / ajustement & évaluation (exemples)
.\.venv\Scripts\python.exe -m ml.models.patchcore.train_eval --category bottle
.\.venv\Scripts\python.exe -m ml.models.patchcore.train_eval --category screw --coreset-ratio 0.01
.\.venv\Scripts\python.exe -m ml.models.padim.train_eval --category bottle
.\.venv\Scripts\python.exe -m ml.models.efficientad.train_eval --category bottle --max-epochs 20

# 3. Rapport comparatif unifié
.\.venv\Scripts\python.exe -m ml.evaluation.compare_models

# 4. Lancement de l'application (2 terminaux)
.\.venv\Scripts\uvicorn.exe backend.main:app --host 127.0.0.1 --port 8000
cd frontend ; npm run dev -- --host 127.0.0.1 --port 5173
```

---

# PARTIE 5 · RÉSULTATS ET DÉMONSTRATION

## 5.1 Résultats quantitatifs réels (Jeux de test MVTec AD)

### Résultats détaillés par catégorie

| Catégorie | Modèle | Image AUROC | Precision | Recall | F1-Score | Pixel AUROC | AUPRO | Inférence (ms) | Chargement (s) | Checkpoint (Mo) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `bottle` | **PatchCore** | **1,0000** | 1,0000 | 1,0000 | **1,0000** | **0,9854** | **0,9453** | 61,45 | 2,07 | 308,7 |
| `bottle` | **PaDiM** | 0,9976 | 1,0000 | 0,9365 | 0,9672 | 0,9776 | 0,9220 | **9,78** | 0,57 | 326,3 |
| `bottle` | **EfficientAD** | **1,0000** | 1,0000 | 0,9683 | 0,9839 | 0,9722 | 0,9006 | 57,71 | **0,09** | **30,8** |
| `screw` | **PatchCore** *(1%)* | **0,9522** | 0,9700 | 0,8151 | **0,8858** | **0,9829** | 0,9216 | 23,42 | 3,30 | 127,7 |
| `screw` | **PaDiM** | 0,7518 | 0,9333 | 0,2353 | 0,3758 | 0,9730 | 0,8932 | **9,05** | 0,58 | 326,3 |
| `screw` | **EfficientAD** | 0,8920 | 1,0000 | 0,3109 | 0,4744 | 0,9796 | **0,9394** | 68,64 | **0,13** | **30,8** |
| `metal_nut` | **PatchCore** | **0,9961** | 0,9892 | 0,9892 | **0,9892** | **0,9865** | **0,9406** | 62,28 | 2,17 | 319,5 |
| `metal_nut` | **PaDiM** | 0,9448 | 0,9710 | 0,7204 | 0,8272 | 0,9418 | 0,8553 | **8,81** | 0,66 | 326,3 |
| `metal_nut` | **EfficientAD** | 0,9604 | 0,9877 | 0,8602 | 0,9195 | 0,9216 | 0,7925 | 67,12 | **0,11** | **30,8** |

### Macro-moyenne sur les 3 catégories

| Modèle | Avg Image AUROC | Avg F1 | Avg Pixel AUROC | Avg AUPRO | Avg Inférence (ms) | Avg Chargement (s) | Taille moy. (Mo) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **PatchCore** | **0,9828** | **0,9583** | **0,9849** | **0,9358** | 49,05 | 2,51 | 252,0 |
| **PaDiM** | 0,8981 | 0,7234 | 0,9641 | 0,8902 | **9,22** | 0,60 | 326,3 |
| **EfficientAD** | 0,9508 | 0,7926 | 0,9578 | 0,8775 | 64,49 | **0,11** | **30,8** |

### Figures prêtes à insérer dans vos slides
- Comparaison Image AUROC : `reports/evaluation/image_auroc_comparison.png`
- Comparaison Pixel AUROC : `reports/evaluation/pixel_auroc_comparison.png`
- Comparaison AUPRO : `reports/evaluation/aupro_comparison.png`
- Comparaison Vitesse GPU : `reports/evaluation/inference_speed_comparison.png`
- Grilles Original / Vérité Terrain / Heatmap / Overlay : `ml/results/patchcore/bottle/prediction_examples.png` (et pour chaque modèle/catégorie).

---

## 5.2 Analyse qualitative : Cas de réussite & Cas d’échec

### Cas de réussite : `bottle` — `broken_large/000.png` (PatchCore)
- **Entrée :** Bouteille avec large cassure sur le bord droit (`demo_samples/bottle_DEFECTIVE_broken_large.png`).
- **Sortie du modèle :** Prédiction **Defective**, score **`62,74`** vs seuil **`36,59`**, surface défectueuse **`28,94 %`**, sévérité **Severe**, latence **`~65 ms`**.
- **Référence (Vérité terrain) :** Masque binaire couvrant exactement la cassure droite (Matrice de confusion globale `bottle` : `TN=20, FP=0, FN=0, TP=63` — **100 % de réussite**).
- **Pourquoi cela fonctionne bien :** L'objet est centré, contrasté, et la cassure modifie fortement les descripteurs locaux `layer2`/`layer3` de WideResNet50-2 par rapport à la banque de patchs normaux.

### Cas d’échec / limite : `screw` — `manipulated_front/000.png` (PaDiM & EfficientAD)
- **Entrée :** Vis en niveaux de gris avec micro-déformation en bout de tige (`demo_samples/screw_DEFECTIVE_manipulated_front.png`).
- **Sortie observée :** **PatchCore** détecte bien le défaut (**Defective**, score `39,74 > 36,67`), tandis que **PaDiM** (`44,68 < 46,15`) et **EfficientAD** (`0,202 < 0,240`) le classent **Normal** (faux négatif).
- **Causes probables analysées :**
  1. **Rotation arbitraire des vis :** PaDiM estime une Gaussienne par *position spatiale fixe `(i, j)`* ; la forte variance due aux rotations dilate la covariance normale et masque les petits défauts (`Image AUROC = 0,7518`).
  2. **Micro-défauts (`0,34 %` de la surface) + seuil normal-only conservateur (`mean + 3σ`) :** malgré un excellent `Pixel AUROC` (`0,9796`) et le meilleur `AUPRO` (`0,9394`) d'EfficientAD sur `screw`, le score maximal d'un défaut minuscule reste parfois légèrement sous le seuil normal `3σ` (rappel `0,3109` vs précision `1,0000`).

---

## 5.3 Scénario de démonstration pratique (Soutenance)

- **Scénario annoncé en une phrase :** *« Nous allons inspecter en direct une bouteille saine, une bouteille cassée et un écrou métallique déformé sur notre plateforme VisionQC AI, puis comparer en temps réel les 3 modèles et consulter l'historique d'audit. »*
- **Déroulé en direct (`http://127.0.0.1:5173`, ~2 minutes) :**
  1. **Dashboard :** montrer le badge **Online / GTX 1650**, les KPIs live et les graphiques Recharts.
  2. **AI Inspection — Cas facile (`Bottle` + `PatchCore`) :** cliquer sur l'échantillon rapide **`Good Sample`** → **Normal** (`23,76 < 36,59`), puis **`Broken Large`** → **Defective** (`62,74 > 36,59`, sévérité **Severe**). Montrer le **Split-Curtain Slider** (Original ↔ Heatmap), le **Zoom Lightbox** et le bouton **Print / PDF Certificate**.
  3. **Model Comparison — Cas multi-modèles (`Metal Nut`) :** cliquer sur l'échantillon **`Bent`** → **Compare All 3 Models** → montrer le consensus **3/3 Defective**, comparer les latences (**PaDiM ~8 ms** vs **PatchCore/EfficientAD ~65 ms**), puis tester le cas difficile **`Screw / Manipulated Front`** pour illustrer la supériorité de PatchCore sur objets tournés.
  4. **Inspection History & Model Performance :** ouvrir l'historique (filtrage + modal 3 panneaux persistés) et la **Galerie Visuelle ML** (courbes ROC et matrices de confusion réelles).
- **Vidéo de secours :** enregistrer au préalable une capture écran de 90 secondes (ex. `demo_backup_visionqc.mp4`) reproduisant exactement ce scénario.

---

# PARTIE 6 · ERREURS ET SOLUTIONS

## Difficulté n°1 : Fuite de données par défaut dans Anomalib 2.8 & incompatibilité de la métrique `AUPRO`

1. **Problème rencontré :** Lors de l'intégration d'Anomalib 2.8.0, le datamodule `MVTecAD` utilise par défaut le jeu de test comme jeu de validation (`val_split_mode='same_as_test'`), ce qui introduit une fuite de données (*data leakage*) dans la sélection des seuils. De plus, l'appel direct de `anomalib.metrics.AUPRO` dans notre évaluateur unifié a levé une exception bloquante.
2. **Message d’erreur observé :**
   ```text
   ValueError: Batch fields must be provided for metric <class 'anomalib.metrics.aupro.AUPRO'>.
   Use the `fields` argument to specify which fields from the batch object should be used to update the metric.
   ```
3. **Causes possibles :** Dans Anomalib v2.8, la classe publique `AUPRO` est un wrapper Lightning attendant un objet `Batch` nommé, tandis que le calcul tenseur pur est encapsulé dans la classe interne `_AUPRO` (`anomalib.metrics.aupro._AUPRO`).
4. **Solutions envisagées et solution retenue :**
   - *Piste 1 :* utiliser le `Engine` Lightning complet avec `val_split_mode='same_as_test'` → **rejetée** (fuite de données sur le test).
   - *Piste 2 (retenue) :* créer notre propre manifeste de découpage strictement normal `ml/data/splits.json` (`85 % train_normal / 15 % val_normal`, `seed=42`), calibrer les seuils exclusivement sur `val_normal`, et appeler directement `_AUPRO(fpr_limit=0.3)` sur nos tenseurs `(anomaly_maps, gt_masks)`.
5. **Résultat après correction :** Évaluation complète sans aucune fuite de données sur les 9 combinaisons (`PatchCore/bottle` : **Image AUROC = 1,0000**, **Pixel AUROC = 0,9854**, **AUPRO = 0,9453**).

---

## Difficulté n°2 : Saturation VRAM (4 Go GTX 1650) sur le Coreset Sampling de PatchCore (`screw`) & multi-modèles en API

1. **Problème rencontré :** Sur la catégorie `screw` (272 images d'entraînement = 278 528 patchs de dimension 1 536), le sous-échantillonnage Coreset à `10 %` (`coreset_sampling_ratio=0.1`) a saturé les 4 Go de VRAM de la GTX 1650, provoquant un basculement en mémoire partagée Windows (WDDM) et une chute brutale de vitesse. En parallèle, charger les 9 checkpoints simultanément dans le backend FastAPI risquait un *CUDA Out of Memory*.
2. **Message / comportement observé :**
   ```text
   Selecting Coreset Indices.:  23%|██▎       | 6340/27851 [09:50<33:13, 10.79it/s]
   ```
   *(Chute de `225 it/s` sur `bottle` à `10,8 it/s` sur `screw`, soit >43 minutes estimées pour une seule catégorie.)*
3. **Causes possibles :** La matrice de features (`278 528 × 1 536 × 4 octets ≈ 1,71 Go`) combinée aux matrices de distances temporaires de la sélection gloutonne dépassait la VRAM libre du GPU.
4. **Solutions envisagées et solution retenue :**
   - *Piste 1 :* exécuter sur CPU → **rejetée** (inférence trop lente).
   - *Piste 2 (retenue) :* appliquer la configuration officielle **PatchCore-1%** (`--coreset-ratio 0.01`, décrite dans l'article original Roth et al., CVPR 2022) pour `screw`, ET concevoir dans le backend un **`ModelRegistry` thread-safe avec cache LRU GPU** (`max_gpu_models=3`, déplaçant les modèles les moins récents vers la RAM CPU au lieu de les recharger depuis le disque).
5. **Résultat après correction :**
   - **`screw` PatchCore-1% :** banque réduite à `2 785` patchs, checkpoint divisé par 2,5 (`127,7 Mo`), latence d'inférence divisée par 2,6 (**`23,42 ms`**), tout en conservant **Image AUROC = 0,9522** et **Pixel AUROC = 0,9829**.
   - **Backend FastAPI :** les **9/9 modèles** ont été testés séquentiellement et en mode `/api/compare` avec **0 erreur OOM** (`backend/test_integration.py` : 100 % PASS).

*(Difficulté annexe résolue en Phase 0 : PyTorch global installé en version CPU-only `2.10.0+cpu` et bug de métadonnées `pip 22.3.1` → résolu par la création d'un `.venv` isolé, mise à jour vers `pip 26.3`, et installation de `torch 2.14.1+cu126`, activant `CUDA available: True` sur GTX 1650.)*

---

# CONCLUSION

## Bilan
- **Tous les objectifs initiaux sont atteints et vérifiés expérimentalement :**
  - Pipeline de validation MVTec AD complet (`1 107` images + `275` masques vérifiés, `0` erreur, zéro fuite de données).
  - 3 modèles officiels (**PatchCore**, **PaDiM**, **EfficientAD**) entraînés et comparés sur `bottle`, `screw` et `metal_nut` (**9 checkpoints réels**).
  - Objectifs de performance dépassés par **PatchCore** (**0,9828 Image AUROC**, **0,9849 Pixel AUROC**, **0,9358 AUPRO**, **0,9583 F1**), complété par **PaDiM** (champion de vitesse à **9,22 ms/image**) et **EfficientAD** (champion de compacité à **30,8 Mo** et **0,11 s** de chargement).
  - Plateforme industrielle complète **VisionQC AI** (FastAPI + SQLite + React/TypeScript) fonctionnelle, responsive et testée de bout en bout.

## Limites et perspectives
1. **Calibration de seuil par anomalies synthétiques (CutPaste / bruit de Perlin)** sur `train_normal` afin d'augmenter le rappel de PaDiM et EfficientAD sur `screw` sans jamais toucher au jeu de test.
2. **Extension aux catégories supplémentaires** déjà téléchargées (`grid`, `cable`, `transistor`) pour comparer textures vs objets.
3. **Export ONNX Runtime / TensorRT** et **inspection par flux caméra temps réel** / lot (*batch*).
4. **Ensemble pondéré (PatchCore + EfficientAD)** avec drapeau d'incertitude pour revue humaine (*Human-in-the-Loop*).

## Ce que nous avons appris
- Conception rigoureuse d'un protocole de détection d'anomalies *one-class* sans fuite de données.
- Compréhension approfondie des compromis précision / localisation / latence / mémoire entre méthodes à banque de patchs (**PatchCore**), modèles probabilistes (**PaDiM**) et distillation Student-Teacher (**EfficientAD**).
- Ingénierie ML full-stack : gestion de la VRAM GPU en production (LRU cache), API REST asynchrone FastAPI, persistance SQLite et visualisation CV interactive en React/TypeScript.

## Contribution de chaque membre
- **`[Prénom NOM 1]` :** `[À compléter — ex. Pipeline dataset MVTec AD, entraînement & évaluation PatchCore/PaDiM/EfficientAD]`
- **`[Prénom NOM 2]` :** `[À compléter — ex. Backend FastAPI, ModelRegistry GPU LRU, SQLite & interface VisionQC AI React/TypeScript]`

---

## Merci pour votre attention — Questions ?

`[Prénom NOM]` · `[Prénom NOM]` · `[Adresse e-mail]`
