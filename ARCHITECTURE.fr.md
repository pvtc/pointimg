# pointimg — Documentation technique

Filtre pointilliste qui décompose une image en points de couleur unie de tailles variables.  
Chaque point prend la couleur moyenne de sa zone et son rayon est modulé par la luminance
et la variance locale.

---

## Sommaire

1. [Structure du projet](#1-structure-du-projet)
2. [Lancement](#2-lancement)
3. [Paramètres (`FilterParams`)](#3-paramètres-filterparams)
4. [Pipeline de traitement](#4-pipeline-de-traitement)
5. [Carte de densité](#5-carte-de-densité)
6. [Calcul du rayon (`radius_for_dot`)](#6-calcul-du-rayon-radius_for_dot)
7. [Algorithmes de placement](#7-algorithmes-de-placement)
8. [Accélération spatiale (`SeedGrid`)](#8-accélération-spatiale-seedgrid)
9. [Rendu (ordre de dessin)](#9-rendu-ordre-de-dessin)
10. [Architecture GUI](#10-architecture-gui)
11. [Taille de l'export (`src/export.rs`)](#11-taille-de-lexport-srcexportrs)
12. [Export SVG](#12-export-svg)
13. [Outils de qualité](#13-outils-de-qualité)

---

## 1. Structure du projet

```
pointimg/
├── Cargo.toml          — dépendances, trois binaires + une lib
├── src/
│   ├── lib.rs          — racine de la crate lib ; expose `filter`, `color`, `frontend`
│   ├── color.rs        — lecture ICC (embarqué/`--input-profile`) et encodage
│   │                     avec profil de sortie (moxcms)
│   ├── frontend.rs     — helpers partagés par les frontends egui et GTK4
│   │                     (formatage, chemins de sortie, écritures atomiques, presets)
│   ├── filter/         — logique séparée : algorithmes, rendu, helpers
│   │   ├── mod.rs      — API publique, ré-exports, tests unitaires
│   │   ├── params.rs   — Algorithm, DotShape, FilterParams, validation, presets
│   │   ├── density.rs  — carte de densité (tables intégrales)
│   │   ├── render.rs   — rendu RGB/RGBA, anti-aliasing, quantization, halftone
│   │   ├── dither.rs   — Dithering : Floyd-Steinberg, Riemersma, Bayer 4×4/8×8
│   │   ├── halftone.rs — HalftoneMode (Cmyk/Dominant), Screening (Am/Fm)
│   │   ├── gamma.rs    — LUTs sRGB ⇄ linéaire
│   │   ├── svg.rs      — export SVG
│   │   ├── seedgrid.rs / sampling.rs / util.rs — accélération et helpers
│   │   ├── gpu.rs      — passe de densité WGSL optionnelle (feature `gpu`)
│   │   └── algorithms/ — grid, kmeans, voronoi, quadtree
│   ├── main.rs         — binaire CLI (`pointimg`)
│   ├── gui/            — interface egui/wgpu (`pointimg-gui`, feature `gui`)
│   └── gtk/            — interface GTK4/libadwaita (`pointimg-gtk`, feature `gtk`)
├── tests/              — tests d'intégration (pipeline, cli, svg, palette,
│                         halftone, reproductibilité, parité GPU)
├── benches/filter.rs   — benchmarks criterion
├── fuzz/               — cibles cargo-fuzz (image, preset) + corpus versionné
└── assets/             — images de test et sorties
```

| Crate                | Rôle                                                                |
| -------------------- | ------------------------------------------------------------------- |
| `image 0.25`         | Chargement / sauvegarde / manipulation de `RgbImage`                |
| `moxcms 0.9`         | Transformations ICC pur Rust vers l'espace de travail sRGB          |
| `clap 4`             | Parsing des arguments CLI                                           |
| `rayon 1`            | Itération parallèle (carte de densité)                              |
| `log` / `env_logger` | Journalisation (`-v`/`-vv`/`-q`, `RUST_LOG`)                        |
| `eframe 0.37`        | Framework egui (backend wgpu) — *feature-gated* `gui`               |
| `egui 0.37`          | Widgets GUI en mode immédiat — *feature-gated* `gui`                |
| `wgpu 30`            | Backend GPU (Vulkan/Metal/DX12) — *feature-gated* `gui`/`gpu`       |
| `rfd 0.18`           | Boîtes de dialogue fichier natives — *feature-gated* `gui`          |
| `gtk4 0.11`          | Bindings GTK4 — *feature-gated* `gtk`                               |
| `libadwaita 0.9`     | Widgets libadwaita — *feature-gated* `gtk`                          |
| `async-channel 2`    | Messagerie worker → UI (GTK) — *feature-gated* `gtk`                |
| `serde 1` / `toml 1` | Presets TOML (`--preset` / `--save-preset`)                         |
| `glob 0.3`           | Expansion glob pour le batch `--input` (`*`, `?`, `[`)              |
| `criterion 0.8`      | Benchmarks — *dev-dependency*                                       |

> **Feature-gating :** les dépendances GUI sont derrière les features `gui` et
> `gtk`, toutes deux **désactivées par défaut** : la bibliothèque et le CLI
> restent légers. Compiler la GUI egui avec
> `cargo build --features gui --bin pointimg-gui`, la GTK avec
> `--features gtk --bin pointimg-gtk`.

---

## 2. Lancement

### CLI

```bash
# Voronoï, 1500 points, fond blanc
pointimg -i photo.jpg -o result.png --algorithm voronoi --num-points 1500

# Grille 60 colonnes, fond noir
pointimg -i photo.jpg -o result.png --algorithm grid --cols 60 --bg black

# Fond custom en hexadécimal
pointimg -i photo.jpg -o result.png --bg "#1a1a2e"

# Quadtree, haute sensibilité variance
pointimg -i photo.jpg -o result.png --algorithm quadtree --variance-sensitivity 0.9

# Forme carrée
pointimg -i photo.jpg -o result.png --shape square

# Polygone hexagonal
pointimg -i photo.jpg -o result.png --shape polygon --polygon-sides 6

# Ellipse avec rotation
pointimg -i photo.jpg -o result.png --shape ellipse --ellipse-aspect 2.0 --ellipse-angle 45
```

**Tous les flags :**

| Flag                     | Court | Défaut        | Description                                                                                        |
| ------------------------ | ----- | ------------- | -------------------------------------------------------------------------------------------------- |
| `--input`                | `-i`  | requis        | Image source (JPEG, PNG, RGBA supporté)                                                            |
| `--output`               | `-o`  | `output.png`  | Image de sortie PNG                                                                                |
| `--algorithm`            | `-a`  | `voronoi`     | `grid` \| `kmeans` \| `voronoi` \| `quadtree` \| `halftone`                                        |
| `--num-points`           | `-n`  | `800`         | Nombre de points (kmeans/voronoi/quadtree)                                                         |
| `--cols`                 | `-c`  | `80`          | Colonnes de grille (grid uniquement)                                                               |
| `--min-radius`           |       | `0.003`       | Rayon min = fraction de `min(W,H)`                                                                 |
| `--max-radius`           |       | `0.06`        | Rayon max = fraction de `min(W,H)`                                                                 |
| `--bg`                   | `-b`  | `white`       | `white`, `black`, `transparent`/`none`, ou `#rrggbb`                                               |
| `--shape`                |       | `circle`      | `circle` \| `square` \| `ellipse` \| `polygon`                                                     |
| `--ellipse-aspect`       |       | `1.5`         | Ratio largeur/hauteur (ellipse)                                                                    |
| `--ellipse-angle`        |       | `0.0`         | Angle de rotation en degrés (ellipse)                                                              |
| `--polygon-sides`        |       | `6`           | Nombre de côtés (polygon, 3-12)                                                                    |
| `--iterations`           |       | `10`          | Itérations Lloyd / k-means                                                                         |
| `--variance-sensitivity` |       | `0.7`         | Force de redistribution par variance `[0,1]`                                                       |
| `--max-boost`            |       | `2.5`         | Multiplicateur max dans les zones uniformes                                                        |
| `--seed`                 |       | *(aléatoire)* | Seed RNG pour reproduction exacte                                                                  |
| `--palette`              |       | *(désactivé)* | Nombre de couleurs dans la palette réduite                                                         |
| `--svg`                  |       | *(désactivé)* | Exporter aussi en SVG (même chemin, extension `.svg`)                                              |
| `--gamma`                |       | *(désactivé)* | Moyennes perceptuelles corrigées (espace linéaire)                                                 |
| `--dithering [MODE]`     |       | *(désactivé)* | `floyd-steinberg` (défaut sans valeur) \| `riemersma` \| `bayer4` \| `bayer8` — sur l'image rendue |
| `--preset`               |       | *(désactivé)* | Charge les `FilterParams` depuis un preset TOML                                                    |
| `--save-preset`          |       | *(désactivé)* | Sauvegarde les paramètres en TOML et quitte (sans `--input`)                                       |
| `--verbose`              | `-v`  | *(0)*         | `-v` = info, `-vv` = debug. Surchargeable via `RUST_LOG`.                                          |
| `--quiet`                | `-q`  | *(désactivé)* | Supprime les messages d'information (avertissements seuls)                                         |
| `--preview`              |       | *(désactivé)* | Réduit la source à `WxH` (max, ratio conservé) avant le pipeline                                   |
| `--grid-angle`           |       | `0.0`         | Rotation du placement en degrés (Grid seul, effet trame halftone)                                  |
| `--halftone`             |       | `off`         | `off` \| `cmyk` (rosette 4 canaux) \| `dominant-N` (N couleurs via k-means)                        |
| `--screening`            |       | `am`          | `am` (rosette grille rotationnée) \| `fm` (blue noise stochastique)                                |
| `--halftone-freq`        |       | `60.0`        | Cellules AM par `min(W,H)` (≈ fréquence de points en lpp à 1 dpi)                                  |
| `--halftone-min-radius`  |       | `0.002`       | Rayon min par point d'encre (fraction de `min(W,H)`)                                               |
| `--halftone-max-dot`     |       | `0.85`        | Rayon max par point d'encre (fraction du pas de trame)                                             |
| `--input-profile`        |       | `auto`        | `auto` (ICC embarqué) \| `srgb` \| `display-p3` \| chemin `.icc`                                   |
| `--output-profile`       |       | `srgb`        | Convertit et embarque un profil ICC : `srgb` \| chemin `.icc`                                      |

### Profils colorimétriques

Les profils ICC embarqués sont lus par le décodeur `image` puis transformés vers
sRGB avec `moxcms` avant la composition alpha et le pipeline du filtre. Le CLI
accepte aussi `--input-profile srgb`, `--input-profile display-p3` ou un chemin
 vers un fichier `.icc`. Le CLI peut convertir et embarquer un profil ICC de
 sortie via `--output-profile chemin.icc`; sRGB reste le défaut. Un profil explicite
 est refusé en BMP/GIF/AVIF, car l'encodeur actuel ne peut pas l'embarquer.

La correction gamma conserve le pipeline RGB8 pour Grid, K-means, Voronoi et
Quadtree, car la simplification en points limite l'intérêt d'une précision plus
élevée. Le chemin Halftone CMJN utilise toutefois des couvertures `f32` après
linéarisation, là où la précision influence directement la trame d'encre.
Les LUT sRGB ⇄ linéaire sont appliquées en parallèle sur les tampons bruts, et
le décodage d'une source déjà sRGB saute la transformation ICC identité.

### GUI

```bash
pointimg-gui
```

Panneau gauche : tous les paramètres avec sliders + sélecteur d'algorithme.  
Panneau droit : aperçu source / résultat côte à côte.  
Auto-recalcul à chaque changement de paramètre.

---

## 3. Paramètres (`FilterParams`)

```rust
pub struct FilterParams {
    pub algorithm: Algorithm,          // Voronoi par défaut
    pub num_points: usize,             // 800
    pub cols: u32,                     // 80 (Grid uniquement)
    pub min_radius_ratio: f32,         // 0.003
    pub max_radius_ratio: f32,         // 0.06
    pub bg_color: [u8; 3],             // [255,255,255]
    pub iterations: usize,             // 10
    pub variance_sensitivity: f32,     // 0.7
    pub max_boost: f32,                // 2.5
    pub rng_seed: Option<u64>,         // None = horloge système
    pub palette_size: Option<usize>,   // None = toutes les couleurs
    pub dot_shape: DotShape,           // Circle par défaut
    pub transparent: bool,             // fond RGBA transparent
    pub gamma_correct: bool,           // moyennes en espace linéaire
    pub dithering: Dithering,          // Off | FloydSteinberg | Riemersma | Bayer4 | Bayer8
                                       // (les anciens presets `dithering = true` lus comme FloydSteinberg)
    pub halftone: HalftoneMode,        // Off | Cmyk | Dominant
    pub screening: Screening,          // Am | Fm
}
```

`is_bg_light()` — méthode dérivée de `bg_color` (luminance perceptuelle > 127.5).

**`min_radius_ratio` / `max_radius_ratio`** : fractions de `min(largeur, hauteur)` de l'image.
Sur une image 800×600, `0.003` → 1.8 px et `0.06` → 36 px.

**`variance_sensitivity`** affecte trois endroits :
- La carte de densité (blend entre uniforme et variance pure)
- L'exposant des poids Lloyd (`power = 1 + sensitivity × 3`)
- Le boost de rayon dans les zones plates

**`max_boost`** plafonne le multiplicateur de rayon dans les zones uniformes.
`1.0` = pas de boost. `2.5` = un point en zone totalement plate peut faire 2.5× `r_max`.

**Validation et limites :** les paramètres sont contrôlés avant tout calcul.
Les images sont limitées à 65 535 pixels par côté et 8 millions de pixels au
total. Le moteur accepte au plus 100 000 points, 50 000 points pour K-means/Voronoi,
8 192 colonnes, 100 itérations
et une palette de 2 à 256 couleurs. Les valeurs flottantes doivent être finies ;
la fréquence halftone doit être strictement positive.

### Format des presets

Les presets sauvegardés utilisent une enveloppe versionnée :

```toml
preset_version = 1

[params]
algorithm = "Voronoi"
num_points = 800
```

Les anciens presets dont les paramètres sont directement à la racine restent
lisibles. Les versions futures inconnues sont refusées explicitement.

---

## 4. Pipeline de traitement

```
src: DynamicImage (JPEG, PNG, RGBA…)
      │
      ▼ flatten_to_rgb()  (composition alpha sur bg_color si RGBA)
      │
      ▼
compute_density_map()   →   density: Vec<f32>   (un float par pixel, parallèle rayon)
      │
      ├─ Grid      → dots_grid()
      ├─ Kmeans    → dots_kmeans_progressive()   (apply_with_progress → callback par itération)
      ├─ Voronoi   → dots_voronoi_progressive()  (apply_with_progress → callback par itération)
      └─ Quadtree  → dots_quadtree()
                              │
                              ▼ quantize_dots() (optionnel, palette_size Some(k))
                              │
                              ▼
                          render()   →   dst: RgbImage
                              │
                              ▼ render_svg_from_dots() (optionnel, export SVG)
```

**`apply_with_progress`** retourne `(RgbImage, Vec<Dot>)` — les dots correspondent
exactement à l'image rendue, ce qui élimine le double-calcul et garantit la cohérence
PNG/SVG. Pour Voronoï et K-means, la dernière itération de la boucle progressive
retourne directement ses dots sans re-rendre l'image (élimination du double rendu).

**Chemin sans rendu (`compute_dots_with_iteration_counts`)** : les exports SVG
et RGBA ont besoin des dots, mais pas d'une image RGB intermédiaire. Cette entrée
annonce la progression et retourne directement les dots pour chaque algorithme.
Le CLI SVG l'emprunte ; `apply_with_iteration_counts` et
`apply_rgba_with_iterations` n'effectuent ensuite qu'un seul rendu, sans buffer
RGB jeté.

```
compute_dots_with_iteration_counts()
  ├─ Grid / Quadtree  → dots_grid() / dots_quadtree()
  ├─ Voronoi          → compute_dots_voronoi_with_iterations()
  └─ Kmeans           → compute_dots_kmeans_with_iterations()
```

---

## 5. Carte de densité

**Fichier :** `filter.rs` — `compute_density_map()`

**But :** associer à chaque pixel une valeur `[0,1]` indiquant son niveau de détail.
Valeur proche de `1` = zone texturée/contrastée. Proche de `0` = zone plate/uniforme.

**Algorithme (Summed-Area Table) :**

Le calcul utilise une **table d'aires sommées** (SAT) pour obtenir les statistiques
du voisinage en O(1) par pixel, au lieu du O(81) de l'approche naïve par boucle 9×9.

**Phase 1 — Construction des SAT :**

Deux tables `f64` à prefix-sum de dimensions `(w+1)×(h+1)` sont construites (zero-padded) :
- `sum_l` — somme de la luminance
- `sq_l` — somme des carrés de luminance (pour le calcul de variance)

Chaque table est remplie avec la formule SAT classique :
```
SAT[y][x] = val + SAT[y-1][x] + SAT[y][x-1] − SAT[y-1][x-1]
```
Le préfixe étant séquentiel le long des deux axes, la construction se fait par
**blocs de lignes** : chaque bloc calcule son SAT local en parallèle
(`rayon::par_chunks_mut`), puis les totaux de blocs sont préfixés séquentiellement
et chaque bloc reçoit un décalage par colonne. La taille de bloc est constante,
donc les valeurs obtenues ne dépendent pas du nombre de threads.

**Phase 2 — Requête par pixel :**

Pour chaque pixel `(px, py)`, la fenêtre 9×9 (rayon 4, bords clampés) est interrogée
en O(1) via 4 lectures dans chaque SAT :
```
sum = SAT[y2][x2] − SAT[y1][x2] − SAT[y2][x1] + SAT[y1][x1]
```

1. Calculer la variance de luminance :
   ```
   var_l = sum_sq_l/n  −  (sum_l/n)²
   ```
2. Utiliser cette variance comme mesure de détail :
   ```
   raw = var_l
   ```
3. Normaliser sur toute l'image (`max_var = max(tous les raw, 1e-6)`) :
   ```
   norm = sqrt(raw / max_var)       ∈ [0, 1]
   ```
   La racine carrée adoucit la courbe (évite que seuls les pixels de bord extrême
   aient une densité élevée).

   > **Note :** `max_var` est clampé à `1e-6` (et non `1.0`) pour préserver le
   > contraste sur les images quasi-uniformes. Sur une image solide, `max_var=0`
   > → epsilon → `norm=0` → `density=0.3` (avec `sensitivity=0.7`), ce qui est correct.

4. Mélange avec `variance_sensitivity` :
   ```
   density[px] = 1 - sensitivity × (1 - norm)
   ```
   - `sensitivity=0` → tout vaut `1.0` (distribution uniforme, variance ignorée)
   - `sensitivity=1` → `density = norm` (redistribution maximale)

Une image vide (`width == 0` ou `height == 0`) rend une carte de densité vide.

**Complexité :** O(W×H) pour la construction des SAT + O(W×H) pour les requêtes.
**Parallélisme :** construction des SAT par blocs de lignes, requêtes par lignes
(`par_chunks_mut`, sans division par pixel) et normalisation via `rayon`.

---

## 6. Calcul du rayon (`radius_for_dot`)

```text
fn radius_for_dot(lum: f32, local_density: f32, img_min_side: f32, params: &FilterParams) -> f32
```

**Étape 1 — Conversion en pixels :**
```
r_min = min_radius_ratio × img_min_side
r_max = max_radius_ratio × img_min_side
```

**Étape 2 — Modulation halftone (luminance → taille) :**
```
r_lum = r_max − (r_max − r_min) × lum
```
- Pixel sombre (`lum → 0`) → rayon proche de `r_max` (grand point)
- Pixel clair (`lum → 1`) → rayon proche de `r_min` (petit point)

Reproduit l'effet des trames halftone classiques où les zones sombres ont des
points plus grands.

**Étape 3 — Boost d'uniformité :**
```
uniformity = 1 − local_density          ∈ [0, 1]
boost = 1 + uniformity × variance_sensitivity × (max_boost − 1)
résultat = min(r_lum × boost,  max_boost × r_max)
```
- Zone détaillée (`local_density → 1`) : `boost ≈ 1`, pas d'agrandissement
- Zone plate (`local_density → 0`) : `boost` peut atteindre `max_boost`
- Le `min(…, max_boost × r_max)` empêche les points de devenir illimités

**Plafonds au voisin le plus proche :**  
Dans `build_dots_from_seeds` (Voronoï), le rayon est de plus plafonné à
`0.8 × (demi-distance au voisin le plus proche)` pour garantir un espace
visible entre les points même dans les zones creuses. Le quadtree utilise un
plafond doux à 6× cette distance et K-means à 3× (`soft_cap_radius`) : seuls
les chevauchements pathologiques sont compressés, sans écraser les points
ordinaires sur le plafond.

---

## 7. Algorithmes de placement

### 7.1 Grille (`Grid`)

**Complexité :** O(W×H)

1. Diviser l'image en cellules de taille `cell = W / cols` ; la dernière colonne
   absorbe le reste horizontal et `ceil(H / cell)` lignes couvrent le bord bas.
2. Pour chaque cellule : calculer la couleur moyenne et la densité moyenne.
3. Émettre un point au centre. Avec rotation, générer la grille sur la boîte du
   canvas pivoté pour ne pas perdre les cellules de bord et de coin.
4. Rayon plafonné progressivement par `cell/2 × (1 - grid_gap)`.

**Caractéristique :** distribution spatiale fixe et régulière. Seul le rayon varie.
Rapide, utile comme référence.

---

### 7.2 K-means spatial (`Kmeans`)

**Complexité :** O(iterations × W×H×candidats) — la variante spatiale
`nearest_by` de `SeedGrid` rend le nombre de candidats par pixel ≪ k, et
l'arrêt anticipé au point fixe saute les itérations redondantes.

1. **Initialisation :** `k` graines par **k-means++** — le premier centre est
   choisi aléatoirement (pondéré par la densité), puis chaque centre suivant
   est choisi avec une probabilité proportionnelle à D(x)² × densité(x), où
   D(x) est la distance au centre existant le plus proche. Cela donne de
   meilleurs clusters initiaux et une convergence plus rapide que
   l'échantillonnage purement aléatoire.
2. Représenter chaque pixel comme un vecteur 5D normalisé `[x/W, y/H, r/255, g/255, b/255]`.
   Les positions/couleurs normalisées sont précalculées une fois (LUTs) au
   lieu d'être re-divisées par pixel à chaque itération.
3. **Itérations :**
   - Assigner chaque pixel au centre le plus proche (distance euclidienne 5D)
     via `SeedGrid::nearest_by` — la distance spatiale² est une borne
     inférieure de la distance totale², donc les anneaux au-delà de `best²`
     sont sautés. Les égalités sont départagées par le plus petit index,
     exactement comme `Iterator::min_by`.
   - Les sommes partielles s'accumulent par **chunks de lignes fixes**
     combinés dans l'ordre des indices → réduction f64 déterministe (plus de
     dépendance au work-stealing, contrairement à l'ancien `fold/reduce`).
   - Recalculer chaque centre comme moyenne de ses pixels assignés.
4. Émettre un point par centre survivant.

**Arrêt anticipé (convergence) :** la boucle s'arrête dès que tous les
centres sont bit-à-bit inchangés (point fixe exact) : toute itération
supplémentaire serait un no-op exact, donc le résultat final est inchangé.

**Élimination du double rendu :** à la dernière itération, les dots sont construits
et retournés directement sans re-rendre l'image complète.

**Caractéristique :** regroupe à la fois par proximité spatiale et similarité colorimétrique.
Peut produire des clusters non-convexes. Les rayons sont plafonnés en douceur à 3× la
demi-distance au voisin le plus proche (`soft_cap_radius`).

---

### 7.3 Voronoï / Lloyd pondéré (`Voronoi`) ← algorithme par défaut

**Complexité :** O(iterations × W×H) grâce à `SeedGrid` — voir §8

1. **Initialisation :** `k` graines par `importance_sample`.
   Les graines sont placées avec un **jitter sub-pixel** aléatoire de ±0.5 pixel
   pour réduire le clustering sur les centres des pixels.
2. **Poids Lloyd :** `w[pixel] = density[pixel] ^ power`
   avec `power = 1 + variance_sensitivity × 3` ∈ [1, 4].
   Les pixels détaillés attirent plus fortement les graines.
3. **Itérations Lloyd pondérées :**
   - Construire une `SeedGrid` depuis les positions actuelles.
   - Pour chaque pixel, trouver la graine la plus proche via la grille.
   - Accumuler : `sum_x[best] += fx × w`, `sum_y[best] += fy × w`, `sum_w[best] += w`.
   - Mettre à jour chaque graine : `seed = (sum_x/sum_w, sum_y/sum_w)`.
4. **Construction des points :** `build_dots_from_seeds` — couleur moyenne de la cellule
   Voronoï + cap NN sur le rayon.

**Caractéristique :** les graines convergent vers les barycentres pondérés de leurs cellules.
Zones détaillées → beaucoup de petits points. Zones plates → quelques gros points.

**Élimination du double rendu :** à la dernière itération, les dots sont construits
et retournés directement sans re-rendre l'image complète.

---

### 7.4 Quadtree adaptatif (`Quadtree`)

**Complexité :** O(W×H) pour construire les tables intégrales + O(1) par
requête de nœud — les **summed-area tables** u64 entières (sommes et sommes
des carrés par canal RGB, même technique que la carte de densité) remplacent
les anciens re-parcours O(surface) par nœud.

**Paramètres internes :**
```
min_cell  = max(sqrt(W×H / num_points) / 2, 2)   pixels
threshold = 800 × (1 − variance_sensitivity × 0.8)
```

**Subdivision récursive (`subdivide`) :**

```
subdivide(cellule [x,y,w,h]):
  si w == 0 ou h == 0 → stop
  calculer couleur_moyenne et variance de la cellule via les SATs
  (expansion exacte en entiers : Σ(p−a)² = Σp² − 2a·Σp + n·a²)
  si w == 1 ou h == 1 ou variance < threshold  OU  w ≤ min_cell ou h ≤ min_cell:
      émettre un point au centre
      local_density = clamp(sqrt(variance / threshold), 0, 1)
      rayon = max(radius_for_dot(lum, local_density, img_min, params), 1.0)
  sinon:
      subdiviser en 4 quarts et récursion
```

La `local_density` suit le contraste mesuré de la feuille (`normalized_local_density`) :
une cellule plate → `local_density` faible → grand point ; une feuille très contrastée
née du seuil `min_cell` sature à 1. La taille de la cellule ne pilote plus le boost.

**Caractéristique :** pas de carte de densité explicite. S'adapte directement au contraste
local. Zones plates → une cellule, un gros point. Zones détaillées → cellules minuscules,
petits points denses.

---

## 8. Accélération spatiale (`SeedGrid` / kd-tree)

**Problème résolu :** la recherche naïve du seed le plus proche est O(k) par pixel.
Avec 1500 seeds et une image 800×600, c'est 720 000 × 1500 = **1.08 milliard** de comparaisons
par itération Lloyd.

**Principe (kd-tree) :** un kd-tree 2D partitionne l'espace des seeds par divisions
alternées x/y à la médiane. Les requêtes du plus proche voisin descendent l'arbre,
e ne visitant que les branches dont le plan de division est dans la distance
meilleure actuelle.

**Construction :** les seeds sont triés par axe de division à chaque niveau, la
médiane devient un nœud, et les sous-arbres gauche/droit sont construits
récursivement. Temps de construction : O(k log k).

**Requête `nearest(fx, fy)` :**

```
recherche(nœud):
    si nœud est null → retourner
    mettre à jour best avec la distance du seed du nœud
    déterminer quel côté du plan de division la requête est
    rechercher le côté proche en premier
    si distance_au_plan_de_division² < best_dist
       ou (== best_dist et plus petit index du sous-arbre lointain < best index)
       ou la distance au plan est NaN → rechercher le côté lointain
```

Chaque nœud mémorise le plus petit index de son sous-arbre (`min_idx`) : le
départage par plus petit index reste exact sans rebalayer les graines
dupliquées sur le plan. Le tri utilise `total_cmp`, donc une coordonnée non
finie est ordonnée au lieu de paniquer.

**Complexité effective :** O(log k) par requête, O(W×H × log k) par itération.

**`nearest_by` (variante K-means) :** même traversée du kd-tree mais avec une
closure de distance sur les indices des seeds, plus les facteurs d'échelle
`norm_x`/`norm_y` qui convertissent les pixels de la grille en unités spatiales
de la distance (ex. coords K-means normalisées). Les égalités sont départagées
par le plus petit index grâce au même élagage `min_idx`, comme `Iterator::min_by`
— bit-à-bit identique au balayage naïf.

> **Note :** l'implémentation précédente utilisait une grille de hachage 2D avec
> recherche en anneaux concentriques (O(√k) en moyenne). Elle a été remplacée
> par le kd-tree pour de meilleures garanties dans le pire cas sur les
> distributions denses de seeds.

---

## 9. Rendu (ordre de dessin)

```text
fn render(src: &RgbImage, dots: &[Dot], params: &FilterParams) -> RgbImage
```

Les fonctions `render()` et `render_svg_from_dots()` prennent les dots par
**référence partagée** (`&[Dot]`) et ne les clonent pas — le tri pour l'ordre de
dessin (du plus grand au plus petit) est effectué sur une copie locale du slice.

1. Créer un canvas vide de la couleur de fond.
2. **Trier les points par rayon décroissant** (`sort_unstable_by`).
3. Dessiner du plus grand au plus petit (algorithme du peintre) :
   - Les grands points occupent l'arrière-plan (zones uniformes).
   - Les petits points de détail se superposent au premier plan.
4. **Bandes parallèles (rayon) :** `render`/`render_rgba` découpent le canvas
   en bandes horizontales. Chaque bande rejoue les dots dans l'ordre global
   par rayon, restreints par `band_buckets` à ceux dont la boîte englobante
   la croise (O(dots + chevauchements) au lieu de O(bandes × dots)), en
   bornant les pixels à ses lignes — résultat identique au dessin séquentiel
   — via `draw_dot_clipped` et une closure d'écriture par bande
   (`blend_rgb_band`/`blend_rgba_band`).
5. Chaque point est dessiné selon `params.dot_shape` (implémentation custom,
   pas de `imageproc`) :

```rust
pub enum DotShape {
    Circle,                                 // Disque plein (défaut)
    Square,                                 // Carré, côté = 2×rayon
    Ellipse { aspect: f32, angle_deg: f32 },// Ellipse avec ratio + rotation
    RegularPolygon { sides: u8 },           // Polygone régulier (3-12 côtés, debug_assert sides≥3)
}
```

```
struct Dot {
    x, y   : f32    // centre en pixels
    color  : [u8;3] // couleur RGB moyenne de la zone
    radius : f32    // rayon en pixels
}
```

---

## 10. Architecture GUI

Deux front-ends partagent la bibliothèque (`src/frontend.rs` pour le formatage,
les écritures atomiques, l'export et les presets) :

| Binaire        | Bibliothèque        | Rôle                                   |
| -------------- | ------------------- | -------------------------------------- |
| `pointimg-gui` | `eframe`/`egui`     | rendu immédiat, style egui par défaut  |
| `pointimg-gtk` | `gtk4`/`libadwaita` | widgets natifs, `adw::PreferencesPage` |

### 10.1 Décisions d'interface (communes aux deux)

- **Actions dans l'en-tête** : ouvrir, dossier, presets, recalculer,
  annuler/rétablir, exporter, copier. Le panneau ne contient que des
  *réglages* ; plus rien d'important sous la ligne de flottaison.
- **Comparaison avant/après** (`ViewMode::Compare`, mode par défaut) : la source
  et le résultat sont dessinés dans la même zone, de part et d'autre d'un
  curseur. GTK : `gtk::DrawingArea` + surfaces cairo découpées au curseur
  (`src/gtk/compare.rs`). egui : `Painter::image` avec deux `clip_rect`.
- **Aperçu rapide + finalisation** : `State.quality` ∈ {`Half`, `Quarter`,
  `Full`}. Tant qu'il n'est pas `Full`, le worker reçoit une image
  sous-échantillonnée (`compute_source()`) ; après ~900 ms sans modification,
  une passe `final_pass` en pleine résolution est déclenchée. Le résultat
  n'est `result_is_final` qu'à l'arrivée de cette passe : l'export et la
  sauvegarde SVG restent désactivés tant qu'il est obsolète.
- **Opérations longues hors du thread UI** : décodage ICC, density map, encodage
  PNG/WebP et génération SVG tournent dans des workers. Les publications egui
  vérifient leur génération sous le verrou du slot ; GTK la vérifie à la
  consommation du canal. RGBA/Halftone et density map propagent aussi un jeton
  d'annulation.
- **Density map indexée par l'échelle** : `State.density_scale` mémorise l'échelle
  du cache ; une carte calculée en ½ n'est pas réutilisée par une passe pleine
  résolution. GTK regroupe les ticks de variance dans le debounce commun et
  sous-échantillonne dans le worker, jamais sur le thread UI.
- **Presets intégrés** : `filter::builtin_presets()` est dans la bibliothèque
  (testée : chaque preset passe `validate_params` et l'aller-retour TOML).
  Les deux interfaces proposent la liste en plus des fichiers TOML.
- **Saisie directe** : GTK utilise `adw::SpinRow` (glissière *et* saisie) avec
  les bornes de `validate_params` ; egui utilise `DragValue` avec les mêmes
  plages. Les curseurs s'arrêtent donc exactement là où le moteur refuse.
- **Molette dans le panneau** : GTK — un `EventControllerScroll` en phase
  *capture* redirige la molette vers le `ScrolledWindow` parent (avec Ctrl/Shift,
  le cran ajuste le réglage). Sans cela, faire défiler le panneau modifiait
  silencieusement les valeurs *et* relançait un calcul par cran.
- **Vues synchronisées** : le défilement d'un panneau d'aperçu est répercuté
  sur les autres (position relative, pas valeur absolue).
- **Zoom** : le mode « Ajuster » calcule le facteur depuis le viewport et
  l'affiche tel quel (le widget de zoom est insensible dans ce mode) ; tout
  changement de zoom conserve le centre du viewport au lieu de sauter vers le
  coin haut-gauche.
- **État vide** : `adw::StatusPage` / centre egui avec « Ouvrir une image »,
  « Ouvrir un dossier » et « Utiliser un exemple » (si `assets/examples/` est
  présent à côté du binaire).

### 10.2 egui (`src/gui/`)

```
Thread principal (egui)               Thread worker
─────────────────────────             ──────────────────────────────────────
eframe::App::ui() [chaque frame]      filter::apply_with_progress(…, cb)
  ├─ résultats des workers (poll)         │  cb(iter, total, &img) par itération
  ├─ raccourcis / glisser-déposer         │  → progress Arc<Mutex<(usize,usize)>>
  ├─ annulation + debounce               │  → result Arc<Mutex<Option<RgbaImage>>>
  ├─ barre de progression Lloyd           │  → result_is_final Arc<AtomicBool>
  ├─ upload des textures egui             │  → retourne (RgbImage, Vec<Dot>)
  ├─ finalisation après inactivité   ◄─── computing=false, result=Some(img)
  └─ si params changés :
       on_params_changed() → debounce 300 ms
       → trigger_compute() → cancel puis start_compute()
```

Panneaux : `egui::Panel::top` (actions), `egui::Panel::bottom` (état),
`egui::Panel::left` (réglages, dans un `ScrollArea`), `egui::CentralPanel`
(apercus). **L'ordre d'appel compte** : le panneau du bas doit être réservé
avant celui de gauche, sinon le panneau de gauche déborde dessus.

Les préférences d'interface (échelle, thème) vivent dans `src/gui/prefs.rs` :
un petit fichier `clé = valeur` à côté de l'état propre à eframe, écrit dès
qu'une préférence change. `App::save` d'eframe n'est pas utilisé — il ne
s'exécute qu'à son autosave de 30 s, et une préférence modifiée juste avant de
quitter serait perdue. « Auto » correspond à `ThemePreference::System` d'egui,
réappliqué dès la première frame.

- **Un seul garde-fou de recalcul** : `show_control_panel` compare `params` avant
  et après avoir dessiné *toutes* les sections, et n'appelle
  `on_params_changed` que si quelque chose a bougé. Sans lui, il faut
  comparer champ par champ — et c'est ce qui manquait aux champs entiers, qui
  ne déclenchaient aucun calcul.
- **Précision d'affichage** : `display_decimals` (dans `src/gui/sliders.rs`)
  impose à chaque `DragValue` le nombre de décimales de sa valeur et de sa
  plage. egui choisit sinon une précision selon la distance du pointeur au bord
  de l'écran, et réécrivait la saisie à la perte de focus quand elle était plus
  grossière.
- **Taille d'export** (`src/gui/exports.rs`) : la mesure encode réellement
  l'image (cf. `export`), donc elle part dans un thread et revient par un
  emplacement partagé (`export_sizes_slot`), invalidé par un compteur de
  génération. Elle ne se déclenche que sur le résultat *définitif* — une taille
  d'aperçu ne voudrait rien dire.
- **Curseurs** (`src/gui/sliders.rs`) : `slider_row` délègue à `egui::Slider`
  (logarithme pour les plages larges), `range_slider` dessine un curseur à deux
  poignées pour les paires de bornes, avec deux zones de saisie disjointes
  séparées à mi-chemin des poignées — donc sans état à conserver d'une frame à
  l'autre. La courbe de répartition vient de `frontend::Curve`, partagée avec
  GTK.

### 10.3 GTK4 / libadwaita (`src/gtk/`)

```
Thread principal GTK                  Threads workers
─────────────────────────             ──────────────────────────────────────
State (Rc<RefCell<..>>) + Widgets    filter::apply_with_progress(…, publish)
  ├─ actions win.* (SimpleActionGroup)   │  publish → Msg::Progress / Preview
  ├─ signaux widgets (wire.rs)           │  → canal async-channel
  ├─ Annuler le calcul (AtomicBool)  ◄─── Msg::Done { image, dots, elapsed_ms,
  ├─ zoom / vues (preview.rs)                 full_resolution }
  └─ spawn_local : boucle sur le canal   Msg::Failed / Msg::Density
```

- `State` est fondé sur un **compteur de génération** : un worker obsolète ne
  publie jamais (`is_current`), que ce soit pour un résultat, une progression
  ou une erreur. Stop efface aussi les timers debounce/finalisation et interdit
  la publication tardive.
- Toute écriture d'état par un callback GTK relâche son `borrow` **avant** de
  toucher un widget : les setters GTK émettent des signaux synchrones dont les
  handlers rappellent `state.borrow()` (panic « already mutably borrowed »).
- Un drapeau `updating` neutralise les handlers pendant les mises à jour
  programmatiques (undo, preset, preset de fichier).
- Les actions `win.*` sont déclarées dans un `SimpleActionGroup` inséré sur la
  fenêtre ; les accélérateurs passent par un `ShortcutController` greffé à la
  fenêtre (`gtk_shortcut_action_parse_string` attend `action(win.nom)`), les
  raccourcis non-`Ctrl` par un `EventControllerKey`.
- **Curseurs** (`controls.rs`) : un `GtkScale` doublant chaque `SpinRow` à
  course large. GTK n'a pas d'échelle logarithmique, le curseur travaille donc en
  position relative (0 → 1) et `SliderSpec` (recopié par valeur dans les
  callbacks, qui ne peuvent pas capturer le widget) fait la conversion via
  `frontend::Curve`, en arrondissant à la précision de la `SpinRow`.
  `adw::PreferencesGroup` n'accepte que des `AdwPreferencesRow` et le suffixe
  d'un `AdwActionRow` n'est pas extensible : la rangée de curseur est donc une
  `ActionRow` sans titre, à droite de laquelle le curseur s'aligne — et c'est
  elle qu'il faut masquer quand le réglage doublé disparaît, pas le curseur seul.
- **Parité de rendu** : ni l'un ni l'autre front-end ne module l'opacité du
  résultat pendant un calcul. Le voile que GTK appliquait (55 % sur le résultat,
  70 % sur la comparaison) rendait l'image terne sans raison — le caractère
  provisoire du rendu est déjà porté par le texte de la barre d'état. Toute
  divergence visuelle entre les deux doit être justifiable par une ligne de code
  présente des deux côtés.
- **Taille d'export** (`exports.rs`) : le worker encode le rendu et publie
  `Msg::ExportSizes` sur le canal existant — seule la boucle GTK touche un
  widget, et l'étiquette est rafraîchie depuis le handler. GTK n'a pas d'endroit
  où sonder un mutex.
- **`commit_value_change`** (`wire.rs`) est le point de sortie commun des
  `SpinRow` et des curseurs : il compare `params` avant/après avant de
  planifier un recalcul (GTK réémet `value-changed` au retrait du focus, avec la
  valeur ré-analysée du champ) et resynchronise les widgets quand la valeur
  venait d'un curseur.

## 10.4 Dithering (`src/filter/dither.rs`)

Quatre algorithmes de quantification de palette, choisis par
`FilterParams::dithering` :

- `Off` : couleur la plus proche, sans motif.
- `FloydSteinberg` : diffusion de l'erreur vers quatre voisins — la méthode
  historique, et la seule qui propagait l'erreur avant cette section.
- `Riemersma` : file de `taps` pixels le long de la ligne, poids géométriques de
  somme 1. Chaque part n'est versée **qu'une fois** (décalage pur, pas de
  réinjection de l'erreur en attente) : la moyenne est donc conservée exactement.
  `RIEMERSMA_DECAY` est calibré sur un dégradé de 160 px de large — à 0,7,
  l'écart moyen entre pixels voisins passe de 127 à 66, ce qui est le compromis
  habituel de Riemersma.

  **La file enjambe la fin des lignes**, et le balayage est **serpentin** : la file
  a la taille de `taps` (et non celle de l'image, ce qui perdait des parts sur les
  images étroites), elle n'est pas remise à zéro entre deux lignes, et une ligne
  sur deux est parcourue en sens inverse — la part d'erreur qui traverse la fin
  de ligne arrive donc sur le pixel juste en dessous. Mesuré : la remise à zéro
  jetait le résidu et laissait une dérive de 1,0 unité de luminance sur une rampe
  horizontale (0,83 sur un dégradé 2D) ; elle est aujourd'hui de 0,00.

  **Ce que la conservation de la moyenne ne prouve pas** — établi par mutation,
  pas supposé. Un test « la luminance moyenne survit à la quantification » échoue
  si l'on inverse le signe des poids (rétroaction positive, dérive de 37,85), mais
  **passe** si l'on supprime la normalisation des poids, et **passe** aussi si l'on
  supprime toute propagation d'erreur. Deux raisons structurelles : la diffusion
  est une boucle de rétroaction fermée — l'erreur injectée change le choix du
  quantificateur, donc l'erreur suivante, et le régime permanent conserve la
  moyenne quel que soit le gain ; et la quantification de chaque pixel
  indépendamment conserve déjà la moyenne d'une rampe monotone, les marches de
  l'escalier se compensant.

  Répartition vérifiée des contrôles : la **stabilité** de la boucle est gardée par
  le test de moyenne, le **lissage** (donc la présence et le gain d'une diffusion)
  par `riemersma_tail_smooths_the_pattern`, et l'**invariant de calibration** par
  `les_poids_de_la_queue_soment_a_un`, sur la construction des poids
  (`riemersma_weights`) — seul test que la désnormalisation fait échouer. Règle
  générale : toute propriété de bout en bout est confrontée à une mutation avant
  d'être considérée comme probante.
- `Bayer4` / `Bayer8` : tramage ordonné, sans diffusion. Le pixel arbitre entre
  ses deux couleurs de palette les plus proches d'après le seuil de la matrice à
  sa position, projeté sur le segment qui les relie. La matrice est **générée**
  par `M(2n) = 4·M(n) + [[0, 2], [3, 1]]` (Bayer, 1973), jamais recopiée.

Sérialisation : `dithering = "bayer4"`. Les presets 0.1 écrivent
`dithering = true` ; `deserialize_dithering` accepte booléen *et* nom, donc
aucun fichier existant ne devient illisible. Côté CLI, `--dithering` sans
valeur vaut Floyd-Steinberg (`Option<Dithering>` + `default_missing_value` :
avec `num_args = 0..=1`, un type simple rendrait l'argument obligatoire).

## 11. Taille de l'export (`src/export.rs`)

Aucune formule ne donne la taille d'un PNG ou d'un WebP de façon fiable : elle
dépend de l'entropie du rendu. `measure_export_sizes` encode donc réellement
l'image, par format et en parallèle (rayon), via le **même** chemin que
l'export — `frontend::encode_rgba_extension`, utilisé aussi bien par
`save_rgba_image` que par la mesure. Un test vérifie que la taille annoncée est
celle du fichier réellement écrit.

Deux garde-fous : la mesure ne porte que sur le résultat définitif (invalidée
par génération quand l'utilisateur recommence à régler), et le WebP — *sans
perte*, donc lent à encoder — n'est pas mesuré au-delà de
`export::WEBP_MEASURE_LIMIT` (4 Mpx) ; l'interface affiche alors « — » plutôt
qu'un chiffre inventé.

## 12. Export SVG

`render_svg_from_dots(w, h, dots, params) -> Result<String>`

Génère un document SVG autonome avec :
- `<rect>` de fond (couleur `bg_color`)
- Un élément SVG par dot selon `dot_shape` :
  - `Circle` → `<circle cx cy r fill>`
  - `Square` → `<rect x y width height fill>`
  - `Ellipse` → `<ellipse cx cy rx ry transform fill>`
  - `RegularPolygon` → `<polygon points fill>`

La taille du SVG est identique à l'image source en pixels.
Le SVG peut être ouvert dans un navigateur, Inkscape, ou vectorisé davantage.

**Halftone :** quand `algorithm == Halftone` et qu'un mode d'encre est actif,
les points sont enveloppés dans un groupe
`<g style="mix-blend-mode:multiply;isolation:isolate">`. Les encres sont
soustractives, exactement comme le compositeur raster `render_halftone` :
magenta sur jaune doit donner rouge, pas rester magenta.

**Le dithering reste raster.** C'est une passe de diffusion d'erreur / de trame
ordonnée sur les pixels finaux, pas une propriété des points : le modèle SVG
par point ne peut pas la représenter. L'export réussit quand même, mais le CLI
émet un avertissement et les deux GUI affichent une notification, pour que
l'écart avec le PNG soit explicite.

**API publique :**
```text
pub fn render_svg_from_dots(w: u32, h: u32, dots: &[Dot], params: &FilterParams) -> Result<String>
pub fn render_svg(src: &RgbImage, params: &FilterParams) -> Result<String>
pub fn render_svg_dynamic(src: &DynamicImage, params: &FilterParams) -> Result<String>
```

---

## 13. Outils de qualité

### Disponibles immédiatement

```bash
# Vérification de types sans compiler (gtk exclu : exige GTK4/libadwaita)
cargo check --features gui,gpu,avif
cargo check --no-default-features          # CLI seul

# Formatage automatique du code
cargo fmt

# Linter Rust officiel
cargo clippy --features gui,gpu,avif --all-targets -- -D warnings
cargo clippy --no-default-features --all-targets -- -D warnings

# Tests unitaires (src/filter/* + src/main.rs + src/color.rs)
cargo test --lib

# Tests d'intégration (tests/*.rs)
cargo test --features gui,gpu,avif
cargo test                                  # défaut : bibliothèque + CLI, sans GUI

# Benchmarks (criterion)
cargo bench

# Générer la documentation Rust
cargo doc --no-deps --features gui,gpu,avif

# Valider les métadonnées desktop/AppStream/Flatpak livrées
desktop-file-validate packaging/*.desktop
appstreamcli validate --no-net packaging/*.metainfo.xml
flatpak-builder --show-manifest packaging/flatpak/io.github.pvtc.pointimg-gtk.yml > /dev/null
```

### Installés

```bash
# cargo-audit — détection de vulnérabilités dans les dépendances
cargo install cargo-audit
cargo audit
# Note : la cible optionnelle `avif` tire `paste` (RUSTSEC-2024-0436, alerte de
# maintenance) documentée dans .cargo/audit.toml — non bloquant.

# cargo-deny — licences, versions dupliquées et origines des sources
cargo install cargo-deny
cargo deny check
```

### CI (GitHub Actions)

Le pipeline complet vit dans `.github/workflows/ci.yml` et tourne à chaque
push/PR sur `main` :

- **fmt** — `cargo fmt --check`
- **clippy** — matrice `ubuntu/macos/windows`,
  `cargo clippy --features gui,gpu,avif --all-targets -- -D warnings` +
  `--no-default-features --all-targets` (CLI seule) et
  `--no-default-features --features gpu` (build GPU autonome, qui ne peut pas
  hériter des backends wgpu via `egui-wgpu`)
- **test** — matrice `ubuntu/macos/windows`,
  `cargo test --features gui,gpu,avif --locked` + `cargo test --locked`
  (bibliothèque + CLI)
- **gpu** — adaptateur logiciel lavapipe (ICD résolu à l'exécution plutôt
  qu'un nom de fichier codé en dur), parité CPU/GPU de la densité ; le test
  échoue au lieu de sauter quand aucun adaptateur n'est trouvé
- **msrv** — `cargo +1.100 check --features gui,gpu,avif --locked` (et `stable`)
- **build** — `cargo build --release --features gui,gpu,avif`
- **gtk** — Linux uniquement, installe `libgtk-4-dev`/`libadwaita-1-dev`,
  clippy + build release de `pointimg-gtk`
- **packaging** — `desktop-file-validate`, `appstreamcli validate --no-net` et
  `flatpak-builder --show-manifest`
- **docs** — `cargo doc --no-deps --features gui,gpu,avif` avec
  `--cfg docsrs -D warnings`
- **audit** — `cargo audit` (+ workflow planifié)
- **deny** — `cargo deny check`
- **fuzz-build** — smoke tests nightly `cargo fuzz` (100 runs par cible)

Le workflow s'exécute avec un `GITHUB_TOKEN` en lecture seule, annule les runs
devenus obsolètes sur la même ref, borne chaque job avec `timeout-minutes` et
épingle les runners Ubuntu sur 24.04 (`ubuntu-latest` est passé à 26.04 en
renommant l'ICD lavapipe de Mesa).

`gtk` est volontairement exclu de `--all-features` partout : GTK4 et libadwaita
ne sont pas disponibles sur tous les runners ni sur docs.rs.
