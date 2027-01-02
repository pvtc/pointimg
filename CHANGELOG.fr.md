# Changelog

Tous les changements notables de ce projet seront documentés dans ce fichier.

Le format est basé sur [Keep a Changelog](https://keepachangelog.com/fr/1.1.0/),
et ce projet adhère au [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Modifié

- **Canaux halftone et séparation CMJN en parallèle** : chaque canal d'encre
  est désormais tramé dans sa propre tâche rayon (`screen_channels`), et la
  séparation CMJN traite les lignes en parallèle. L'ordre des dots est
  conservé (ordre des canaux puis ordre de génération), donc le résultat est
  identique bit à bit (vérifié par
  `parallel_channel_screening_preserves_channel_and_dot_order`). Mesuré en
  1024×1024 : dots CMJN 15,4 ms → 3,8 ms et `apply` 19,0 ms → 8,0 ms ;
  dots dominant-6 73,9 ms → 55,8 ms et `apply` 80,4 ms → 59,9 ms.
- **k-means des couleurs dominantes sur les couleurs uniques** : l'accumulation
  de chaque itération somme chaque couleur unique pondérée par son nombre de
  pixels (sommes entières exactes en f64, donc identiques bit à bit) avec une
  réduction parallèle déterministe au lieu de parcourir chaque pixel, et la
  table des couleurs utilise un petit hasher FNV-1a au lieu de SipHash. Sur le
  benchmark 1024×1024, `unique_pixel_colors` passe d'environ 30 ms à 14 ms.
- **Parcours par tranches de lignes** : `build_dots_from_seeds`,
  `util::pixel_sum` et `density::zone_density` lisent des tranches de ligne
  contiguës au lieu d'appeler `get_pixel` par pixel.

- **Lookups gamma en parallèle sur les tampons bruts** : `map_image`,
  `map_rgba_image_rgb` et `srgb_to_linear_f32_image` ne parcourent plus l'image
  pixel par pixel avec `get_pixel`/`put_pixel`. Chaque pixel étant
  indépendant, les transformations tournent en parallèle sur des tranches
  contiguës d'octets/`f32`, avec un résultat identique bit à bit. La
  conversion sRGB → linéaire `f32` du halftone CMJN gamma utilise aussi une
  LUT de 256 entrées au lieu d'appeler `powf` par canal. Mesuré sur une image
  1024×1024 : `srgb_to_linear_image` 1,18 ms → 0,35 ms, `linear_to_srgb_image`
  1,06 ms → 0,27 ms, `srgb_to_linear_f32_image` 15,45 ms → 0,49 ms.
- **Décodage sRGB : saut de la transformation ICC identité** : avec
  `--input-profile auto` sans profil embarqué, ou un `srgb` explicite,
  `decode_to_srgb` rend directement l'image décodée au lieu d'exécuter une
  transformation moxcms sRGB → sRGB et d'allouer ses tampons `f32`. Mesuré sur
  un PNG sRGB 2048×2048 : 52,5 ms → 21,0 ms, comme `image::open`.
  `was_converted` n'est plus vrai quand un profil embarqué est ignoré parce que
  `srgb` a été demandé.
- **Conversions d'images sur tampons bruts et table alpha mutualisée** :
  `flatten_rgba_on_bg`, `rgb_to_rgba_opaque` et l'encodeur RGBA sans alpha
  tournent en parallèle sur des tranches brutes au lieu d'appels
  `get_pixel`/`put_pixel` par pixel ; `extension_preserves_alpha` et
  `format_preserves_alpha` partagent une seule liste d'extensions. Mesuré en
  1024×1024 : `flatten_rgba_on_bg` 6,13 ms → 1,25 ms, `rgb_to_rgba_opaque`
  1,02 ms → 0,22 ms.
- **Quantification de palette dédupliquée et parallélisée** : `quantize_dots`
  calcule le centre le plus proche une seule fois par couleur unique (et sort
  tôt quand les couleurs uniques tiennent déjà dans la palette), tandis que
  `compute_centers` parallélise la recherche par couleur. Le résultat reste
  identique bit à bit. Mesuré sur 20 000 dots à 256 couleurs uniques pour une
  palette de 16 : 1,67 ms → 0,72 ms ; pour une palette de 256 (aucune
  réduction nécessaire) : 24,05 ms → 0,22 ms.
- **Séparation halftone** : la séparation CMJN parcourt le tampon d'image au
  lieu de recalculer `idx % width` / `idx / width` par pixel, et la séparation
  en couleurs dominantes calcule la couverture de chaque couleur unique une
  fois au lieu de la répéter par pixel. Identique bit à bit. Mesuré en
  1024×1024 : dots CMJN 16,0 ms → 14,2 ms, dots dominant-6 94,2 ms → 79,9 ms.
- **Scanners de dithering sur lignes brutes** : Floyd-Steinberg et Riemersma
  lisent et écrivent des tranches de ligne contiguës au lieu d'appels
  `get_pixel`/`put_pixel` par pixel ; la sortie reste identique bit à bit.
- **Nouveaux benchmarks** : `gamma/grid-gamma` et `rgba/palette-riemersma` dans
  `benches/filter.rs` couvrent les chemins optimisés.

### Corrigé

- **Départage du kd-tree avec des graines dupliquées** : `SeedGrid::nearest` et
  `nearest_by` élaguaient le sous-arbre lointain quand la distance au plan de
  séparation égalait le meilleur courant (`<` au lieu de `<=`) : avec des
  graines partageant une position (par exemple plus de points demandés que de
  pixels), un indice plus petit du côté lointain pouvait être sauté, violant le
  contrat « le plus petit index gagne » (le test reproduisait l'indice 1 au
  lieu de 0). L'égalité n'est désormais élaguée que si le sous-arbre lointain
  ne peut pas contenir un indice plus petit, ce qui garde les nuages de
  doublons rapides.
- **Graines non finies** : `SeedGrid` triait avec `partial_cmp(...).unwrap()`,
  qui paniquait sur des coordonnées de graine NaN ; il utilise désormais
  `total_cmp` et explore les deux côtés d'une séparation NaN.
- **Annulation dès l'entrée** : `apply_with_progress`,
  `apply_with_iteration_counts`, `compute_dots_with_iteration_counts` et
  `apply_rgba_with_iterations` vérifient le jeton d'annulation avant tout
  travail (y compris la linéarisation gamma). Un appel déjà annulé avec
  `iterations = 0` allait au bout et rendait `Ok` au lieu de `Cancelled`.
- **Images vides** : `compute_density_map`/`compute_density_map_cpu` ne
  paniquent plus sur une image de largeur nulle (`par_chunks_mut(0)`), et les
  rendus publics (`render_rgba`, `render_halftone`) rendent une image vide pour
  des dimensions nulles au lieu de paniquer ; `importance_sample` ne produit
  aucune graine sur une image vide.
- **Liste des images récentes d'egui** : `InterfacePrefs::push_recent`
  collectait les dix emplacements existants avec
  `collect::<Option<Vec<_>>>()`, qui rend `None` dès qu'un emplacement est
  vide. Comme la liste est normalement plus courte que dix, chaque ajout
  repartait d'une liste vide et effaçait toutes les entrées précédentes
  (`unwrap_or_default()`). Elle lit désormais les entrées présentes comme
  `recent()`, les conserve, déduplique et plafonne à `MAX_RECENT` ; couvert par
  un test de régression sur une liste partiellement remplie et un rechargement
  depuis le disque.
- **Plantage de la comparaison GTK sur un contenu étroit** : le curseur de
  balayage utilisait `(total_w * split).clamp(1.0, total_w - 1.0)`, qui panique
  quand `total_w < 2.0` (aperçu large d'un pixel : image très étroite, ou zoom
  minimum à 2 %). `split_cursor_x` ne borne le curseur à un pixel des bords que
  lorsqu'il y a la place, et ne clampe plus la plage invalide.
- **Carte de densité périmée après changement de la sensibilité variance** :
  egui ne faisait que positionner `density_pending` et GTK mettait seulement la
  demande en file ; un « Recalculer » avant la fin du debounce réutilisait donc
  la carte en cache calculée avec l'ancienne sensibilité et marquait le résultat
  comme final. egui appelle désormais `invalidate_density` (incrément de
  génération, jeton d'annulation, slot vidé) dès que le curseur bouge, et
  `queue_density` côté GTK vide `density_data`/`density_scale` et incrémente
  immédiatement la génération et le jeton d'annulation.
- **egui : choisir Halftone laissait le mode d'encrage à `Off`** : la liste
  d'algorithmes appelle maintenant le helper partagé
  `frontend::ensure_halftone_mode`, qui sélectionne la rosette CMJN classique
  (15°/75°/0°/45°) comme GTK, au lieu d'échouer à la validation
  (« l'algorithme Halftone nécessite un mode cmyk ou dominant »).
- **egui : boucle de finalisation après un calcul en échec** : un aperçu échoué
  laissait le résultat précédent en place, si bien que
  `finish_pending_compute` replanifiait sans fin la passe pleine résolution
  automatique, qui échouait à nouveau. Un drapeau `compute_failed`, positionné
  par `collect_errors` et remis à zéro par `start_compute`, arrête la boucle et
  conserve le statut d'erreur au lieu de l'écraser par « Aperçu calculé —
  finalisation en cours… ».
- **GTK : changer la qualité pendant une passe pleine résolution était ignoré**
  : le handler de qualité passe par `State::set_quality`, qui remet
  `final_pass` à faux et retire le minuteur de finalisation en attente, comme
  `set_quality` côté egui.
- **egui : Stop/Échap ignorait un debounce ou une finalisation en attente** :
  `cancel_compute` sortait immédiatement si aucun worker ne tournait. Elle
  annule désormais le debounce en attente, la finalisation automatique et le
  recalcul de densité, avec le même comportement que `cancel_compute` côté GTK.
- **Le presse-papiers contenait le damier de transparence** : copier un rendu
  transparent passait par le composite d'affichage des deux interfaces, donc
  l'image collée était opaque avec un damier gris. Le presse-papiers reçoit
  maintenant les pixels RGBA avec leur alpha (`rgba_to_color_image` en egui ;
  `rgba_to_texture`/`rgba_clipboard_bytes` en GTK), le damier restant réservé
  aux aperçus à l'écran.
- **egui : la liste de presets ne permettait pas de quitter « Personnalisé »**
  : elle n'appliquait un preset que si `current.is_some()`, donc sélectionner
  une entrée en état personnalisé était ignoré silencieusement. La condition
  est supprimée ; l'entrée explicite « Personnalisé » reste sans effet.
- **Documentation** : le module filtre annonçait « Four partitioning
  algorithms » tout en en listant cinq ; `ARCHITECTURE.md`/`ARCHITECTURE.fr.md`
  décrivent maintenant la carte de densité calculée sur la luminance seule, la
  densité du quadtree fondée sur le contraste, les plafonds de voisinage du
  quadtree et de k-means, et le départage du kd-tree.

## [0.3.0] - 2026-12-22

### Modifié

- **Rendu halftone en bandes parallèles** : le compositeur multiply était la
  dernière passe de dessin entièrement séquentielle. Comme le chemin RGB/RGBA, il
  découpe désormais le canvas en bandes horizontales ; le multiply agit pixel par
  pixel et chaque bande rejoue l'ordre global des dots, donc le résultat arrondi
  en `u8` est identique bit à bit à la boucle séquentielle. Mesuré 11,4 ms →
  6,6 ms sur le benchmark CMYK 400×400 (−42 %), 10,9 ms → 7,9 ms pour
  dominant-6.
- **Tramage ordonné parallélisé** : Bayer 4×4/8×8 ne propagent rien d'un pixel à
  l'autre, les lignes sont donc traitées avec rayon ; la sortie est inchangée (un
  test de régression sur le nombre de threads le garantit). Mesuré 4,9 ms →
  3,0–3,6 ms sur le nouveau benchmark `rgba/palette-bayer8` (−26 à −38 %).
- **Le rendu en bandes saute les dots hors bande** : `band_buckets` indexe les
  dots une fois par bande, ce qui fait passer le parcours par bande de
  O(bandes × dots) à O(dots + chevauchements). L'ordre des dots dans chaque
  bande est préservé, donc l'image rendue est identique. Mesuré −5 % sur le
  benchmark halftone CMYK (les autres groupes sont dans le bruit de cette
  machine).
- **Carte de densité** : les tables d'aires sommées sont désormais construites
  par blocs de lignes en parallèle (taille de bloc fixe, donc les valeurs ne
  dépendent pas du nombre de threads), la requête par pixel se fait ligne par
  ligne sans division par pixel, et la normalisation est parallèle aussi.
  Mesuré 26,8 ms → ~14 ms sur une image 2048×2048, ce qui accélère tous les
  algorithmes puisqu'ils paient tous cette carte.
- **Les réglages sans effet sont grisés au lieu d'être masqués** : les deux
  interfaces utilisent la même politique `frontend::setting_applies` pour
  désactiver les contrôles qui ne peuvent pas changer le rendu courant —
  colonnes de grille hors Grid, itérations de Lloyd hors K-means/Voronoi,
  graine sur les algorithmes déterministes et avec le screening AM, tous les
  réglages de placement sous Halftone, et les options de la forme non
  sélectionnée. Les contrôles restent visibles pour être découvrables, et une
  table partagée évite toute divergence entre egui et GTK.
- **egui/eframe 0.37** : la pile GUI passe de 0.36 à 0.37. Seul ajustement
  nécessaire ici : `egui::Id::new` → `egui::Id::unique`, renommé en amont.
  Dependabot groupe désormais les deux crates : séparées, chaque mise à jour
  laissait le lockfile incohérent et tous les contrôles `--locked` échouaient.
- **Audit** : la configuration passe dans `.cargo/audit.toml`, seul
  emplacement lu par `cargo audit` (l'ancien `audit.toml` à la racine était
  silencieusement ignoré). `serde_json` 1.0.157 corrige RUSTSEC-2026-0649/0650
  dans le graphe de développement réservé à criterion, et `pin-project-lite`
  0.2.19 remplace la 0.2.18 retirée. Les avis de maintenance pour `zvariant`,
  `zvariant_derive` et `zbus_names` (fusionnés dans `zbus` 6) sont documentés
  et ignorés : ils n'atteignent la compilation Linux `gui` que via le pont
  AT-SPI d'AccessKit, dont la pile dépend encore de zbus 5.
- **Dépendances** : `log` 0.4.35, `moxcms` 0.9.2, `toml` 1.2.3, `clap` 4.6.10,
  `anyhow` 1.0.105, `env_logger` 0.11.12, `pollster` 1.0.3 et `rfd` 0.18 ;
  GitHub Actions `checkout` v7, `upload-artifact` v7, `download-artifact` v8
  et `action-gh-release` v3 (les entrées utilisées sont inchangées). La limite
  Dependabot `github-actions` passe de 2 à 5 : à 2, plusieurs mises à jour
  étaient silencieusement omises. Les lockfiles racine et fuzz sont rafraîchis
  aux versions compatibles Rust 1.100 (35 puis 21 paquets), avec validation de
  la mise à jour majeure transitive `jiff` 1.0.3.
- **Manifeste** : `package.homepage` supprimé — Cargo 1.100 le signale comme
  redondant avec `package.repository`, et la compilation redevient sans
  warning.
- **MSRV 1.100** : `rust-version`, la matrice CI, les badges README et
  `ARCHITECTURE` passent de 1.97 à 1.100 ; le job `msrv` épingle désormais
  `+1.100`.
- **Lints Cargo** : `[lints.cargo] unused_dependencies = "deny"` fait échouer
  la compilation quand une dépendance déclarée n'est plus utilisée.
- **Délai de publication des dépendances** : `.cargo/config.toml` fait ignorer
  au résolveur les versions de moins de 3 jours, et Dependabot applique le même
  délai — une version compromise est presque toujours retirée dans les heures
  qui suivent. Les versions déjà présentes dans `Cargo.lock` restent valides.
  Un correctif urgent, ou une version déjà testée à la main, peut toujours être
  pris avec
  `CARGO_RESOLVER_INCOMPATIBLE_PUBLISH_AGE=allow cargo update -p <crate> --precise <version>` ;
  les mises à jour de sécurité Dependabot ne sont jamais retardées.
- **Commentaires** : les commentaires de configuration (build, CI) sont en
  anglais, comme les sources Rust.
- **Les features par défaut sont désormais vides** : la bibliothèque et le CLI
  ne tirent plus eframe/wgpu/GTK tant que `gui` ou `gtk` n'est pas demandé.
  `cargo build` produit le CLI ; `cargo install pointimg` l'installe sans la
  pile GUI. Les jobs de release passent explicitement `--features gui`.
- **Releases Linux** : le CLI x86_64 et la GUI egui sont construits sur
  Ubuntu 22.04 au lieu de 24.04, ce qui abaisse l'exigence de glibc. L'archive
  GTK reste sur 24.04 (GTK 4.14) et renvoie au manifest Flatpak pour les
  systèmes plus anciens.
- `ensure_image_extension` n'accepte plus `.svg` pour un export raster : un nom
  `.svg` saisi retombe sur l'extension raster par défaut au lieu d'échouer dans
  l'encodeur.
- Le README et la documentation d'architecture correspondent maintenant aux
  vraies exigences GTK (4.14+ / libadwaita 1.5+), aux versions egui/rfd, à la
  couverture des architectures Linux et au comportement SVG/dithering.
- **Durcissement de la CI** : le workflow s'exécute avec un `GITHUB_TOKEN` en
  lecture seule, annule les runs obsolètes sur la même ref, borne chaque job
  avec `timeout-minutes` et épingle les runners Ubuntu sur 24.04 —
  `ubuntu-latest` passant à 26.04 a renommé l'ICD lavapipe de Mesa et cassé le
  job GPU. Le job `docs` échoue désormais sur les avertissements rustdoc
  (`-D warnings`). Les suites sont exécutées une seule fois par OS : le job GTK
  ne teste que son binaire et le GPU conserve son job de parité dédié.
- **Passe de densité GPU** : l'instance, le device et le pipeline de calcul wgpu
  sont créés une seule fois puis mis en cache au lieu d'être reconstruits à
  chaque recalcul d'aperçu. `gpu_available()` vérifie maintenant qu'un device
  peut réellement être créé, et le build `gpu` autonome est linté sur les trois
  OS ; un test de régression vérifie qu'au moins un backend wgpu est compilé.

### Ajouté

- **`--grid-gap` / « Espacement des carrés »** : l'espace vide entre les points
  du Grid est désormais réglable directement en fraction de cellule (`0` =
  points qui se touchent, `0.9` = points minuscules, `0.2` par défaut =
  l'ancien plafond de `0,4 × cellule`). Les anciens presets sans cette clé
  gardent le rendu historique. Le réglage est présent dans les deux interfaces
  et désactivé hors de l'algorithme Grid.
- **Manifest Flatpak** pour la GUI GTK4 (`packaging/flatpak/`), avec
  `cargo-sources.json` vendorisé. Il supprime la dépendance à la glibc/GTK de
  l'hôte et devient la distribution Linux portable. Un job CI valide le
  manifeste avec `flatpak-builder --show-manifest`.
- **Tests d'intégration du CLI** (`tests/cli.rs`) : image seule, indexation du
  batch, batch parallèle, presets versionnés et échecs propres. Ils couvrent
  `main.rs`, que les tests de la bibliothèque ne pouvaient pas atteindre.
- **Validation packaging** en CI : `desktop-file-validate`, `appstreamcli
  validate --no-net` et le manifeste Flatpak.
- **`cargo-deny`** en CI (`deny.toml`) : licences, versions dupliquées et
  origines des sources, en complément de l'audit de vulnérabilités.
- **Provenance de build** sur les releases (`actions/attest-build-provenance`) :
  un artefact peut être vérifié contre ce workflow et ce dépôt.
- **Composition SVG du halftone** : les points sont dans un groupe
  `mix-blend-mode: multiply; isolation: isolate`, comme le compositeur
  soustractif raster.
- **Chargement d'image et export en arrière-plan** dans les deux interfaces :
  décodage, conversion ICC, encodage PNG/WebP et génération SVG ne bloquent
  plus le thread UI.
- **Métadonnées AppStream** pour les deux applications
  (`packaging/io.github.pvtc.pointimg-gtk.metainfo.xml`,
  `packaging/io.github.pvtc.pointimg-gui.metainfo.xml`) :
  résumé, liste de fonctionnalités et capture d'écran en anglais et en français,
  validés par `appstreamcli`. Les logithèques ont désormais autre chose à
  afficher que l'entrée de bureau.
- **Identifiants reverse-DNS** : les fichiers `.desktop` et metainfo
  deviennent `io.github.pvtc.pointimg-{gtk,gui}.*`, conformes à l'identifiant
  de développeur ; `appstreamcli validate` passe désormais sans aucun warning.
- **Dependabot** : mises à jour hebdomadaires du workspace Cargo racine, du
  workspace fuzz et des GitHub Actions, la pile GTK étant groupée dans une seule
  pull request pour que `gtk4` et `libadwaita` avancent ensemble.
  (`.github/dependabot.yml`)
- **Archive de release Linux** : le workflow de release range les deux
  exécutables GUI dans une arborescence FHS (`bin/`, `share/applications`,
  `share/metainfo`, `share/icons`) et régénère les icônes `hicolor` depuis le
  SVG avant l'empaquetage. (`.github/workflows/release.yml`)
- **Outillage de traduction** (`scripts/sync-i18n.py`, enveloppé par
  `scripts/update-i18n.sh`) : extrait les msgids `gettext("…")` des sources
  Rust, conserve les traductions existantes, purge les entrées obsolètes,
  recompile le `.mo` et sort en erreur si une traduction manque. La CI
  l'exécute et échoue quand `locales/` n'est pas à jour.

### Corrigé

- **Destruction de fichiers par le CLI** : `--save-preset` attend désormais tous
  les précontrôles et ne peut plus écraser une entrée ou une sortie. Le batch
  refuse aussi toute sortie qui écraserait n'importe quelle entrée, avec chemins
  normalisés avant le premier rendu.
- **Exports obsolètes dans egui et GTK** : chaque résultat est associé à une
  révision des paramètres. Un changement invalide immédiatement le rendu, les
  points SVG et les mesures d'export ; un worker tardif ne peut plus rouvrir la
  fenêtre d'export.
- **Rendus et algorithmes** : le halftone CMJN gamma réencode son composite
  linéaire en sRGB ; Riemersma accumule au lieu d'écraser les erreurs en attente ;
  la palette conserve les couleurs disponibles quand aucune réduction n'est
  nécessaire ; les graines Voronoi dupliquées gardent un point visible.
- **Halftone et voisinage** : une fréquence très basse ne provoque plus d'overflow
  ni de boucles hors image, et un kd-tree remplace la recherche quadratique des
  voisins alignés verticalement.
- **Exports et robustesse** : GIF est réellement encodable dans les GUI, un profil
  ICC explicite est refusé pour BMP/GIF/AVIF avant toute conversion, le
  remplacement Windows ne supprime plus la cible avant renommage, et les chemins
  RGBA/SVG ne rendent plus une image RGB destinée à être jetée.
- **Grid et bords du canvas** : les cellules partielles sont désormais rendues,
  y compris sur les images très fines, et la grille pivotée couvre les bords au
  lieu de laisser des zones vides.
- **Qualité du rendu** : les rayons halftone restent bornés et croissants avec
  l'encre, le k-means de palette réinitialise les clusters vides, l'anti-aliasing
  ne rate plus les formes fines et le Quadtree utilise bien le contraste local.
- **Profils ICC gris** : les images Luma/LumaAlpha 8 et 16 bits utilisent les
  layouts Gray/GrayAlpha avant conversion vers le pipeline RGB/RGBA.
- **Workers interactifs** : les publications egui sont protégées par génération
  sous verrou, la density map GTK est débouncée et annulable, et RGBA/Halftone
  propage le jeton d'annulation jusqu'au rendu et au dithering.
- **Écritures et releases** : temporaires exclusifs en 0600 avec `O_NOFOLLOW`,
  permissions Unix de la cible préservées, encodeurs CLI écrivant dans le
  descripteur ouvert, et `SHA256SUMS` généré avec les noms plats publiés.
- **« density map invalide » dans les interfaces** : GTK étiquetait avec
  l'échelle de l'aperçu une carte de densité calculée sur l'image pleine
  résolution d'un passage final ; le calcul suivant pouvait donc réutiliser
  une carte de la mauvaise taille. L'échelle est désormais calculée par un
  helper partagé dans les deux interfaces, et les workers vérifient en plus
  la taille de la carte avant d'emprunter le chemin en cache.
- **Plafond de rayon Grid trop brutal** : le plafond dur aplatissait tous les
  points et rendait `max_boost` et les rayons sans effet sur Grid (à boost 8,
  tous les points avaient le même rayon). Un plafond progressif et monotone
  borne toujours l'espacement, mais laisse la luminance et le boost visibles.
- **Taille des points Quadtree et K-means** : aucun des deux ne plafonnait son
  rayon, si bien qu'un point pouvait couvrir plusieurs voisins (jusqu'à ~7×
  l'espacement entre voisins pour le quadtree). Un plafond progressif ne
  compresse désormais que les points excessifs et laisse les autres presque
  intacts (rayon médian −30 % sur une image test), pour préserver l'allure des
  presets. Les vignettes ont été régénérées et leurs noms de fichiers ne
  dépendent plus de la langue : le générateur créait un second jeu de fichiers
  quand on le lançait sous une autre locale.
- **Gamma avec palette réduite** : le chemin raster quantifiait les couleurs en
  espace linéaire puis les ré-encodeait en sRGB, alors que le SVG quantifiait
  des points déjà sRGB ; les deux exports d'une même image n'avaient donc pas
  la même palette. Le SVG passe désormais aussi par l'espace linéaire quand
  `--gamma` est actif.
- **Validation des paramètres et limites de ressources** : `dominant-N` est
  borné à 2–32 côté CLI et dans `validate_params` (un preset avec un `N`
  énorme allouait une carte pleine résolution par canal) ; les angles CMYK et
  l'angle de base sont vérifiés finis, au lieu de produire des points NaN qui
  perdaient silencieusement une encre et faisaient échouer l'export SVG.
- **Erreurs CLI exploitables** : les journaux de batch et le récapitulatif final
  affichent toute la chaîne anyhow ; `--help` ne mangle plus le token d'index ;
  les chemins ICC conservent leur casse ; les motifs de sortie ne touchent que
  le nom de fichier (un point dans un dossier n'est pas une extension) ; les
  collisions de sortie sont refusées ; `--jobs` est borné ; les globs ignorent
  les fichiers non pris en charge ; la version des presets est vérifiée dans
  les deux formats TOML et une table `[params]` mal formée pointe au bon
  endroit ; les dossiers parents sont créés ; les presets sont écrits
  atomiquement ; `--output-profile` explicite est refusé avant toute lecture
  ICC pour un SVG ; les options de forme sont validées au lieu d'être
  silencieusement corrigées. L'avertissement dithering n'est émis qu'une fois
  et la progression est aussi annoncée sur le chemin transparent.
- **Parité raster/SVG** : les polygones réguliers utilisent la même convention
  de sommets dans les deux rendus (décalage de 30° pour les hexagones), le
  halftone respecte une palette réduite en raster comme en SVG, et un halftone
  transparent conserve des pixels alpha partiel ou nul au lieu de rendre
  opaques tous les pixels touchés.
- **Interface egui** : Stop ne relance plus le calcul, undo/redo reconstruit
  l'image aplatie, le cache de carte de densité est réellement réutilisé, les
  tailles d'export ne sont mesurées qu'une fois par résultat, les vignettes de
  presets ne sont chargées qu'une fois, la navigation entre presets boucle
  dans les deux sens, et Échap/Ctrl+C/glisser-déposer suivent les mêmes règles
  que GTK.
- **Interface GTK** : un résultat d'aperçu périmé ne peut plus annuler un
  passage pleine résolution en attente, charger une nouvelle image réinitialise
  ce passage, l'export et la copie exigent un résultat final, l'image source est
  partagée par `Arc` au lieu d'être clonée à chaque aperçu, et le breakpoint
  de fenêtre étroite ne s'annule plus via le signal miroir du bouton.
- **AVIF et décodage d'entrée** : les helpers d'extension conservent l'alpha
  AVIF et reconnaissent le format, avec un avertissement quand un profil ICC
  ne peut pas être intégré ; l'image d'entrée n'est décodée qu'une fois au lieu
  d'être rouverte pour une vérification de dimensions.

- **Job de parité GPU** : `--features gpu` compilait `wgpu` sans aucun backend
  (`default-features = false` ne gardait que `wgsl`), donc le premier `Instance`
  paniquait avec « No wgpu backend feature … was enabled » ; la compilation GUI
  le masquait en héritant de `wgpu/default` via `egui-wgpu`. Les backends
  Vulkan, GL, Metal et DX12 sont désormais activés explicitement, et le chemin
  de calcul restreint l'instance à `Backends::PRIMARY` : `request_adapter`
  préférait sinon un adaptateur GL 3.3 incapable de créer un device de calcul,
  même quand un adaptateur Vulkan fonctionnel (lavapipe en CI) était disponible.
  Le test de parité considère désormais l'absence d'adaptateur comme un échec
  quand `POINTIMG_GPU` est défini : le job ne peut plus passer en sautant la
  comparaison. Le job résout aussi l'ICD lavapipe (`lvp_icd*.json`) au lieu de
  coder en dur `lvp_icd.x86_64.json`, nom abandonné par les paquets Mesa
  récents : pointer le loader vers un fichier absent le laissait sans aucun ICD.
- **Dérive de la documentation** : `ARCHITECTURE.md` et `ARCHITECTURE.fr.md`
  décrivaient un seul algorithme de dithering (il y en a quatre), omettaient
  `halftone` dans `--algorithm` et les options de profil ICC ; `CONTRIBUTING`
  liste maintenant les cibles fuzz, et le workflow i18n qu'il citait existe
  réellement.
- **Chaînes d'interface non traduites** : tailles mémoire et de fichier, noms et
  descriptions des presets, avertissements de dithering, erreurs ICC et de
  décodage, libellés d'annulation, notifications egui, boutons de confirmation
  et libellés de fenêtre GTK passent désormais par `gettext` ; les messages de
  validation des paramètres et les erreurs de carte de densité complètent la
  couverture.
- **Extensions de sortie en majuscules** : `format_preserves_alpha` comparait
  l'extension sans tenir compte de la casse alors que `image_format` la
  minusculait ; un export GUI vers `photo.PNG` encodait un PNG après avoir
  aplati le canal alpha sur le fond. Un test de non-régression couvre le cas.
- **Carrés à la place des caractères dans egui** : eframe était compilé sans
  ses polices embarquées ; les flèches (`←`, `→`) de la palette de commandes et
  des libellés d'annulation retombaient sur une police système qui ne les
  contient pas. `default_fonts` est activé et Hack — déjà fourni par epaint, et
  seule police embarquée couvrant U+2190–U+2193 — est ajouté en secours à la
  famille proportionnelle.
- **Entrée desktop GTK invalide** : le groupe `[Desktop Action open]` n'avait
  pas de clé `Actions=` correspondante, ce que `desktop-file-validate` refuse.
  L'action orpheline est supprimée et la validation packaging tourne en CI.
- **Types MIME desktop** : ils annonçaient des décodeurs PNM/PBM que la crate
  `image` n'active pas, et omettaient le GIF pourtant supporté.

### Ajouté

- **Index spatial kd-tree** : remplacement de la recherche en spirale du
  SeedGrid par un kd-tree, réduisant les requêtes du plus proche voisin de
  O(√n) à O(log n). Validé contre une recherche exhaustive avec des résultats
  identiques.
- **Initialisation k-means++** : remplacement de l'échantillonnage aléatoire
  par k-means++ pour de meilleurs clusters initiaux et une convergence plus
  rapide dans l'algorithme K-means.
- **Tests de propriété** : ajout de tests `proptest` validant les invariants
  (dimensions de sortie, bornes de densité, reproductibilité avec `rng_seed`).
- **Tests de régression** : ajout de tests de régression basés sur des images
  de référence pour tous les algorithmes et formes de points, avec
  `POINTIMG_UPDATE_REFERENCES=1` pour mettre à jour les références après des
  changements intentionnels.
- **Benchmarks supplémentaires** : grandes images 1024×1024, images uniformes
  vs bruitées, et impact du nombre d'itérations k-means.
- **Options CLI** : `--list-presets` pour lister les presets intégrés,
  `--describe-algo` pour obtenir les descriptions d'algorithmes et paramètres.
- **Cache des presets** : `builtin_presets()` met désormais en cache son
  résultat avec `OnceLock` pour éviter les recalculs (y compris les recherches
  gettext) à chaque appel.

### Corrigé

- **Artefact de bandes dans le rendu parallèle** : correction d'un mismatch
  entre le `n_bands` calculé et le nombre réel de chunks produits par
  `par_chunks_mut`, ce qui causait que certaines bandes n'étaient jamais
  rendues. Corrigé dans `draw_sorted_bands_rgb`, `draw_sorted_bands_rgba`, et
  `draw_halftone_bands`.

### Modifié

- **Documentation API** : enrichissement des docs de module avec un tableau de
  comparaison d'algorithmes et des exemples d'usage pour Voronoi et Halftone.
- **CONTRIBUTING.md** : expansion avec un workflow de développement détaillé,
  des directives pour ajouter des algorithmes/presets/ traductions, et des
  instructions de test.

## [0.2.0] - 2026-10-24

### Ajouté

- **Vignettes de presets** : les neuf presets intégrés sont maintenant choisis
  sur leur rendu et non sur leur nom. Chaque vignette est produite avec les
  réglages du preset lui-même, par `cargo run --example preset_thumbnails`, sur
  une image d'exemple — un portrait, seul exemple du dépôt où l'on voit ce
  qu'un preset fait d'un sujet reconnaissable. egui les affiche en grille de trois
  colonnes, GTK dans un `GtkFlowBox` ; la vignette courante est encadrée. Sans
  le dossier `assets/presets/`, les deux interfaces retombent sur une liste de
  noms. (`examples/preset_thumbnails.rs`, `src/frontend.rs`,
  `tests/preset_thumbs.rs`)
- **Images récentes dans egui** : l'état d'accueil propose les dernières images
  ouvertes, conservées dans le fichier de préférences. GTK lit la même
  information dans `GtkRecentManager`. (`src/gui/prefs.rs`, `src/gui/ui.rs`)
- **Sections repliables dans egui** : le panneau de réglages était une colonne
  de trente curseurs à parcourir en entier pour trouver une option. Quatre
  sections (`Algorithme`, `Forme des points`, `Fond et rendu`, `Calcul`) se
  replient, et l'état de repli est mémorisé d'un lancement à l'autre.
  (`src/gui/ui.rs`)
- **Palette de commandes** (`Ctrl+K`) dans egui : vingt actions avec leur
  raccourci affiché, commandes indisponibles grisées mais visibles. L'interface
  n'avait ni menu ni fenêtre de raccourcis — ses dix-sept raccourcis n'étaient
  découvrables qu'au survol, et la carte de densité comme le plein écran
  étaient inatteignables. (`src/gui/palette.rs`)
- **Notifications dans egui** : erreurs et confirmations passent au-dessus de
  l'aperçu (3 s, 8 s pour une erreur). Une erreur de calcul était invisible
  pendant le calcul même, la ligne d'état étant remplacée par la progression.
  (`src/gui/notify.rs`)
- **Images récentes dans GTK** via `GtkRecentManager`, la liste du bureau, sous
  les boutons de l'état d'accueil. (`src/gtk/recent.rs`)
- **Ouverture par la ligne de commande** : `pointimg-gtk photo.jpg` et
  `pointimg-gui photo.jpg`, ainsi qu'un dossier qui active la navigation. GTK
  passe par `HANDLES_OPEN`, donc aussi par l'activation du gestionnaire de
  fichiers. (`src/gtk/main.rs`, `src/gui/main.rs`)
- **Entrées de bureau** (`%F`, donc l'ouverture depuis le gestionnaire de
  fichiers) dans `packaging/`, avec le jeu d'icônes `hicolor`. (`packaging/`)
- **Logo** : trois points primaires cyan, magenta et jaune de tailles
  décroissantes. Le SVG est la source, `packaging/icons/regenerate.sh` en
  dérive toutes les tailles ; le PNG 256 px est embarqué dans le binaire egui,
  qui n'a pas de thème d'icônes. (`assets/logo/`)
- **Tests de plages** : chaque interface déclare ses bornes et vérifie les deux
  extrémités de chaque curseur contre `validate_params`, plus la valeur
  juste au-delà. (`src/gui/ranges.rs`, `src/gtk/ranges.rs`)

- **Chemin sans aperçus pour la CLI** (`filter::apply_with_iteration_counts`) :
  la CLI rendait une image complète à chaque itération de Lloyd, image que son
  callback jetait. Elle n'annonce plus que la progression. **1,21× mesuré** sur
  un aperçu 1000×800 / 10 itérations / 4000 points, sortie identique au bit.
  (`src/filter/mod.rs`, `tests/no_preview_path.rs`)
- **Logique partagée extraite** dans `frontend`, sans toucher aux widgets :
  `random_seed` (la graine tirée par « Varier la graine »), `derived_export_name`
  (cinq copies), `matching_preset_index` (quatre copies), `collect_folder_images`
  et `FolderError`, `downsample`, les bornes et le pas de zoom, et un module
  `msg` de treize messages. Ces éléments étaient écrits une fois par interface,
  chacune pouvant diverger en silence. (`src/frontend.rs`)
- **Damier de transparence défini une seule fois** : la formule du composite
  était écrite trois fois — egui, l'aperçu GTK, la comparaison GTK — avec les
  mêmes constantes et un ordre d'octets différent (Color32 / RGBA / BGRX).
  `frontend::checker_shade` et `composite_on_checker` fixent la couleur ; chaque
  interface garde son emballage. (`src/frontend.rs`)

- **Internationalisation des interfaces** : toutes les chaînes utilisateur
  (CLI, egui, GTK) passent par GNU gettext. Catalogue anglais embarqué dans
  le binaire (extrait dans un répertoire temporaire au lancement), sélecteur
  de langue dans les deux interfaces, valeur par défaut = langue du système,
  persistance. 429 entrées dans `locales/en/LC_MESSAGES/pointimg.po`, compilées
  avec `msgfmt`. (`src/frontend.rs`, `locales/`, `src/gui/prefs.rs`,
  `src/gtk/prefs.rs`)
- **Commentaires et messages de commit en anglais** : tous les commentaires du
  code Rust sont traduits en anglais, et les 26 messages de commit narratifs
  sont réécrits à l'impersonnel (aucune première personne, pas de récit de
  découverte). Les chaînes affichées à l'écran restent en français.
- **Neutralisation des commentaires** : les commentaires décrivaient l'historique
  des versions (« une version antérieure… », « l'ancien `fold/reduce`… ») plutôt
  que l'état courant du code ; réécrits pour énoncer ce que fait le code et la
  contrainte qu'il respecte.

### Modifié

- **Champ et curseur fusionnés dans egui** : six réglages (sensibilité variance,
  boost, colonnes, nombre de points, itérations, fréquence de trame)
  occupaient chacun deux lignes — un champ de saisie, puis un curseur sans
  libellé. `egui::Slider` affiche sa valeur *dans* le rail et la garde
  saisissable : une ligne par réglage, et le curseur orphelin disparaît. La
  disposition `[libellé] [rail] [valeur]` est celle des champs de saisie, donc
  le panneau n'affiche plus deux conventions côte à côte.
- **Barre d'état GTK** : la liste des formats d'export est désormais élipsée au
  lieu d'être coupée net dans une fenêtre étroite.
- **« Mémoire estimée : 695 Mo » (GTK)** devient « Pleine résolution : ~695 Mo ».
  Le chiffre seul alarmait sans dire ce qu'il annonce — ce n'est pas la mémoire
  déjà employée, c'est celle que demandera la passe finale.
- **Panneau de réglages redimensionnable (GTK)** : `adw::OverlaySplitView` au
  lieu de `gtk::Paned`, avec `set_propagate_natural_width(false)` sur le
  `ScrolledWindow`. Le `Paned` imposait la largeur naturelle de sa rangée la
  plus large — 540 px — et ne pouvait pas se rétrécir : en fenêtre 820 px,
  l'aperçu ne gardait que 280 px. Un `AdwBreakpoint` à 900 px replie désormais
  le panneau au-dessus de l'aperçu, avec un bouton pour le rouvrir.
  (`src/gtk/controls.rs`, `src/gtk/ui.rs`)
- **Menu principal sous un bouton hamburger (GTK)** : il était accroché au bouton
  « Exporter », alors qu'il ne contenait presque rien d'exportiel — ouvrir un
  dossier, changer d'image, consulter les raccourcis n'avaient aucun autre
  accès. Le bouton Exporter ne garde plus que les exports. (`src/gtk/wire.rs`)
- **« Dossier… » quitte le groupe des presets (GTK)** : il s'agissait d'ouvrir
  un dossier d'images, mais placé entre « Charger un preset » et « Sauver le
  preset », il se lisait comme un dossier de presets. Il est passé dans
  l'en-tête. (`src/gtk/controls.rs`)
- **Réglages conditionnels masqués (GTK)** : « Couleurs de la palette »,
  « Dithering » et « Graine » étaient visibles et insensibles hors de leur
  interrupteur ; egui les masquait déjà. (`src/gtk/sections.rs`)
- **Sous-titres des rangées de curseur retirés (GTK)** : ils affichaient
  « curseur » sous un curseur, et « repère = autre borne » — des notes de
  développement. L'échelle est passée dans l'infobulle.
  (`src/gtk/controls.rs`)
- **Courbes de curseur alignées** : `Itérations` est linéaire partout (le
  logarithmique gaspillait 80 % de la course entre 1 et 10) ; le boost des
  zones uniformes est logarithmique partout (c'est un multiplicateur).
- **Poignée de comparaison contrastée (egui)** : disque blanc et contour gris
  foncé étaient invisibles sur un rendu Voronoï à fond blanc. Halo sombre sous
  un trait clair, comme dans l'interface GTK.
- **Badge « obsolète » sur fond opaque (egui)** : le texte blanc nu était
  illisible sur un ciel clair, et les deux interfaces divergeaient sur ce point.
- **Barre de progression lisible (egui)** : le spinner traversait la barre, dont
  la couleur par défaut disparaissait sur le fond sombre.
- **`Maj+Tab` pour l'aperçu précédent (egui)** : seul `Tab` cyclait, alors que
  la fenêtre de raccourcis GTK annonçait les deux sens. L'action
  « Aperçu précédent » a aussi été ajoutée au menu GTK, et les deux fronts
  sont couverts par un test vérifiant que le cycle boucle dans les deux sens.
- **Liste de formats en français** : « Density map » devient « Carte de
  densité » dans les deux interfaces.
- **Documentation** : `ARCHITECTURE.md` décrit le point de rupture, la palette,
  les notifications, les images récentes et l'ouverture par la ligne de
  commande ; une sous-section explique ce que les deux interfaces ne
  partagent pas, et pourquoi aucune description partagée des réglages n'existe.

- **La poignée basse du rayon de trame pouvait aller jusqu'à 10** : les deux
  interfaces partageaient une seule plage pour les deux poignées du curseur à
  deux bornes, alors que `validate_params` plafonne `halftone_min_radius_ratio`
  à 1,0 quand `halftone_max_dot_ratio` monte à 10. Traîner la poignette au-delà
  de 1 donnait une erreur sèche du worker, sans cause visible. Chaque poignée a
  désormais sa plage (`Bounds` côté egui, borne basse à 1,0 côté GTK) — et le
  test qui manquait est ajouté : l'ancien n'exerçait que la borne basse de la
  borne basse et la borne haute de la borne haute, jamais le sommet de la
  première. (`src/gui/sliders.rs`, `src/gtk/controls.rs`, `src/*/ranges.rs`)
- **Le glisser-déposer GTK ne chargeait que le premier fichier** : le
  `return true` était à l'intérieur de la boucle sur `list.files()`. Déposer un
  dossier et une image ne chargeait que le dossier. (`src/gtk/wire.rs`)
- **`Ctrl+K` et `Espace` mal gardés** : le commentaire annonçait une garde
  `wants_text` que le code ne faisait pas, là où ses huit voisins l'avaient.
  Taper `Ctrl+K` dans un champ de saisie ouvrait la palette en pleine frappe.
  Même trou sur `Espace` côté GTK. (`src/gui/ui.rs`, `src/gtk/wire.rs`)
- **Le GIF divergeait entre la CLI et les interfaces** : `main.rs` tenait sa
  propre liste d'extensions, en avance d'une entrée (`gif`) sur
  `IMAGE_EXTENSIONS`. Un dossier listait donc des fichiers que les interfaces
  refusaient. Les deux viennent de la même constante. (`src/frontend.rs`,
  `src/main.rs`)
- **L'export rapide GTK écrasait sans prévenir** : `quick_export` écrivait
  `{stem}-pointimg.png` à côté de la source sans confirmation, là où egui
  demandait. `src/gtk/confirm.rs` ajoute la demande sur les seuls chemins sans
  dialogue (les autres sont déjà couverts par le portail).
- **Une régression introduite puis retirée au passage** : en coupant les aperçus
  de la CLI, plus aucune itération n'était annoncée — « Iteration n/10 »
  disparaissait. Le contrat interne est maintenant `Option<&RgbImage>`, `None`
  signifiant « pas d'aperçu », et un test verrouille les 7 annonces.
  (`src/filter/mod.rs`)
- **Le test de reproductibilité ne prouvait rien** : il compare des points sur
  un damier, où la densité est nulle partout — les graines ne bougent donc
  jamais, et l'égalité est garantie par construction. (Constat, non corrigé :
  voir « ce qui reste ».)

- **`validate_params` éclaté en sept contrôles nommés**, et les tests qui
  manquaient : chaque contrôle doit nommer le champ qu'il refuse, et la borne
  juste acceptée est vérifiée aussi. L'ordre des vérifications et les messages
  sont inchangés. (`src/filter/params.rs`, `tests/pipeline.rs`)
- **Déduplications restantes** : trois écritures atomiques en une (les copies
  divergeaient déjà sur le type d'erreur et le traitement de l'échec), trois
  blocs « rapport ou échec » en un, deux copies de la paire de rayons GTK en une
  avec sa danse d'emprunts, et l'infobulle des tailles d'export écrite une seule
  fois. (`src/frontend.rs`, `src/gtk/files.rs`, `src/gtk/wire.rs`, `src/export.rs`)

### Corrigé

- **Navigation dans un dossier qui plantait (GTK)** : `load_image` empruntait
  `state` en lecture puis en écriture dans un même `if let` — le temporaire du
  scrutinee vit jusqu'à la fin du bloc, et le second emprunt levait un
  `RefCell already borrowed`. `←`/`→` dans un dossier ouvrait l'image, puis
  interrompait l'application. (`src/gtk/actions.rs`)
- **Recalcul sans changement de valeur** : les deux interfaces ne relancent plus
  un calcul que si les paramètres ont *réellement* changé. GTK réémet
  `value-changed` au retrait du focus d'une `SpinRow`, avec la valeur
  ré-analysée du champ ; egui compare désormais l'ensemble des paramètres avant
  et après le panneau de réglages au lieu de trois champs isolés. Un curseur
  n'est plus ignored… et, à l'inverse, **nombre de points, itérations, colonnes,
  angle de grille, boost, forme des points et palette ne déclenchaient
  aucun calcul** alors que leur valeur changeait. (`src/gui/ui.rs`,
  `src/gtk/wire.rs`)
- **Saisie réécrite à la perte de focus** : egui choisit la précision
  d'affichage d'un `DragValue` selon la distance du pointeur au bord de
  l'écran ; près d'un bord, « Rayon min » s'affichait « 0,000 » puis la saisie
  revenait à 0 (et relançait un calcul). Les décimales affichées sont désormais
  celles de la valeur et de la plage, donc stables. Les entiers s'affichent
  aussi sans décimale parasite (« 800 » et non « 800.0 »).
  (`src/gui/sliders.rs`)
- **Density map recalculée à chaque pixel de glissement** : le calcul de la
  density map part désormais avec le debounce du filtre au lieu d'être lancé à
  chaque variation de la sensibilité. (`src/gui/ui.rs`)
- **Curseur GTK désynchronisé** : un réglage modifié au curseur laissait la
  `SpinRow` jumelle afficher l'ancienne valeur (le curseur GTK n'est pas la
  source de vérité pour `sync_widgets`). (`src/gtk/wire.rs`)
- **Rangées de curseur vides** : masquer un réglage masquait son curseur mais
  laissait sa rangée (vide) visible ; la rangée est désormais mémorisée par le
  curseur. (`src/gtk/sections.rs`)
- **Recalcul sans changement de valeur** : les deux interfaces ne relancent plus
  un calcul que si les paramètres ont *réellement* changé. GTK réémet
  `value-changed` au retrait du focus d'une `SpinRow`, avec la valeur
  ré-analysée du champ ; egui compare désormais l'ensemble des paramètres avant
  et après le panneau de réglages, au lieu de trois champs isolés. À l'inverse,
  **nombre de points, itérations, colonnes, angle de grille, boost, forme des
  points et palette ne déclenchaient aucun calcul** alors que leur valeur
  changeait. (`src/gui/ui.rs`, `src/gtk/wire.rs`)
  `ScrollArea` de la zone image partageaient le même salt par défaut et
  recevaient le même ID persisté — egui affichait une erreur rouge. Chaque
  panneau utilise désormais son label comme `id_salt`. (`src/gui/ui.rs`)
- **`--jobs 0` honoré en batch** : le flag annonçait « 0 = tous les CPUs » mais
  le pool était construit avec `num_threads(max(1))`, soit un seul thread
  (séquentiel déguisé). `num_threads(0)` laisse désormais rayon choisir tous
  les CPUs disponibles. (`src/main.rs`)
- **Clippy `--all-targets`** : `tests/gpu_density.rs` utilisait
  `(v / 2).min(255)`, inutile, ce qui faisait échouer `-D warnings` dès que les
  tests étaient lintés. (`tests/gpu_density.rs`)
- **`--algorithm halftone` sans `--halftone`** : le CLI renvoyait une erreur
  alors que son commentaire et sa documentation annonçaient un défaut `cmyk`.
  Le mode `cmyk` est désormais activé automatiquement. (`src/main.rs`)
- **Compositing alpha arrondi** : `flatten_to_rgb` tronquait (`as u8`) au lieu
  d'arrondir, contrairement au chemin CLI/GUI — léger biais vers le sombre et
  incohérence entre frontends. (`src/filter/util.rs`)
- **Export SVG GUI** : l'extension est maintenant forcée à `.svg` (un fichier
  choisi en `.png` recevait auparavant du contenu SVG). (`src/frontend.rs`)
- **Sauvegardes GTK atomiques** : le frontend GTK4 écrit désormais via un
  fichier temporaire + remplacement atomique, comme egui, et arrondit le
  compositing alpha. (`src/gtk/files.rs`)
- **Halftone AM** : suppression de `height_or_h` (une identité inutile) et du
  calcul de rotation inverse aussitôt jeté ; un commentaire contenait des
  caractères chinois. (`src/filter/halftone.rs`)
- **Estimation mémoire halftone** : `estimate_memory_bytes` ignorait les cartes
  de couverture (jusqu'à ~1 Go en mode dominant), ce qui sous-évaluait fortement
  la mémoire annoncée par la GUI. (`src/filter/util.rs`)
- **Sur-allocation des buffers ICC** : `transform_rgb`/`transform_rgba`
  réservaient `source.len() * 3` / `* 4` éléments `f32` alors que `source.len()`
  est déjà le nombre de composantes — soit 3 à 4 fois la mémoire nécessaire
  (~500 Mo inutiles pour une image RGBA au plafond). (`src/color.rs`)
- **Faux positif « profil converti »** : avec `--input-profile auto` (défaut)
  et aucune profile embarqué, le CLI/GUI annonçaient une conversion
  colorimétrique inexistante. (`src/color.rs`)
- **`importance_sample` dégénéré** : quand `num_points ≥ nombre de pixels`, tous
  les points excédentaires s'écrasaient sur le dernier pixel, dégénérant
  Lloyd/k-means. Ils sont désormais répartis sur tous les pixels.
  (`src/filter/sampling.rs`)
- **Panics gamma + halftone** : trois routes publiques atteignaient
  `unreachable!()` — `apply_dynamic` (gamma + halftone), `apply` (gamma +
  halftone **dominant**, seul le CMJN était routé) et
  `apply_with_progress_cached` (halftone sans gamma). Chacune délègue désormais
  au pipeline halftone dédié. (`src/filter/mod.rs`)
- **Bornes halftone manquantes** : `halftone_min_radius_ratio` et
  `halftone_max_dot_ratio` n'avaient pas de plafond ; un preset ou un flag
  arbitrairement grand (`--halftone-max-dot 1e9`) produisait des dots couvrant
  toute l'image → rendu pathologiquement lent. Bornés à 1.0 et 10.0.
  (`src/filter/params.rs`)
- **Clone inutile de la density map (GUI)** : la density map était clonée
  intégralement avant d'être publiée dans l'`Arc` — jusqu'à ~33 Mo par recalcul.
  L'image est désormais construite avant le déplacement. (`src/gui/compute.rs`)
- **`density_to_image` arrondit** au lieu de tronquer, comme les autres
  conversions u8 du projet. (`src/filter/density.rs`)
- **Crash GTK « RefCell already mutably borrowed »** : le bouton zoom `1:1`
  gardait un `state.borrow_mut()` ouvert pendant `set_value`/`set_active`, dont
  les signaux synchrones rappelaient `state.borrow()` → panic (abort). Le
  borrow est désormais relâché avant de toucher les widgets ; les rafraîchisseurs
  de textures ont été durcis de la même façon. (`src/gtk/wire.rs`,
  `src/gtk/preview.rs`)
- **Density map calculée pour rien en Quadtree** : `apply_with_progress_inner`
  et `compute_dots_inner` construisaient la density map (deux tables `f64`
  pleine résolution, ~128 Mo sur une image de 8 Mpx) alors que le quadtree
  segmente sur ses propres tables intégrales et ne l'utilise jamais. Le calcul
  est désormais sauté pour cet algorithme. Sortie **bit-identique** (SHA-256
  vérifié avant/après), ~4 % de temps et ~128 Mo de pic mémoire en moins.
  (`src/filter/mod.rs`)

### Dithering : quatre algorithmes au lieu d'un

- `FilterParams::dithering` passe de `bool` à un enum `Dithering` : `Off`,
  `FloydSteinberg`, `Riemersma`, `Bayer4`, `Bayer8`. L'interrupteur des deux
  interfaces devient une liste déroulante, le preset « Calques transparents »
  utilise explicitement Floyd-Steinberg.
- **Riemersma** (nouveau) : diffusion de l'erreur à queue longue le long d'une
  ligne, 16 prises, décroissance 0,7. La file est un décalage pur — chaque part
  d'erreur n'est versée qu'une fois, donc la moyenne est conservée. Calibré sur
  un dégradé de 160 px : l'écart moyen entre pixels voisins passe de 127 (prise
  unique, donc « vers » marqués) à 66, pour un motif un peu plus fondu.
- **Bayer 4×4 et 8×8** (nouveaux) : tramage ordonné, sans diffusion d'erreur.
  Chaque pixel arbitre entre ses deux couleurs de palette les plus proches d'après
  le seuil de la matrice, ce qui donne le rendu « pixel art » / trame. La
  matrice est **générée** par la règle récursive de Bayer (1973)
  (`M(2n) = 4·M(n) + [[0, 2], [3, 1]]`) : aucune table n'est recopiée. Avec une
  palette de deux couleurs, le résultat est un bilevel strict.
- **CLI** : `--dithering [<MODE>]` — sans valeur, l'option vaut Floyd-Steinberg
  (les invocations existantes fonctionnent) ; `--dithering bayer4`, `riemersma`,
  `bayer8` ou `off` choisissent explicitement. (`src/filter/dither.rs`,
  `src/main.rs`)
- **Compatibilité des presets** : les fichiers 0.1 écrivent `dithering = true`,
  qui est toujours lu comme Floyd-Steinberg ; l'écriture passe à
  `dithering = "floyd-steinberg"`. (`src/filter/params.rs`)

### Parité : le rendu GTK n'est plus voilé pendant le calcul

- Le panneau résultat était composé à **55 % d'opacité** et le panneau de
  comparaison à 70 %, dès que le rendu affiché n'était plus final — donc pendant
  tout calcul. Sur fond clair, l'image paraissait visiblement terne pendant
  plusieurs secondes. L'interface egui ne module pas l'opacité, alors que les
  deux calculent `result_is_stale()` à l'identique : l'écart de rendu venait de
  là, et rien ne le documentait. Le voile est retiré ; le caractère provisoire du
  rendu reste signalé par le texte de la barre d'état dans les deux interfaces.
  (`src/gtk/preview.rs`)

### Tests de propriétés sur le dithering, et un piège qu'ils révèlent

- Sept tests de propriétés encadrent les quatre algorithmes : conservation de la
  luminance moyenne sur des images à tonalité variée (six images, cinq largeurs de
  palette, quatre algorithmes) et sur des mélanges de couleurs sans gris dans la
  palette ; proportion de pixels clairs d'une trame ordonnée à la granularité de
  sa matrice ; reproductibilité ; aplat d'une couleur de palette inchangé.
- **Une limite est épinglée volontairement** : une source grise ne peut pas être
  reproduite par une palette devoidée de gris. La sélection du plus proche voisin
  se fait en distance RGB, donc elle ignore la luminance — avec {noir, rouge,
  vert, bleu} l'écart atteint 57 à 73. Le test qui l'atteste échouera le jour où la
  limitation sera corrigée, ce qui est le but.
- **Un piège mesuré en mutation**, consigné dans l'architecture : un test « la
  luminance moyenne est conservée » échoue si l'on inverse le signe des poids,
  mais **passe** si l'on supprime leur normalisation, et **passe** aussi si l'on
  supprime toute propagation d'erreur. La conservation de la moyenne ne prouve
  donc ni la calibration, ni même l'existence d'une diffusion : la diffusion est
  une boucle de rétroaction fermée, et la quantification de chaque pixel
  indépendamment conserve déjà la moyenne d'une rampe monotone. Les contrôles sont
  donc répartis : stabilité par le test de moyenne, lissage (présence et gain)
  par `riemersma_tail_smooths_the_pattern`, calibration par
  `les_poids_de_la_queue_soment_a_un`. Règle retenue : aucune propriété de bout en
  bout n'est considérée comme probante sans avoir été confrontée à une mutation.

- **Riemersma : la file enjambe la fin des lignes.** Elle était remise à zéro après
  chaque ligne, ce qui jetait le résidu en attente et laissait une dérive
  mesurée de 1,0 unité de luminance sur une rampe horizontale (0,83 sur un
  dégradé 2D) ; la dérive est maintenant de 0,00. La file est aussi dimensionnée
  sur `taps` et non sur la largeur de l'image : elle était indexée par colonne,
  donc en fin de ligne la queue se repliait sur des positions déjà traitées, et
  une image plus étroite que la file perdait des parts. Le balayage devient
  **serpentin**, pour que la part d'erreur qui traverse la fin de ligne arrive sur
  le pixel juste en dessous et non au début de la ligne suivante.

### Taille de l'export, mesurée pour de vrai

- La barre d'état affiche désormais `Export : PNG 1.4 Mo · WebP — · JPEG 792 Ko ·
  TIFF 32.0 Mo · BMP 24.0 Mo`, et l'infobulle du bouton d'export rappelle le gain
  par rapport à la source (`source 3.8 Mo · PNG −63 %`). Le bénéfice central de
  `pointimg` — la même image, beaucoup plus légère — était invisible jusqu'au
  premier enregistrement.
- **Les chiffres sont exacts, pas estimés** : l'image est encodée pour de vrai,
  dans le même chemin de code que l'export (`frontend::encode_rgba_image`,
  désormais utilisé aussi bien par la sauvegarde que par la mesure), en parallèle
  avec rayon. Une mesure est faite sur le résultat *définitif* uniquement,
  invalidée dès que l'utilisateur recommence à régler, et publiée hors du thread
  de rendu. (`src/export.rs`, `src/frontend.rs`, `src/gui/exports.rs`,
  `src/gtk/exports.rs`)
- **WebP non mesuré au-delà de 4 Mpx** : l'export WebP est *sans perte*
  (c'est ce que produit `image`), dont l'encodage prend alors plusieurs
  secondes. L'interface affiche « — » plutôt qu'un chiffre inventé.
- `frontend::save_rgba_image` n'écrit plus l'image deux fois (encodage puis
  écriture) : l'encodage se fait une fois en mémoire, puis le remplacement
  atomique du fichier.

### Ajouté

- **`filter::estimate_memory_bytes_for(w, h, params)`** : estimation tenant
  compte des cartes de couverture halftone (4 o/px en CMYK, `n` en dominant).
  Utilisée par le CLI et les deux frontends. (`src/filter/util.rs`)
- **Fuzzing image élargi** : la cible `image` exerce désormais le pipeline
  complet (Grid/Kmeans/Voronoi/Quadtree + export SVG) et le halftone dominant FM
  sur une image réduite à 64 px. (`fuzz/fuzz_targets/image.rs`)
- **Tests color management** : la transformation ICC par chunks est comparée
  bit-à-bit à un passage unique (RGB et RGBA) ; test de répartition
  d'`importance_sample` ; test d'arrondi du compositing alpha.
  (`src/color.rs`, `src/filter/sampling.rs`, `src/filter/util.rs`)
- **Tests anti-panic halftone** : `apply_dynamic` gamma+CMJN, `apply` gamma+dominant
  et `apply_with_progress_cached` halftone ; bornes des rayons halftone.
  (`tests/halftone.rs`, `src/filter/mod.rs`)
- **Tests des mappings GTK** : aller-retour `algorithm_index`/`view_index` et
  `shape_index` (fonctions pures jusqu'ici non testées). (`src/gtk/sections.rs`)

- **Module `pointimg::frontend`** : helpers partagés entre les frontends egui et
  GTK4 (formatage, normalisation d'extension, écritures atomiques, export RGBA,
  presets). Supprime les duplications `format_duration`/`format_memory`,
  `with_extension`, `flatten_rgba`, `rgb_to_rgba_opaque`. (`src/frontend.rs`)
- **Tests CLI** : `parse_bg_color`, `parse_halftone`, `parse_screening`,
  `parse_preview_size`, `resolve_output_path` (substitutions et `--svg`) et
  défaut halftone. (`src/main.rs`)
- **Tests de non-régression palette** : la quantification dédupliquée est
  comparée bit-à-bit à l'ancienne implémentation de référence. (`src/filter/render.rs`)
- **Tests du module frontend** : formatage, extensions forcées, compositing,
  round-trip de preset. (`src/frontend.rs`)

- **Interface GTK4 / libadwaita** : nouveau binaire `pointimg-gtk`, derrière la
  feature optionnelle `gtk` (GTK 4.10+, libadwaita 1.4+). Parité fonctionnelle
  avec la GUI egui (5 algorithmes, formes, palette/dithering, fond et
  transparence, gamma, halftone CMYK/dominant AM/FM, density map, zoom/Fit/1:1,
  presets, undo/redo, export PNG/JPEG/WebP/BMP/TIFF/SVG, glisser-déposer,
  raccourcis `Ctrl+O/S/Z/Y` et `Espace`, aperçu côte à côte). Les calculs
  tournent dans un thread dédié avec preview progressive, debounce et
  annulation ; les textures GDK sont rafraîchies sur le thread principal via un
  canal asynchrone. (`src/gtk/*`)
- **CI GTK4** : job dédié installant `libgtk-4-dev` et `libadwaita-1-dev`, avec
  `clippy -- -D warnings` et build release du binaire `pointimg-gtk`.
- **Profils colorimétriques ICC** : détection automatique des profils embarqués,
  conversion d'entrée vers sRGB avec `moxcms`, support de `--input-profile`
  (`auto`, `srgb`, `display-p3` ou fichier `.icc`) et de `--output-profile`
  avec embedding ICC dans les sorties PNG/JPEG/WebP/TIFF.
- **Downscale préventif** : les images dépassant 8 millions de pixels ou 65 535
  pixels par côté sont réduites automatiquement en conservant leur ratio, avant
  les transformations colorimétriques coûteuses. La GUI affiche l'avertissement
  et une estimation de la mémoire de travail ; le CLI journalise ces informations.
- **Halftone CMYK haute précision** : le chemin `--gamma` utilise des couvertures
  `f32` après linéarisation pour le halftone CMJN, sans imposer un pipeline `f32`
  plus coûteux aux algorithmes pointillistes classiques.
- **Historique GUI explicite** : Undo/Redo affiche désormais les actions
  enregistrées (algorithme, nombre de points, palette, fond, gamma, etc.).
- **Contrôle couplé des rayons** : les curseurs Min/Max de la GUI sont regroupés
  et se bornent mutuellement afin d'empêcher `min_radius > max_radius`.
- **Smoke fuzzing CI** : les cibles image et preset sont compilées et exécutées
  avec 100 runs à chaque vérification CI ; elles ont également été exécutées
  localement avec nightly.
- **Audit planifié** : un workflow hebdomadaire `cargo audit` a été ajouté.
- **Presets versionnés** : les presets générés utilisent `preset_version = 1`
  et une table `[params]`. Les anciens presets TOML plats restent lisibles et
  les versions futures inconnues sont refusées explicitement.
- **Protection des workers GUI** : les calculs et density maps sont associés à
  une génération. Un worker annulé ou obsolète ne peut plus publier un résultat,
  une erreur ou une density map à la place d'un calcul plus récent.
- **Benchmarks de performance** : mesures Criterion ajoutées pour le halftone
  CMYK/AM et le chemin RGBA avec palette+dithering, avec débit exprimé en pixels.
- **Fuzzing image renforcé** : la cible fuzz utilise l'API `image::Limits`
  compatible avec les versions actuelles de la crate.
- **Anti-aliasing 4×4 supersampling** des dots (`coverage_aa` + `blend_coverage`).
  Les bords de points ne sont plus crénelés. (`src/filter/render.rs`)
- **Validation complète** des paramètres : `cols > 0`, `palette_size >= 2`,
  `variance_sensitivity ∈ [0,1]`, `max_boost >= 1.0`, bornes
  dimensions/pixels. (`src/filter/params.rs::validate_params`)
- **MSRV déclarée** : Rust 1.95 (`rust-version` dans `Cargo.toml`).
- **Découpage modulaire** de `src/filter.rs` (2072 lignes) en 10 fichiers :
  `params`, `density`, `render`, `svg`, `seedgrid`, `sampling`, `util`,
  `algorithms/{grid,kmeans,voronoi,quadtree}`, `dither`, `gamma`, `halftone`.
- **Tests d'intégration** (`tests/{pipeline,svg,reproducibility,palette,halftone}.rs`)
  et benches Criterion (`benches/filter.rs`).
- **CI GitHub Actions** réécrite : cache `Swatinem/rust-cache`, matrix
  Ubuntu/macOS/Windows, job `msrv` (1.95 + stable), job `audit`, job `docs`
  (`--cfg docsrs`), job `build` release.
- **Fond transparent** (`--bg transparent`) avec sortie RGBA via `apply_rgba`.
  Le rendu SVG omet le `<rect>` de fond en mode transparent. La prévisualisation
  GUI composite sur damier (effet Photoshop).
- **Correction gamma** (`--gamma`) : moyennes en espace linéaire
  (sRGB→linear→moyenne→sRGB) via LUT 256-entrées.
- **Niveaux de verbosité CLI** : `-v` (info), `-vv` (debug), `-q` (warnings only).
  `RUST_LOG` prioritaire via `parse_default_env`.
- **Presets TOML** : `--preset FILE` / `--save-preset FILE`.
  `FilterParams::to_toml_string` / `from_toml_str` (derives `Serialize`/`Deserialize`).
- **Dithering Floyd-Steinberg** (`--dithering`) sur palette quantifiée
  (`src/filter/dither.rs`).
- **Dossier d'exemples** `assets/examples/` avec `result.png`.
- **Badges README** : MSRV 1.95 + exemples + docs des nouveaux flags (EN/FR).

### Interface graphique — refonte des deux front-ends

Décisions communes à `pointimg-gui` (egui) et `pointimg-gtk` (GTK4/libadwaita),
appliquées après une inspection des deux interfaces en conditions réelles
(fenêtre vide, image chargée, redimensionnement, molette, 1:1).

**Ajouté**

- **Comparaison avant/après par balayage** : nouveau mode par défaut dans les
  deux interfaces ; un curseur sépare la source du résultat dans la même zone
  (double-clic pour le recentrer, glissement pour le déplacer). GTK : rendu
  cairo avec clipping de part et d'autre du curseur ; egui : deux `clip_rect`.
  (`src/gtk/compare.rs`, `src/gui/ui.rs`)
- **Aperçu rapide avec finalisation automatique** : les réglages sont calculés
  sur une image à 50 % ou 25 % (au choix), puis une passe en pleine résolution
  est déclenchée après ~900 ms d'inactivité. Le rendu affiché est signalé
  « obsolète » (opacité réduite + badge) et l'export reste désactivé tant qu'il
  ne l'est pas. Le mode choisi par l'utilisateur n'est plus écrasé par la
  finalisation. (`src/gtk/actions.rs`, `src/gui/compute.rs`)
- **Presets intégrés** : `filter::builtin_presets()` expose neuf points de
  départ validés (pointillisme classique, stippling fin, aplats graphiques,
  rosette CMJN, trame FM, moiré, mosaïque, pastilles, calques transparents),
  proposés dans une liste déroulante par les deux interfaces. Chaque preset est
  testé (`validate_params` + aller-retour TOML). (`src/filter/presets.rs`)
- **Réglages en saisie directe, avec les plages réelles du moteur** :
  `adw::SpinRow` côté GTK (au lieu de curseurs nus) et `DragValue` côté egui.
  Les bornes suivent `validate_params` : 100 000 points, 8 192 colonnes, 100
  itérations, 256 couleurs de palette, 32 canaux halftone, rayon max 1.0 — des
  valeurs auparavant inaccessibles à la souris.
- **Navigation dans un dossier** : « Ouvrir un dossier » puis `←`/`→` pour
  passer d'une image à l'autre ; le titre de la fenêtre affiche la position.
- **Export rapide et presse-papiers** : `Ctrl+E` écrit `<nom>-pointimg.png` à
  côté de la source sans dialogue, `Ctrl+C` copie l'image, et un menu GTK
  regroupe ces actions ainsi que l'export SVG rapide.
- **Bouton « Varier »** : tire une nouvelle graine aléatoire et relance le
  calcul, pour explorer une variante en un clic.
- **Réinitialisation par section** : un bouton dans l'en-tête de chaque groupe
  du panneau GTK rétablit uniquement les réglages de cette section (les autres
  sont conservés) ; l'opération reste annulable.
- **État d'accueil** : au lieu d'un écran vide, les deux interfaces proposent
  « Ouvrir une image », « Ouvrir un dossier » et « Utiliser un exemple » (si
  `assets/examples/` est présent à côté du binaire).
- **Notifications** : les erreurs et les actions (enregistrement, copie) passent
  par des toasts (`adw::Toast`) ou la barre d'état, au lieu de voler la ligne de
  statut qui décrit l'état courant.
- **Titre de fenêtre et barre d'état nommants le fichier** : nom du fichier,
  dimensions et mégapixels, état du calcul, position dans le dossier.
- **Fenêtre de raccourcis** GTK (`Ctrl+?`) et anneau de raccourcis complet
  (`+`/`-`/`0`/`1` zoom, `Tab` vue suivante, `Ctrl+molette`, `F11`,
  `Ctrl+Shift+O`, `Ctrl+E`, `Ctrl+C`, `Ctrl+R`, `Ctrl+P`, `Échap`).
- **Bordure de sécurité autour de la density map** : `State.density_scale`
  mémorise l'échelle du cache ; sans cela, la passe pleine résolution
  réutilisait une density map calculée en ½ et échouait (« density map
  invalide : 2 095 686 valeurs, 8 382 744 attendues »).

**Corrigé**

- **La molette sur le panneau des réglages GTK ne faisait pas défiler le
  panneau** : elle changeait la valeur du réglage situé sous le curseur et
  relançait un calcul à chaque cran (mesuré : « Boost zones uniformes » 2,5 →
  1,0, puis « Sensibilité variance » et « Rayon min » modifiés au passage).
  Un `EventControllerScroll` en phase *capture* redirige maintenant la molette
  vers le `ScrolledWindow` parent ; `Ctrl`/`Shift`/`Alt` ajustent le réglage.
  (`src/gtk/controls.rs`)
- **Les actions importantes étaient sous la ligne de flottaison** : « Annuler »,
  « Export » et la progression étaient dans un panneau de ~1 100 px de haut
  pour 800 px de fenêtre. Elles sont passées dans l'en-tête, avec la progression
  et le bouton d'annulation visibles pendant un long calcul.
- **Le curseur de zoom restait actif en mode « Ajuster »** sans effet et
  affichait une valeur fictive ; il est désormais insensible et le pourcentage
  réellement appliqué est affiché. (`src/gtk/preview.rs`)
- **Passage de « Ajuster » à 1:1** : saut vers le coin haut-gauche ; le centre
  du viewport est désormais conservé.
- **Les vues n'étaient pas synchronisées** : faire défiler « Source » ne
  déplaçait pas « Résultat », rendant la comparaison impossible ; les
  adjustments sont désormais miroités.
- **Double affichage du temps de calcul** dans la barre d'état (« Dernier
  calcul : 671ms » et « Terminé en 671ms. ») ; le message d'état n'est plus
  redondant.
- **L'estimation mémoire était anxiogène et peu parlante** : elle affichait
  « 174 Mo » pour une image de 1,5 Mpx (le plancher de 64 Mio de
  l'estimateur domine). Elle est signalée par un avertissement au-delà de
  1,5 Go, et l'image courante est décrite par ses dimensions.
- **Libellés incohérents** : « Undo »/« Redo » en anglais dans une interface
  française, boutons d'annulation toujours actifs au lieu d'être désactivés,
  « Sensibilité variance » sans indication d'unité.
- **Sections repliées** : « Forme des points » et « Fond et rendu » étaient
  repliées par défaut alors que la forme est le paramètre le plus identitaire
  d'un pointillisme ; toutes les sections sont désormais visibles (chacune tient
  sur une ligne).
- **Redimensionnement d'une `SpinRow` hors de sa plage** : les curseurs min/max
  se désynchronisaient (le rayon max restait à l'ancienne valeur) ; la ligne
  contrainte est réalignée, sans réécrire tous les widgets à chaque cran.
- **Panneau de gauche déborduant sous la barre d'état** côté egui : l'ordre
  d'allocation des panneaux (`haut`, `bas`, puis `gauche`) est corrigé et le
  panneau de réglages est déroulable.
- **Vue comparaison egui affichée à 2 %** : le zoom était déduit d'une hauteur
  calculée une ligne trop tôt ; il est maintenant mesuré sur l'espace réellement
  disponible.
- **Couleurs fausse dans la comparaison egui** : la teinte des deux couches
  était verdâtre (teinte sentinelle au lieu de blanc) ; les images sont
  désormais peintes sans teinte.

**Modifié**

- Le panneau GTK est une `adw::PreferencesPage` : une ligne par réglage
  (`adw::SpinRow`), groupes `adw::PreferencesGroup`, titre et description par
  groupe, `adw::SwitchRow` pour les bascules, `adw::ComboRow` pour les listes.
  Le socle reste libadwaita 1.4 (les widgets 1.6+ — `AdwButtonRow`,
  `AdwMenuButton`, `AdwSpinner` — sont remplacés par leurs équivalents GTK).
- egui : style global appliqué une fois (plus d'air, texte à 13 pt), panneaux
  encadrés, légendes de panneaux, et plus aucun pictogramme Unicode (les
  emojis s'affichaient en « tofu » selon les polices installées).
- egui : `eframe::App::style` n'existe plus en 0.36, le style est donc appliqué
  via `Context::all_styles_mut` au premier rendu ; l'API `Panel::left/top/bottom`
  remplace `SidePanel`/`TopBottomPanel`.

### Curseurs de réglage (les deux interfaces)

- **Saisie + curseur** : les réglages à course large sont doublés d'un curseur
  sous leur champ de saisie. La molette d'un `SpinButton` a un pas fixe (0,1),
  ce qui rend les quatre décimales du rayon min pénibles à atteindre ; le
  curseur se règle à la souris, la saisie chiffrée reste l'outil de la valeur
  exacte. Curseurs ajoutés à la sensibilité, au boost, au nombre de points, aux
  itérations, aux colonnes, à la fréquence de trame, et à la paire min/max des
  rayons (points et halftone).
- **Échelle adaptée à la plage** : logarithmique sur le nombre de points
  (10 → 100 000), les colonnes (2 → 8 192), la fréquence de trame et les rayons
  (0,0005 → 1) ; racine sur la plage du halftone (0 → 10), où le logarithme est
  indéfini et où le linéaire confinerait les valeurs utiles dans le premier
  dixième du rail. La courbe est partagée par les deux interfaces
  (`pointimg::frontend::Curve`) et le curseur arrondit à la précision du champ
  voisin, pour ne pas laisser « 0,25317937 » dans les réglages.
- **Curseur à deux poignées (egui)** : egui n'a pas d'équivalent du curseur à
  deux poignées, le widget est donc dessiné à la main — rail coupé en deux zones
  de saisie disjointes, les bornes ne pouvant pas se croiser. Le segment entre
  les poignées porte la couleur d'accent, la largeur de la plage se lit d'un
  coup d'œil.
- **Paire min/max (GTK)** : GTK n'a pas plus de curseur à deux poignées que
  libadwaita (`AdwSliderRow` n'existe qu'à partir de 1.6). Les deux curseurs
  sont donc empilés, étiquetés « min » et « max », chacun marquant la position de
  l'autre borne ; la contrainte `min ≤ max` reste appliquée, comme sur les
  champs de saisie.
- **Erreur de curseur** : la sensibilité était en échelle logarithmique sur une
  plage commençant à 0 (position indéfinie, poignée collée au maximum) ; elle
  est linéaire.

### Interface graphique (egui) — confort et répartition de l'espace
- **Côte-à-côte rogné** : dans une mise en page horizontale, `available_width()`
  vaut la largeur restante *pour chaque enfant* ; le premier panneau prenait
  toute la place et le second était expulsé hors de la fenêtre (les deux
  images s'affichaient minuscules dans un coin). La place est maintenant
  imposée par l'appelant, et le séparateur est déduit de la largeur disponible
  au lieu d'être compté en double.
- **Empilement automatique** : sous 640 px de largeur centrale, le
  côte-à-côte devient un empilement vertical (deux images de ~300 px de large
  côte à côte sont illisibles).
- **Échelle d'interface** : un réglage « Interface » (85 – 160 %) qui agrandit
  ou réduit d'un coup les textes, les espacements, la hauteur des widgets, la
  largeur des curseurs et les arrondis. Le nouveau style de base est
  confortable (corps 14 pt, interlignes plus généreux, angles arrondis) au
  lieu du rendu par défaut très serré.
- **Thème clair / sombre** commutable depuis le même emplacement (« Auto »
  suit la préférence du système).
- **Préférences d'interface mémorisées** : l'échelle et le thème sont
  enregistrés dès qu'on les change (fichier `ui-prefs.ron` dans le répertoire
  de données de l'application, écrit via l'écriture atomique du projet) et
  relus au lancement. L'`app.ron` d'eframe complète l'ensemble en restaurant
  la taille de la fenêtre et la largeur des panneaux. (`src/gui/prefs.rs`)
- **Barres qui se replient** : l'en-tête d'actions et la rangée
  « Affichage » passent en `horizontal_wrapped`, donc à 160 % ou dans une
  fenêtre étroite les boutons passent à la ligne au lieu d'être coupés.
- La ligne « Interface » est compacte et repliable : elle élargissait le
  panneau de réglages de 415 px et volait de la place à l'aperçu.

### Outillage / CI

- **Clippy couvre tous les targets** : la CI lint désormais tests, benches et
  exemples via `--all-targets`, ce qui aurait détecté le lint de
  `tests/gpu_density.rs`.
- **Couverture CLI-only** : les jobs clippy et test exécutent aussi
  `--no-default-features --all-targets`, et le job GTK lance la suite de tests
  avec `--features gtk`. Le build sans dépendances GUI est ainsi protégé.
  (`.github/workflows/ci.yml`)
- **`rust-toolchain.toml`** : canal `stable` avec `rustfmt` et `clippy`
  déclarés, pour un environnement local reproductible (les jobs MSRV
  épinglent toujours `+1.97`).
- **Release GTK4** : le binaire `pointimg-gtk` est construit et publié
  (`libgtk-4-dev`/`libadwaita-1-dev`) aux côtés des autres artefacts. Le job de
  la GUI egui (`pointimg-gui`) n'installe plus `libgtk-3-dev`/`libspeechd-dev`,
  inutiles : `rfd` 0.17 passe par le portail XDG, et le front GTK4 est un
  binaire distinct.
- **Audit** : l'alerte de maintenance `RUSTSEC-2024-0436` (`paste`, tiré par
  l'encodeur AVIF optionnel) est documentée dans `audit.toml`.
- **Corpus de fuzzing** versionné (`fuzz/corpus/`) comme graines de régression.
- **Release reproductible** : tous les builds de `release.yml` utilisent
  `--locked`, et `softprops/action-gh-release` passe en `v2`.
  (`.github/workflows/release.yml`)
- **Fuzz réparé en CI** : le `rust-toolchain.toml` stable de la racine écrasait
  le nightly installé par le job, donc `cargo fuzz` échouait (`-Z` refusé sur
  stable). Un `fuzz/rust-toolchain.toml` (nightly) et `RUSTUP_TOOLCHAIN=nightly`
  dans le job garantissent le bon toolchain. (`.github/workflows/ci.yml`,
  `fuzz/rust-toolchain.toml`)
- **Graine de fuzzing image réelle** : le corpus `image` ne contenait qu'un
  fichier de 4 octets (jamais décodé) ; une petite image PNG valide
  (`fuzz/corpus/image/seed-image-12x12`) fait passer la couverture du target de
  331 à 10 501 branches. (`fuzz/corpus/image/`)
- **Runners Linux de la release passés à Ubuntu 24.04** : les trois jobs Linux de
  `release.yml` (CLI, GUI egui, GTK4) tournent désormais sur `ubuntu-24.04` au
  lieu de `ubuntu-22.04`, pour pouvoir installer GTK4/libadwaita assez récents
  pour les feature flags `v4_14`/`v1_5`. (`.github/workflows/release.yml`)
- **Builds aarch64 natifs** : la matrice CLI Linux utilise désormais le runner
  `ubuntu-24.04-arm` au lieu de cross-compiler depuis x86_64 avec
  `gcc-aarch64-linux-gnu`. (`.github/workflows/release.yml`)
- **MSRV remonté de 1.95 à 1.97** : `rust-version` dans `Cargo.toml`, la
  matrice `msrv` de la CI, les badges README/ARCHITECTURE et le commentaire du
  rust-toolchain sont mis à jour. (`.github/workflows/ci.yml`, `Cargo.toml`)
- **Feature flags GTK remontés** à `v4_14` (gtk4) et `v1_5` (libadwaita) pour
  correspondre aux bibliothèques système d'Ubuntu 24.04. (`Cargo.toml`)
- **Tests utilisent `assert_matches!`** (stabilisé dans Rust 1.96) au lieu de
  `assert!(matches!(...))`. (`src/main.rs`, `src/gtk/actions.rs`)

### Modifié

- **CI et docs.rs** : la feature `gtk` est exclue de `--all-features` (GTK4 et
  libadwaita ne sont pas disponibles sur tous les runners ni sur docs.rs). Les
  jobs clippy/test/msrv/build/docs utilisent désormais `--features gui,gpu,avif`
  et `[package.metadata.docs.rs]` liste explicitement ces features.
- **Mise à jour des dépendances** : `egui`/`eframe` 0.31 → 0.36 (trait
  `App::ui` et `egui::Panel` unifié), `wgpu` 24 → 30 (API instance/adapter/
  pipeline), `rfd` 0.15 → 0.17, `moxcms` 0.8 → 0.9, `toml` 0.8 → 1,
  `criterion` 0.5 → 0.8 (`black_box` via `std::hint`), plus les mises à jour
  transitives. Adaptations dans `src/gui/{ui,main,convert}.rs`,
  `src/filter/gpu.rs` et `benches/filter.rs`.
- **Accélération K-means (~15× sur bench, résultat bit-à-bit identique)** :
  recherche du centre le plus proche via `SeedGrid::nearest_by` (borne
  inférieure sur la distance spatiale², départage des égalités par index
  comme `min_by`), LUTs de normalisation précalculées, accumulation f64 en
  chunks fixes déterministes (évite la dépendance au work-stealing), arrêt
  précoce au point fixe exact. (`src/filter/algorithms/kmeans.rs`,
  `src/filter/seedgrid.rs`)
- **Accélération Quadtree** (`src/filter/algorithms/quadtree.rs`) :
  tables intégrales u64 (sommes + sommes de carrés RGB) → requêtes de
  somme/variance O(1) au lieu de re-parcourir les pixels du nœud.
- **Rendu par bandes parallèles (rayon)** : `render`/`render_rgba` dessinent
  les dots par bandes horizontales en préservant l'ordre global par rayon
  — résultat pixel-identique, plusieurs fois plus rapide. (`src/filter/render.rs`)
- **`apply()` sans previews gaspillées** : pour Kmeans/Voronoi, le chemin
  non-progressif calcule les dots directement puis rend une seule fois au
  lieu de jeter un rendu complet à chaque itération. (`src/filter/mod.rs`)
- **Estimation mémoire** à jour pour les tables intégrales du quadtree
  (6 u64/canal-pixel). (`src/filter/util.rs::estimate_memory_bytes`)
- **Quantification de palette accélérée** : les couleurs des dots sont
  dédupliquées une seule fois et le centre le plus proche n'est cherché qu'une
  fois par couleur unique (sortie anticipée sur correspondance exacte). Le
  résultat reste bit-à-bit identique (accumulation f64 dans l'ordre d'origine).
  (`src/filter/render.rs`)
- **Halftone dominant : mémoire ÷4** : les cartes de couverture passent de
  `f32` à `u8` (quantification 1/255, visuellement neutre). Le pic passe
  d'environ 1 Go à ~268 Mo pour `n = 32` sur une image au plafond.
  (`src/filter/halftone.rs`)
- **Halftone dominant : k-means dédupliqué** : les couleurs de pixels sont
  dédupliquées une fois ; le centre le plus proche n'est cherché qu'une fois par
  couleur unique (au lieu d'une fois par pixel et par itération), à résultat
  identique. (`src/filter/halftone.rs`)
- **Export SVG accéléré** : écriture directe via `write!` dans un `String`
  pré-dimensionné (plus de `format!` par dot ni de `Vec<String>` + `join` pour
  les polygones), sortie inchangée. (`src/filter/svg.rs`)
- **Dithering Floyd-Steinberg accéléré** : palette pré-convertie en `f32`,
  recherche manuelle du plus proche avec sortie anticipée sur correspondance
  exacte (mêmes résultats). (`src/filter/dither.rs`)
- **Normalisation de la densité en place** : `normalize_variance` transforme son
  `Vec<f32>` au lieu d'en allouer un second pleine résolution (~33 Mo
  économisés sur une image de 8 Mpx). (`src/filter/density.rs`)
- **API publique entièrement documentée** : `#![warn(missing_docs)]` dans la
  lib (donc bloquant via le `-D warnings` de la CI) ; les 24 items publics
  manquants (`Algorithm`, `FilterParams`, `Dot`, constantes de bornes, API
  colorimétrique, density map…) sont désormais documentés. (`src/lib.rs`,
  `src/filter/params.rs`, `src/color.rs`, `src/filter/density.rs`)
- **Métadonnées du paquet** : `license`, `repository`, `homepage`,
  `documentation`, `readme`, `keywords` et `categories` ajoutés (le warning
  « manifest has no license … » de `cargo package` disparaît) ; `.github` et
  `.idea` exclus du paquet. (`Cargo.toml`)
- **Voronoï refactoré** : la boucle de Lloyd pondérée est extraite dans
  `run_lloyd`, partagée entre le chemin progressif et le chemin direct
  (auparavant ~60 lignes dupliquées). (`src/filter/algorithms/voronoi.rs`)
- **Transformation ICC par chunks** : les buffers `f32` intermédiaires sont
  limités à 64 k pixels par appel au lieu de deux buffers pleine image
  (24–32 o/px) ; sortie identique. (`src/color.rs`)
- **Profil de release** : `codegen-units = 1` (meilleure optimisation
  inter-modules) et `strip = true` (binaires sans symboles). (`Cargo.toml`)
- **Benchmarks complétés** : halftone `dominant-6-am` et estimation mémoire
  tenant compte du halftone. (`benches/filter.rs`)
- **`apply_dynamic` simplifié** : aplatit puis délègue à `apply`, ce qui
  supprime la duplication du chemin gamma et le panic associé.
  (`src/filter/mod.rs`)
- **CLI dédupliqué** : `main.rs` réutilise `pointimg::frontend` pour les
  écritures atomiques, l'aplatissement RGBA et la détection d'alpha
  (suppression de ~90 lignes dupliquées). (`src/main.rs`)
- **`Ctrl+S` cohérent** : la boîte de dialogue propose désormais WebP/BMP/TIFF
  comme le bouton d'export, au lieu de PNG/JPEG seulement. (`src/gui/ui.rs`)

### Traitement par lot (`--input` glob/dossier, `--output` pattern)

- Expansion `--input` : fichier unique, glob (`*`/`?`/`[`), dossier (filtre images).
- Pattern `--output` avec substitutions : `{n}` (index 0-padded),
  `{stem}` (nom source sans ext.), `{name}` (nom source complet).
- Continuation du batch sur fichier défectueux (log error + suite).

### Sorties WebP/AVIF

- **WebP** inclus par défaut (extension `.webp`).
- **AVIF** opt-in : `cargo build --features avif` (pull `image/avif` / `ravif`).

### Aperçu rapide (`--preview WxH`)

- Sous-échantillonnage source (filtre Triangle, aspect ratio préservé)
  avant le pipeline. 7.7× plus rapide sur 2000×2000→300×300.

### Halftone multi-canal (`--halftone`) — Rosette CMJN et couleurs dominantes

- **`HalftoneMode`** : `Off`, `Cmyk{angles}` (15°/75°/0°/45° par défaut),
  `Dominant{n, base_angle_deg}` (N couleurs extraites via k-means sur pixels source).
- **`Screening`** : `Am` (grille rotationnée par canal, rayon = coverage)
  ou `Fm` (acceptation stochastique + jitter sub-pixel, rayon quasi constant).
- **Compositeur multiply** (`render_halftone`) : part d'un papier blanc,
  applique chaque dot en mode soustractif (Magenta + Jaune = Rouge).
- **Séparation CMYK** avec UCR partiel (retire 50% de la composante neutre
  quand C+M+Y > 0.3).
- **Angles dominants** répartis par `base + i × 180° / n` pour éviter le moiré.
- Flags CLI : `--halftone`, `--screening`, `--halftone-freq`,
  `--halftone-min-radius`, `--halftone-max-dot`.

### Corrigé

- **Résultats GUI obsolètes** : un worker lié à une ancienne image ou à un ancien
  calcul ne peut plus publier son résultat, ses dots ou son erreur après un
  changement de source/paramètres.
- **Textures GPU GUI** : les textures de preview ne sont plus détruites et
  recréées à chaque frame ; elles sont mises à jour uniquement lorsqu'un buffer
  change réellement.
- **Export transparent CLI** : JPEG/BMP sont maintenant composités sur le fond
  au lieu de recevoir directement un buffer RGBA incompatible.
- **SVG défensif** : dimensions, paramètres et coordonnées/rayons non finis ou
  invalides sont rejetés avant génération.
- **Density map** : la mémoire des tables intégrales a été réduite en utilisant
  deux tables `f64` de luminance au lieu de six tables RGB, tout en conservant
  une précision stable sur les grandes images.
- **Audit sécurité** : la chaîne AccessKit responsable des vulnérabilités
  `quick-xml` avait été retirée des features `eframe`; elle est réactivée
  (`accesskit`, support des lecteurs d'écran) maintenant que `quick-xml` 0.41 a
  corrigé les advisories. Les dépendances de codecs inutiles par défaut restent
  désactivées.
- **Angle de trame `--grid-angle`** : rotation de la grille (algorithme Grid)
  autour du centre de l'image. Effet "halftone screen" expérimental.
- **Validation uniforme** : `apply()` valide désormais aussi les paramètres des
  algorithmes Grid et Quadtree ; les fréquences et rayons halftone invalides,
  non finis ou négatifs sont rejetés.
- **Density map mise en cache** : une map de longueur incorrecte retourne une
  erreur au lieu de provoquer un panic.
- **Dithering RGBA** : le chemin transparent applique maintenant la même
  quantification Floyd-Steinberg que le chemin RGB, tout en conservant l'alpha.
- **Sauvegardes atomiques** : les fichiers temporaires sont supprimés en cas
  d'erreur et le remplacement de fichiers existants est géré pour Windows.
- **Batch CLI** : le traitement continue après une erreur, mais retourne
  désormais un code d'échec si au moins un fichier n'a pas pu être traité.
- **Documentation des limites** : les plafonds de ressources et la portée des
  paramètres par algorithme sont documentés dans les README et l'architecture.

### Modifié

- **`Algorithm` dérive `clap::ValueEnum`** directement — suppression du
  wrapper `AlgoArg` et des redondances conversion `From<AlgoArg>`.
- **`Args::to_filter_params()`** extraite : la construction `FilterParams`
  depuis les flags CLI est centralisée (main.rs ne fait plus que router).
  La GUI reste inchangée (elle construit `DotShape` directement depuis sliders).

### Documentation

- **`CHANGELOG.md`** au format [Keep a Changelog](https://keepachangelog.com).

### Interface graphique

- **Undo / Redo** (`Ctrl+Z` / `Ctrl+Y` ou `Ctrl+Shift+Z`) : pile d'états
  `FilterParams` avec debounce sur drag. 50 entrées max (FIFO).
- Affichage de l'estimation mémoire de travail et avertissement lors d'un
  redimensionnement automatique d'image.
- Les rayons minimum et maximum sont manipulés dans un contrôle couplé avec
  bornes dynamiques.
- `FilterParams: PartialEq` dérivé pour détecter changements réels.
- Indicateur visuel "Annulé." / "Refait." dans la barre de statut.

#### Simplifications et ergonomie (egui + GTK4)

- **Sections repliables** : le panneau de réglages n'est plus une liste plate de
  séparateurs. `Ui::collapsing` (egui) et `gtk::Expander` (GTK4) ; « Forme des
  points » et « Fond et rendu » démarrent repliés, le flux courant
  (ouvrir → algorithme → calculer → exporter) tient sans défiler.
- **Infobulles sur tous les paramètres** (≈30 dans chaque frontend) : plus aucun
  réglage n'est une étiquette opaque (« Boost zones uniformes », « Screening
  AM/FM », « Rayon max (frac. step) », description de chaque algorithme…).
- **Plus de contrôles grisés** : le mode halftone affiche désormais son bloc à la
  place des paramètres de placement qu'il ignore, au lieu de les laisser
  visibles mais inactifs. Supprime 4 `add_enabled(!is_halftone, …)` (egui) et le
  `set_sensitive` (GTK4). Le bloc halftone est en outre remonté juste sous le
  sélecteur d'algorithme dans les deux frontends.
- **Barre d'affichage en haut (egui)** : mode d'affichage et zoom quittent le
  panneau de réglages pour une barre au-dessus de l'aperçu — parité avec GTK4,
  et le contrôle est au plus près de son effet.
- **Barre d'état épinglée** : message de statut, mémoire estimée et durée du
  dernier calcul sortent de la zone défilante (`Panel::bottom` en egui, barre
  dédiée sous l'aperçu en GTK4) et restent donc lisibles pendant qu'on parcourt
  les réglages.
- **Algorithme en liste déroulante (egui)** : 5 `selectable_label` empilés
  remplacés par un `ComboBox`, aligné sur le `DropDown` de GTK4.
- **Boutons Undo / Redo dans egui** : la fonction n'était découvrable que par
  `Ctrl+Z` ; les deux boutons existent désormais (parité GTK4).
- **Bouton « Réinitialiser »** (les deux frontends) : rétablit
  `FilterParams::default()` en passant par l'historique, donc annulable.
- **Dialogues d'enregistrement pré-remplis** : dernier dossier utilisé et nom
  dérivé de l'image source (`photo.jpg` → `photo-pointimg.png`).

### Sauvegarde GUI multi-format

- Outlet dialog étendu : PNG / JPEG / WebP / BMP / TIFF.
- PNG/WebP/TIFF préservent l'alpha ; JPEG/BMP compositent sur `bg_color`
  si `--bg transparent`.

### Affichage GUI transparent

- Preview RGBA composite sur damier 8×8 (gris clair/gris foncé, effet Photoshop)
  via `rgba_to_color_image_checker`. La zone transparente est visible entre dots.

### Accélération GPU

- Feature optionnelle `gpu` avec compute shader WGSL pour calculer la variance
  locale de la density map en parallèle par pixel.
- Activation explicite : `cargo build --features gpu` puis `POINTIMG_GPU=1`.
- Fallback CPU/SAT automatique si l'option runtime est absente ou si aucun
  adapter/device GPU n'est disponible.
- Tests GPU exécutables sur une machine équipée :
  `POINTIMG_GPU=1 cargo test --features gpu`.

### Routing GUI halftone/transparent

- `start_compute` route vers `apply_rgba` quand `transparent` ou `halftone != Off`
  (pas de preview progressive pour ces deux modes — single-pass).

## [0.1.0] — Version initiale publiée

- 4 algorithmes : Grid, K-means, Voronoi (Lloyd pondéré), Quadtree adaptatif.
- 4 formes de dots : Cercle, Carré, Ellipse (aspect + rotation),
  Polygone régulier (3-12 côtés).
- Density map via summed-area tables (O(W×H)).
- Spatiale accélération `SeedGrid` (hash grid 2D + early stopping).
- Export PNG + SVG vectoriel.
- GUI interactive (egui/wgpu) avec preview progressive et drag & drop.
- CLI `clap` avec tous les paramètres.
- Palette réduite optionnelle (k-means RGB sur dots).
- Fond personnalisable : white, black, ou `#rrggbb`.
- 26 tests unitaires + clippy strict.

[Unreleased]: https://github.com/pvtc/pointimg/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/pvtc/pointimg/releases/tag/v0.1.0
