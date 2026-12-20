# Contribuer à pointimg

Merci de votre intérêt pour ce projet !

## Signaler un bug

Utilisez les [Issues GitHub](https://github.com/pvtc/pointimg/issues) avec le template "Bug Report".

Lors de la signalisation d'un bug, veuillez inclure :
- La ligne de commande ou les réglages GUI utilisés
- L'image d'entrée (ou un lien vers celle-ci)
- Le résultat attendu vs obtenu
- Votre OS et version de Rust (`rustc --version`)

## Proposer une fonctionnalité

Ouvrez une issue avec le template "Feature Request".

## Pull Requests

1. Fork le repository
2. Créez une branche (`git checkout -b feature/amazing-feature`)
3. Committez vos changements (`git commit -m 'Add amazing feature'`)
4. Push vers la branche (`git push origin feature/amazing-feature`)
5. Ouvrez une Pull Request

### Avant de soumettre

- [ ] Le code compile (`cargo build`)
- [ ] Les tests passent (`cargo test --features gui,gpu,avif`)
- [ ] Clippy est content (`cargo clippy --features gui,gpu,avif --all-targets -- -D warnings`)
- [ ] Le formatage est correct (`cargo fmt`)
- [ ] Les fuzz targets compilent (`cargo check --manifest-path fuzz/Cargo.toml`)
- [ ] Les métadonnées livrées valident (`desktop-file-validate`, `appstreamcli`, `flatpak-builder --show-manifest`)
- [ ] Les nouvelles chaînes utilisateur ont été ajoutées au catalogue i18n
- [ ] La nouvelle API publique a des doc comments avec des exemples

## Workflow de développement

### Configuration

```bash
# Clonez votre fork
git clone https://github.com/VOTRE_USERNAME/pointimg.git
cd pointimg

# Installez les pre-commit hooks (optionnel mais recommandé)
# Exécute fmt + clippy avant chaque commit
# Voir .git/hooks/ pour des exemples
```

### Compilation

```bash
# Build de dev rapide (CLI uniquement, pas de deps GUI)
cargo build

# Build complet avec toutes les features
cargo build --features gui,gpu,avif

# Build release
cargo build --release --features gui,gpu,avif
```

### Exécution des tests

```bash
# Tests unitaires + intégration (lib + CLI)
cargo test

# Avec les features GUI
cargo test --features gui,gpu,avif

# Test spécifique
cargo test --test pipeline
cargo test --lib filter::tests::mon_test

# Tests de propriété
cargo test --test proptest

# Tests de régression (avec images de référence)
cargo test --test regression

# Avec sortie
cargo test -- --nocapture
```

### Benchmarking

```bash
# Exécute tous les benchmarks
cargo bench

# Exécute un benchmark spécifique
cargo bench -- bench_apply

# Compare contre une baseline
cargo bench -- --baseline main
```

### Ajouter un nouvel algorithme

1. Créez `src/filter/algorithms/mon_algo.rs`
2. Implémentez la fonction de calcul des points
3. Ajoutez-la à `src/filter/algorithms/mod.rs`
4. Ajoutez la variante à l'enum `Algorithm` dans `src/filter/params.rs`
5. Câblez-le dans `src/filter/mod.rs`
6. Ajoutez des tests dans le module et des tests d'intégration
7. Mettez à jour la documentation (README, ARCHITECTURE.md, doc comments)

### Ajouter un nouveau preset

1. Ajoutez-le à `builtin_presets()` dans `src/filter/presets.rs`
2. Assurez-vous que toutes les chaînes passent par `gettext()`
3. Exécutez `sh scripts/update-i18n.sh` pour mettre à jour les traductions
4. Ajoutez un test dans `src/filter/presets.rs`

### Ajouter une traduction

1. Éditez `locales/<lang>/LC_MESSAGES/pointimg.po`
2. Remplissez les entrées `msgstr`
3. Exécutez `sh scripts/update-i18n.sh` pour reconstruire le `.mo`
4. Commitez les deux fichiers `.po` et `.mo`

## Développement

```bash
# Build du CLI (le défaut : pas de dépendance GUI)
cargo build --release

# Build de la GUI egui
cargo build --release --features gui --bin pointimg-gui

# Tests (le défaut couvre la lib et le CLI ; les features ajoutent les GUIs)
cargo test
cargo test --features gui,gpu,avif

# Linting
cargo clippy --features gui,gpu,avif --all-targets -- -D warnings

# Formatage
cargo fmt

# Métadonnées livrées
desktop-file-validate packaging/*.desktop
appstreamcli validate --no-net packaging/*.metainfo.xml
flatpak-builder --show-manifest packaging/flatpak/io.github.pvtc.pointimg-gtk.yml > /dev/null

# Fuzzing (installer cargo-fuzz d'abord)
cargo fuzz run preset --fuzz-dir fuzz
cargo fuzz run image --fuzz-dir fuzz
```

Les fuzz targets couvrent le parsing TOML et le décodage d'images non fiables.
Ils appliquent des limites de dimensions et d'allocation pour qu'un corpus
malveillant ne transforme pas le fuzzing en test de déni de service.

Si vous touchez aux chaînes utilisateur, voir le workflow i18n ci-dessous.

## Dépendances

- **MSRV** : Rust 1.100 (`rust-version` dans `Cargo.toml`), vérifié par le job
  `msrv` de la CI avec `cargo +1.100`.
- **Cooldown** : `.cargo/config.toml` fait que le resolver ignore les releases
  publiées il y a moins de 3 jours (`registry.global-min-publish-age` plus
  `resolver.incompatible-publish-age = "deny"`). Une release compromise est
  presque toujours yankée en quelques heures. Les versions déjà dans
  `Cargo.lock` restent valides, mais un `cargo update` globalpickra des
  versions au moins 3 jours anciennes ; ciblez une crate avec
  `cargo update -p <crate>` quand vous avez besoin d'une release plus récente.
  Pour un fix urgent, ou une release que vous avez déjà testée à la main,
  outrepassez la limite pour une commande :

  ```bash
  CARGO_RESOLVER_INCOMPATIBLE_PUBLISH_AGE=allow cargo update -p <crate> --precise <version>
  ```

  Dependabot applique le même délai de 3 jours aux mises à jour de versions ;
  **les mises à jour de sécurité ne sont jamais retardées**.
- **Dépendances inutilisées** : `[lints.cargo] unused_dependencies = "deny"`
  fait échouer le build quand une dépendance déclarée n'est plus utilisée.

## Traductions (i18n)

Les chaînes utilisateur sont des msgids français passés par
`pointimg::frontend::gettext`. Le catalogue anglais vit dans
`locales/en/LC_MESSAGES/pointimg.po` et est régénéré avec :

```bash
sh scripts/update-i18n.sh
```

Le script extrait chaque site d'appel `gettext("...")`, fusionne les nouveaux
msgids dans le `.po`, supprime les obsolètes et reconstruit le `.mo` embarqué.
Remplissez les nouvelles entrées `msgstr` entre deux exécutions. La CI échoue
si le catalogue commité n'est pas en sync avec le code ; les références source
`#: file:line` sont ignorées là, puisqu'un refactor les déplace sans changer
une seule chaîne.

## Questions ?

Ouvrez une GitHub Discussion ou contactez les mainteneurs.
