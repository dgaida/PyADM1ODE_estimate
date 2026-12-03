# Einstellungen per API

`pyadm1ode_estimation.settings` stellt bereit, was ein Nutzer oder ein Dienst
oberhalb dieses Pakets (REST, MCP, eine Leitwarte) an einem Schätzer ändern
darf, ohne Code anzufassen. Es baut auf dem Settings-Framework von
[`pyadm1.settings`](https://dgaida.github.io/PyADM1ODE/latest/) auf, das jedes
PyADM1ODE-Paket gleich nutzt: ein validiertes Wurzelmodell, `read_settings` und
`apply_settings` für ein laufendes Objekt, ein versionierter Dienst, der
Merge-Patch-Änderungen entgegennimmt, und ein gebundenes Objekt, das der
neuesten Version folgt.

```python
from pyadm1ode_estimation.settings import (
    EstimationSettings, SettingsService, InMemorySettingsStore,
    BoundEstimator, read_settings,
)

service = SettingsService(InMemorySettingsStore(EstimationSettings), initial=read_settings(est))
service.apply({"ukf": {"variant": "adcore", "alpha": 0.5}}, author="tyn", reason="Nur der Kern")
BoundEstimator(est, service).run(series)      # synchronisiert auf Version 2, filtert dann
```

## Das Settings-Modell

`EstimationSettings` ist ein Pydantic-Modell mit strenger Validierung:
unbekannte Felder werden abgelehnt, jedes Feld trägt Beschreibung und Grenzen,
und `describe()` liefert das JSON-Schema, das ein Client anzeigt oder gegen das
er prüft.

| Teil | Deckt ab | Wirkt |
| --- | --- | --- |
| `estimator` | `"ukf"`, `"pinn"` oder `"observer"`: welchen Schätzer `build_estimator_from_settings` baut | beim Bauen |
| `ukf` | `variant` (`full`, `adcore`, `adcore_vfa`), `theta`, `fostac_every_days`, `prune`, die Sigma-Punkt-Parameter `alpha`, `beta`, `kappa`, `gamma_override`, `sensor_noise` je eingebautem Sensor, `initial_uncertainty_relative`, `process_noise_scale` | beim nächsten `run()`: der Runner wird neu gebaut |
| `ukf.theta` | die Q/R/P0-Parameter des Filter-Tunings, siehe unten; `null` lädt die mitgelieferte CMA-ES-Referenz der Variante | beim nächsten `run()` |
| `pinn` | `arch` (ein `ArchConfig`-Name wie `d4_w128_silu_ff4`), `bridge` (`hold`, `adm1`, `lag<L>`), das Rollfenster `roll` und die Trainingsoptionen `train` | beim nächsten `run()` |
| `observer` | `checkpoint` des trainierten GRU-Observers und die `train`-Hyperparameter von `ObserverEstimator.train` | Checkpoint: das Netz wird neu geladen; `train`: beim nächsten Training |
| `online_observer` | die Schlüsselwortoptionen des `SlidingWindowObserver` (`window_hours`, `finetune_every`, `mc_samples`, ...) | bei `build_online_observer` |

Die Vorgaben entsprechen dem, was die Schätzer heute nutzen; `EstimationSettings()`
beschreibt also den mitgelieferten Referenz-UKF. `available_sensors()` listet
die Namen, die `ukf.sensor_noise` annimmt; ihr Standardrauschen ist die eine
Tabelle `quickstart.DEFAULT_SENSOR_NOISE_STD`, die auch das einfache `build_ukf`
nutzt. `available_estimators()` und `describe_estimator(name)` geben einem
Client die Namen und das Schema jedes Teils.

## Lesen, anwenden, bauen

```python
from pyadm1ode_estimation.settings import read_settings, apply_settings, build_estimator_from_settings

settings = read_settings(est)                          # womit der Schätzer jetzt läuft
changed = EstimationSettings.from_document({**settings.to_document(), "ukf": {"variant": "adcore"}})
apply_settings(est, changed)                          # dasselbe Objekt, neuer Runner
other = build_estimator_from_settings(changed, dataset)   # ein neuer Schätzer
```

Die Schätzer sind veränderbare Dataclasses, `apply_settings` setzt also ihre
Felder. Der UKF baut seinen `UkfRunner` neu, was billig ist: die Anlage wird je
Lauf gebaut. Das PINN tauscht seine `ArchConfig`, `TrainConfig` und
`RollingConfig`. Der Observer lädt sein Netz neu, wenn `observer.checkpoint`
eine andere Datei nennt als die, aus der er geladen wurde; seine
Trainings-Hyperparameter lassen sich auf ein trainiertes Netz nicht anwenden
und werden von `train_observer_from_settings(settings, data)` verbraucht.
`build_online_observer(settings, observer, obs_model, feat_mean, feat_std)`
baut den `SlidingWindowObserver` aus `online_observer`.

Ein Settings-Dokument, dessen `estimator` eine andere Art nennt als das Objekt,
lehnt `apply_settings` ab; ein laufender UKF wird nicht zum PINN. Der andere
Schätzer wird mit `build_estimator_from_settings` gebaut.

## Theta, validiert

`ThetaSettings` ist die validierte Form des `theta` aus dem Filter-Tuning:
`q_scale` je Zustandsblock (geprüft gegen `BLOCK_INDICES` oder die angegebenen
`q_groups`), `q_diag` und `std_scale` mit genau 41 Einträgen, `r_diag` je
Beobachtungskanal, `process_noise_scale`, `r_scale`, `p0_scale`, `fos_noise`,
`tac_noise` sowie `sigma_hi` und `gamma` als Buchführung des Sigma-Fits. Die
Filter-Runner validieren jedes theta, das sie bekommen, darüber: ein Dict mit
unbekanntem Schlüssel oder ein Vektor falscher Länge schlägt jetzt mit einer
Meldung fehl, die das Feld nennt, statt ignoriert zu werden oder im Filter zu
scheitern.

```python
from pyadm1ode_estimation.settings import load_theta

theta = load_theta("results/cmaes_full_winner.json")   # der Schlüssel "theta" eines Tuning-Ergebnisses
theta.to_theta()                                       # das einfache Dict, das die Runner nehmen
```

`reference_theta(variant)` der Schätzer-Registry liest die mitgelieferten
Referenzen über `load_theta`. Wird `ukf.variant` über den Dienst geändert,
ohne `ukf.theta` zu nennen, wird theta auf `null` zurückgesetzt, also auf die
Referenz der neuen Variante, weil die Referenzen je Variante getunt sind.

## Der Dienst: Versionen, Merge-Patch, Rollback

`SettingsService` ist die eine Stelle, an der sich Einstellungen ändern. Eine
Änderung ist ein JSON-Merge-Patch (RFC 7396) auf die aktuellen Einstellungen:
nur die Felder, die sich ändern, verschachtelt wie die Einstellungen; `null`
entfernt ein Feld, das dann auf seine Vorgabe zurückfällt. Jede Änderung wird
validiert und als neue, vollständige Version mit Autor und Grund gespeichert;
nichts wird überschrieben.

```python
from pyadm1ode_estimation.settings import JsonlSettingsStore, SettingsService

service = SettingsService(JsonlSettingsStore("settings/history.jsonl", EstimationSettings), initial=read_settings(est))
service.describe()                                       # JSON-Schema
service.changes({"ukf": {"sensor_noise": {"q_gas": 20.0}}})   # was sich ändern würde, geprüft
v2 = service.apply({"ukf": {"sensor_noise": {"q_gas": 20.0}}}, author="tyn", reason="Rauschender Zähler")
service.history()                                        # alle Versionen
service.diff(1, 2)                                       # [ukf.sensor_noise.q_gas: None -> 20.0]
service.rollback(1, author="tyn", reason="Zähler repariert")  # Version 3 mit dem Inhalt von 1
```

`apply(..., expected_version=n)` weist eine Änderung ab, die gegen eine
veraltete Version gemacht wurde, sodass zwei Clients einander nicht unbemerkt
überschreiben. Der `JsonlSettingsStore` hält je Version eine JSON-Zeile in
einer Datei, die nur wächst; der `InMemorySettingsStore` ist für Tests. Dieses
Paket hat keine Guard-Datei: der Dienst prüft nichts über das Modell hinaus
(`Guards.none()`).

`BoundEstimator(est, service)` umhüllt `run` und `run_many`, sodass sie zuerst
auf die neueste Version synchronisieren; `sync()` wendet eine Version nur
einmal an, und `versions_used` hält fest, welche Version jeder Aufruf nutzte.

## Was keine Einstellung ist

- Der **Datensatz** (`EstimatorDataset`, sein `meta`, die Reihen) und die  
  Anlage, die er beschreibt: ein Schätzer wird für einen Datensatz gebaut.  
- Der **Inhalt des Checkpoints** und die Trainingsdaten der gelernten Schätzer;  
  nur der Checkpoint-Pfad und das Rezept des nächsten Trainings sind Einstellungen.  
- Die **Filter-Interna**: Sigma-Punkt-Algebra, Behandlung der Nebenbedingungen,  
  Warmlauf und FOS/TAC-Modell. Sie sind Code und werden über `theta` getunt.  
- Die **Zustands- und Beobachtungs-Specs** eines von Hand gebauten UKF  
  (`adm1da_full_spec`, `ObservationModel`); die Einstellungen decken die
  Schätzer der Registry ab.
