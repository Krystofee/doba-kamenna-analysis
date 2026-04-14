# Stone Age (Doba Kamenná) – Game Simulator

Kompletní simulátor deskové hry **Doba Kamenná** (Stone Age) v Pythonu.
Určeno pro autonomní testování a evaluaci herních strategií.

## Architektura

```
stone_age/
├── game_data.py     # Enums, dataclassy, definice všech 36 karet a 28 budov
├── engine.py        # Herní engine – kompletní pravidla, všechny fáze
├── strategy.py      # Strategy ABC + RandomStrategy + GreedyStrategy
└── runner.py        # Paralelní runner s tournament aggregací
run.py               # CLI entry point
```

## Implementované mechaniky

- ✅ Worker placement (round-robin, kapacity lokací, pravidla pro 2-4 hráče)
- ✅ Sběr surovin s kostkami (food/2, wood/3, brick/4, stone/5, gold/6)
- ✅ Nástroje (3 sloty, max 4 na slot, reset každé kolo + jednorázové)
- ✅ Pole (food track 0-10), Chýše (nový člověk), Výrobce nástrojů
- ✅ 28 budov (3 typy: pevné, flexibilní, libovolné) s VP = pip hodnota surovin
- ✅ 36 civilizačních karet (16 zelených + 20 pískových) se všemi efekty
- ✅ Potpourri, extra karta, jednorázové nástroje, VP, food, resource choice
- ✅ Krmení (food_track + tokeny + obětování surovin, penalizace -10 VP)
- ✅ Konec hry (prázdný balíček budov NEBO vyčerpaný deck karet)
- ✅ Závěrečné bodování (zelené karty², pískové multiplikátory, zbylé suroviny)

## Použití

### Jedna hra s detailním logem
```bash
python3 run.py single --seed 42 --players 2
```

### Tournament (paralelní)
```bash
python3 run.py tournament --games 1000 --seed 42 --players 2
```

### Programatické API
```python
from stone_age.engine import StoneAgeEngine
from stone_age.strategy import RandomStrategy, GreedyStrategy

engine = StoneAgeEngine(
    num_players=2,
    strategies=[RandomStrategy("Random", seed=1), GreedyStrategy("Greedy", seed=2)],
    seed=42,
    verbose=False,
)
result = engine.run()
print(result.summary())
```

### Paralelní tournament
```python
from stone_age.runner import GameRunner

runner = GameRunner(num_players=2, strategies=[
    ("RandomStrategy", "Random"),
    ("GreedyStrategy", "Greedy"),
])
tournament = runner.run_tournament(num_games=1000, parallel=True, base_seed=42)
print(tournament.summary())
```

## Strategie

### RandomStrategy
- Uniformně náhodné validní tahy
- Baseline pro porovnání

### GreedyStrategy
- Heuristická prioritizace: pole/nástroje early → suroviny → karty → budovy
- Diversifikace surovin pro flexibilní budovy
- Optimální použití nástrojů (jen když přidá ≥1 surovinu)
- Civ karty: preferuje nové symboly, levné sloty
- Budovy: maximalizuje VP volbou nejdražších surovin

## 🏆 Champion Strategy (autoresearch)

Pomocí autonomní optimalizační smyčky (**129 experimentů**, 54 úspěšných iterací) byla vytvořena `ChampionStrategy` – nejsilnější strategie v repozitáři.

### Výsledky Champion vs Greedy

| Formát | Champion winrate |
|--------|------------------|
| 1v1    | **97.4%**        |
| 3P     | **96.7%**        |
| 4P     | **99.0%**        |
| **Combined** | **97.7%**  |

### Klíčové optimalizace (postupně objevené)

1. **Lepší hodnocení civilizačních karet** – zelené delta×2.0, pískovcové s budoucím růstem
2. **Player-count awareness** – adaptivní strategie podle počtu hráčů
3. **Resource gathering tuning** – penalizace drahých karet, priorita efektivity
4. **Multiplayer slot 1 premium** – první slot na kartách má v MP výrazně vyšší hodnotu
5. **Variable Foundation weight** – 0.42 ve 2P, 0.50 v MP pro optimální mix budov vs karet

### Původní Greedy baseline

| Hráči | Greedy winrate | Avg VP Greedy | Avg VP Random | Avg kol |
|-------|---------------|---------------|---------------|---------|
| 2     | 100%          | ~242          | ~49           | ~17     |
| 3     | 67%*          | ~172          | ~1            | ~14     |
| 4     | 78%*          | ~172          | ~-1           | ~14     |

*Greedy vs Greedy2 (výhoda prvního hráče)

## Vlastní strategie

```python
from stone_age.strategy import Strategy

class MyStrategy(Strategy):
    def choose_placement(self, state, player_idx, available):
        # state = dict s kompletním stavem hry
        # available = [(Location, min_workers, max_workers), ...]
        # return (Location, num_workers)
        ...

    def choose_tools(self, state, player_idx, dice_total, resource, available_tools):
        # available_tools = [(index, value), ...]
        # return [indices to use]
        ...

    def choose_building_payment(self, state, player_idx, tile):
        # tile = BuildingTile
        # return {Resource: count} or None
        ...

    def choose_card_payment(self, state, player_idx, cost):
        # cost = int (1-4)
        # return {Resource: count} or None
        ...

    def choose_resources(self, state, player_idx, count):
        # return {Resource: count}
        ...

    def choose_feed_resources(self, state, player_idx, food_needed):
        # return {Resource: count}
        ...
```
