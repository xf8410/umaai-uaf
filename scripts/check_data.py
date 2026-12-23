#!/usr/bin/env python3
"""JP UAF data sanity check (CI): scenario, deck ids exist, manifest hashes, distilled degeneracy."""
import hashlib
import json
import pathlib
import sys
import tomllib

root = pathlib.Path(__file__).resolve().parent.parent
data = root / "data"
errors = []

scenario = json.loads((data / "scenario_uaf.json").read_text())
if scenario.get("scenario_id") != 7:
    errors.append(f"scenario_id={scenario.get('scenario_id')} != 7")

cards = json.loads((data / "cardDB.json").read_text())
umas = json.loads((data / "umaDB.json").read_text())
ai = tomllib.loads((data / "ai_config.toml").read_text())
if ai["sim"].get("scenario") != "uaf":
    errors.append("ai_config sim.scenario != uaf")
for cid in ai["sim"]["cards"]:
    base = str(cid // 10)  # config id = cardId*10 + limit break
    if base not in cards:
        errors.append(f"default deck card {cid} (base {base}) not in cardDB")
if "30188" not in [str(c // 10) for c in ai["sim"]["cards"]]:
    errors.append("default deck missing UAF friend Ryoka 30188")
if str(ai["sim"]["uma"]) not in umas:
    errors.append("default uma not in umaDB")

manifest = json.loads((data / "PROVENANCE.json").read_text())
if manifest.get("server") != "JP" or manifest.get("scenario_id") != 7:
    errors.append("manifest server/scenario mismatch")
for name, meta in manifest.get("files", {}).items():
    p = data / name
    if not p.exists():
        errors.append(f"manifest file missing {name}")
        continue
    digest = hashlib.sha256(p.read_bytes()).hexdigest()
    if digest != meta.get("sha256"):
        errors.append(f"manifest sha256 mismatch {name}")

uaf_cfg = tomllib.loads((data / "uaf_config.toml").read_text())
distilled = tomllib.loads((data / "distilled_apex.toml").read_text())
w_state_dead = all(v == 0 for row in distilled["w_state"] for v in row)
print(f"cards={len(cards)} umas={len(umas)} w_state_dead={w_state_dead} "
      f"use_distilled={uaf_cfg['trainer']['use_distilled']}")
if w_state_dead and uaf_cfg["trainer"]["use_distilled"]:
    errors.append("use_distilled=true but w_state all zero (degenerate weights)")

if errors:
    print("DATA CHECK FAILED:")
    for e in errors:
        print(" -", e)
    sys.exit(1)
print("data check ok")
