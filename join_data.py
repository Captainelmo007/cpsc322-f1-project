"""Join the Kaggle F1 CSVs into one table: one row per driver per race.

Base table is results.csv, left-joined to:
  races        on raceId
  circuits     on races.circuitId
  drivers      on driverId
  constructors on constructorId
  qualifying   on (raceId, driverId)   -- only exists from 1994 onward

Missing values stay as \\N, exactly as in the source data.
Usage: python join_data.py [data_dir] [output_csv]
"""
import csv
import sys
from pathlib import Path

data_dir = Path(sys.argv[1] if len(sys.argv) > 1 else "data")
out_path = Path(sys.argv[2] if len(sys.argv) > 2 else data_dir / "f1_joined.csv")


def load(name):
    with open(data_dir / f"{name}.csv", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def index(rows, key):
    return {r[key]: r for r in rows}


races = index(load("races"), "raceId")
circuits = index(load("circuits"), "circuitId")
drivers = index(load("drivers"), "driverId")
constructors = index(load("constructors"), "constructorId")
qualifying = {(q["raceId"], q["driverId"]): q for q in load("qualifying")}
results = load("results")

# (output column, source table, source column); renamed where names collide.
COLUMNS = [
    # results
    ("resultId", "res", "resultId"),
    ("raceId", "res", "raceId"),
    ("driverId", "res", "driverId"),
    ("constructorId", "res", "constructorId"),
    ("car_number", "res", "number"),
    ("grid", "res", "grid"),
    ("position", "res", "position"),
    ("positionText", "res", "positionText"),
    ("positionOrder", "res", "positionOrder"),
    ("points", "res", "points"),
    ("laps", "res", "laps"),
    ("time", "res", "time"),
    ("milliseconds", "res", "milliseconds"),
    ("fastestLap", "res", "fastestLap"),
    ("rank", "res", "rank"),
    ("fastestLapTime", "res", "fastestLapTime"),
    ("fastestLapSpeed", "res", "fastestLapSpeed"),
    ("statusId", "res", "statusId"),
    # races
    ("year", "race", "year"),
    ("round", "race", "round"),
    ("race_name", "race", "name"),
    ("race_date", "race", "date"),
    ("race_time", "race", "time"),
    # circuits
    ("circuitId", "race", "circuitId"),
    ("circuit_name", "circ", "name"),
    ("circuit_location", "circ", "location"),
    ("circuit_country", "circ", "country"),
    ("circuit_lat", "circ", "lat"),
    ("circuit_lng", "circ", "lng"),
    ("circuit_alt", "circ", "alt"),
    # drivers
    ("driverRef", "drv", "driverRef"),
    ("driver_code", "drv", "code"),
    ("driver_forename", "drv", "forename"),
    ("driver_surname", "drv", "surname"),
    ("driver_dob", "drv", "dob"),
    ("driver_nationality", "drv", "nationality"),
    # constructors
    ("constructorRef", "con", "constructorRef"),
    ("constructor_name", "con", "name"),
    ("constructor_nationality", "con", "nationality"),
    # qualifying
    ("qualifying_position", "qual", "position"),
    ("q1", "qual", "q1"),
    ("q2", "qual", "q2"),
    ("q3", "qual", "q3"),
]
MISSING = "\\N"

rows_out = []
unmatched_qual = 0
for res in results:
    race = races[res["raceId"]]
    tables = {
        "res": res,
        "race": race,
        "circ": circuits[race["circuitId"]],
        "drv": drivers[res["driverId"]],
        "con": constructors[res["constructorId"]],
        "qual": qualifying.get((res["raceId"], res["driverId"])),
    }
    if tables["qual"] is None:
        unmatched_qual += 1
        tables["qual"] = {}
    rows_out.append([tables[t].get(c, MISSING) for _, t, c in COLUMNS])

with open(out_path, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow([name for name, _, _ in COLUMNS])
    w.writerows(rows_out)

print(f"results rows:            {len(results)}")
print(f"joined rows written:     {len(rows_out)}")
print(f"rows with no qualifying: {unmatched_qual}")
print(f"columns:                 {len(COLUMNS)}")
print(f"output:                  {out_path}")
