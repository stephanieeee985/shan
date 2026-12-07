"""Sample data generator and cleaning helpers."""
import numpy as np
import pandas as pd

REQUIRED_COLUMNS = [
    "equipment_id", "equipment_type", "age_years", "date", "maintenance_type",
    "component", "operating_hours", "fuel_liters", "downtime_days", "cost_php",
    "site", "days_since_last_service",
]


def generate_sample_data(seed=42, n_units=60, years=5):
    """SYNTHETIC data for demo only. Replace with real NIA records."""
    rng = np.random.default_rng(seed)
    types = ["Excavator", "Backhoe", "Dump Truck", "Grader", "Water Pump", "Bulldozer"]
    comps = ["Engine", "Hydraulics", "Transmission", "Tires/Tracks", "Electrical", "Cooling"]
    weights = {
        "Excavator": [.15, .40, .10, .20, .08, .07], "Backhoe": [.15, .40, .10, .20, .08, .07],
        "Bulldozer": [.20, .30, .15, .25, .05, .05], "Dump Truck": [.30, .05, .20, .30, .05, .10],
        "Grader": [.25, .10, .15, .35, .05, .10], "Water Pump": [.20, .00, .05, .00, .40, .35],
    }
    base_cost = {"Excavator": 30000, "Backhoe": 22000, "Dump Truck": 18000,
                 "Grader": 20000, "Water Pump": 12000, "Bulldozer": 35000}
    sites = ["Main Canal", "Lateral A", "Lateral B", "Pump Station", "Diversion Dam"]
    units = pd.DataFrame({
        "equipment_id": [f"EQ-{i:03d}" for i in range(1, n_units + 1)],
        "equipment_type": rng.choice(types, n_units),
        "age_years": rng.integers(1, 16, n_units),
        "usage": rng.choice([0.4, 1.0, 1.6], n_units, p=[.3, .45, .25]),
    })
    months = pd.date_range(end=pd.Timestamp.today().normalize(), periods=years * 12, freq="MS")
    rows = []
    for u in units.itertuples():
        last = months[0] - pd.Timedelta(days=30)
        for m in months:
            if rng.random() > 0.55:
                continue
            date = m + pd.Timedelta(days=int(rng.integers(0, 27)))
            date = min(date, pd.Timestamp.today().normalize())
            dsl = max(1, (date - last).days)
            hours = max(10.0, rng.normal(110 * u.usage, 25))
            risk = min(0.95, 0.03 * u.age_years + dsl / 500 + hours / 700)
            r = rng.random()
            mtype = "Emergency" if r < risk * 0.45 else "Corrective" if r < risk * 0.45 + 0.25 else "Preventive"
            downtime = {"Preventive": 1, "Corrective": int(rng.integers(2, 7)),
                        "Emergency": int(rng.integers(6, 20))}[mtype]
            comp = rng.choice(comps, p=np.array(weights[u.equipment_type]) / sum(weights[u.equipment_type]))
            cost = base_cost[u.equipment_type] * (0.3 + downtime / 6) * rng.lognormal(0, 0.3)
            rows.append([u.equipment_id, u.equipment_type, u.age_years, date.date(), mtype, comp,
                         round(hours, 1), round(hours * rng.uniform(8, 14), 1), downtime,
                         round(cost, 2), rng.choice(sites), dsl])
            last = date
    return pd.DataFrame(rows, columns=REQUIRED_COLUMNS)


def clean_data(df):
    """Drop duplicates, standardize text, parse dates, impute numeric gaps (median)."""
    df = df.drop_duplicates().copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["equipment_id", "date"])
    for c in ["equipment_type", "maintenance_type", "component", "site"]:
        df[c] = df[c].astype("string").str.strip().str.title().fillna("Unknown")
    num = ["age_years", "operating_hours", "fuel_liters", "downtime_days", "cost_php", "days_since_last_service"]
    for c in num:
        df[c] = pd.to_numeric(df[c], errors="coerce")
        df[c] = df[c].fillna(df[c].median())
    return df.reset_index(drop=True)


if __name__ == "__main__":
    generate_sample_data().to_csv("data/sample_equipment_records.csv", index=False)
    print("Saved data/sample_equipment_records.csv")
