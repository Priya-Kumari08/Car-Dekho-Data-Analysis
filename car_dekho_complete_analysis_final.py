"""
Car Dekho Data Analysis - Q1 to Q25
-----------------------------------
Put this .py file and the CSV file in the same folder.

Required packages:
    pip install pandas matplotlib seaborn

Run:
    python car_dekho_complete_analysis.py
"""

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# ============================================================
# 1. LOAD DATA
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

# Preferred/simple name. If not found, use the first CSV in the folder.
preferred_csv = BASE_DIR / "car_data.csv"

if preferred_csv.exists():
    CSV_FILE = preferred_csv
else:
    csv_files = list(BASE_DIR.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(
            "No CSV file found. Put the Car Dekho CSV in the same folder as this .py file."
        )
    CSV_FILE = csv_files[0]

data = pd.read_csv(CSV_FILE)

print("=" * 75)
print("CAR DEKHO DATA ANALYSIS")
print("=" * 75)
print(f"CSV file: {CSV_FILE.name}")
print(f"Rows: {len(data)}")
print(f"Columns: {len(data.columns)}")
print("\nColumns:")
print(list(data.columns))


# ============================================================
# 2. BASIC CLEANING
# ============================================================

# Remove accidental spaces from column names and text values.
data.columns = data.columns.str.strip()

for col in data.select_dtypes(include="object").columns:
    data[col] = data[col].astype(str).str.strip()

# Convert numeric columns safely.
numeric_cols = ["Year", "Selling_Price", "Present_Price", "Kms_Driven", "Owner"]
for col in numeric_cols:
    if col in data.columns:
        data[col] = pd.to_numeric(data[col], errors="coerce")


# ============================================================
# QUESTIONS 1-25
# ============================================================

# Q1. From which manufacturing year to which manufacturing year
#     vehicles are present?
print("\nQ1. Manufacturing year range")
print(f"Answer: {int(data['Year'].min())} to {int(data['Year'].max())}")


# Q2. Lowest price at which a vehicle was sold
print("\nQ2. Lowest selling price")
min_price = data["Selling_Price"].min()
min_price_row = data.loc[data["Selling_Price"].idxmin()]
print(f"Answer: {min_price} lakh")
print(f"Vehicle: {min_price_row['Car_Name']}")


# Q3. Highest price at which a vehicle was sold
print("\nQ3. Highest selling price")
max_price = data["Selling_Price"].max()
max_price_row = data.loc[data["Selling_Price"].idxmax()]
print(f"Answer: {max_price} lakh")
print(f"Vehicle: {max_price_row['Car_Name']}")


# Q4. Number of records
print("\nQ4. Number of records")
print(f"Answer: {len(data)} records")


# Q5. Missing records
print("\nQ5. Missing records")
missing = data.isnull().sum()
total_missing = int(missing.sum())

if total_missing == 0:
    print("Answer: No missing values.")
else:
    print(missing[missing > 0])
    print(f"Total missing values: {total_missing}")


# Q6. Number of different vehicles
print("\nQ6. Number of different vehicles")
different_vehicles = data["Car_Name"].nunique()
print(f"Answer: {different_vehicles} different vehicles")


# Q7. Most sold vehicle
# In this dataset, each row is a sale/listing record, so value_counts()
# on Car_Name gives the vehicle occurring most frequently.
print("\nQ7. Most sold vehicle")
most_sold = data["Car_Name"].value_counts()
print(f"Answer: {most_sold.index[0]} ({most_sold.iloc[0]} records)")


# Q8. CNG vehicles
print("\nQ8. CNG vehicles")
fuel_counts = data["Fuel_Type"].value_counts()
cng_count = int(fuel_counts.get("CNG", 0))
print(f"Answer: {cng_count} CNG vehicle records")


# Q9. Vehicles sold directly by individuals
print("\nQ9. Vehicles sold by individuals")
individual_count = int((data["Seller_Type"].str.lower() == "individual").sum())
print(f"Answer: {individual_count} vehicles")


# Q10. Auto transmission vehicles
print("\nQ10. Automatic transmission vehicles")
auto_count = int((data["Transmission"].str.lower() == "automatic").sum())
print(f"Answer: {auto_count} vehicles")


# Q11. Single-owner vehicles
print("\nQ11. Single-owner vehicles")
single_owner_count = int((data["Owner"] == 1).sum())
print(f"Answer: {single_owner_count} vehicles")


# Q12. Most and least cost-depreciated vehicle
# Cost depreciation = Present Price - Selling Price
# Positive value means the listed present price is higher than selling price.
data["Cost_Depreciation"] = data["Present_Price"] - data["Selling_Price"]

most_depreciated = data.loc[data["Cost_Depreciation"].idxmax()]
least_depreciated = data.loc[data["Cost_Depreciation"].idxmin()]

print("\nQ12. Most and least cost-depreciated vehicle")
print(
    f"Most depreciated: {most_depreciated['Car_Name']} "
    f"({most_depreciated['Cost_Depreciation']:.2f} lakh)"
)
print(
    f"Least depreciated: {least_depreciated['Car_Name']} "
    f"({least_depreciated['Cost_Depreciation']:.2f} lakh)"
)


# Q13. Which brands are less affected by cost depreciation?
# We calculate average depreciation by brand.
# Car names begin with the brand/model name; for a simple analysis,
# the first word is treated as the brand.
data["Brand"] = data["Car_Name"].str.split().str[0]

brand_depreciation = (
    data.groupby("Brand")["Cost_Depreciation"]
    .agg(["mean", "count"])
    .sort_values("mean")
)

print("\nQ13. Brands less affected by cost depreciation")
print("Brands with the lowest average depreciation:")
print(brand_depreciation.head(10).round(2))


# Q14. Factors affecting cost depreciation
print("\nQ14. Factors affecting cost depreciation")
factors = ["Year", "Kms_Driven", "Present_Price", "Owner"]

corr = data[factors + ["Cost_Depreciation"]].corr(numeric_only=True)[
    "Cost_Depreciation"
].drop("Cost_Depreciation")

print("Correlation with depreciation:")
print(corr.sort_values(key=lambda s: s.abs(), ascending=False).round(3))
print(
    "\nHigher absolute correlation indicates a stronger linear relationship; "
    "correlation does not prove causation."
)


# Q15. Is selling price affected by vehicle age and distance driven?
print("\nQ15. Selling price vs vehicle age and distance driven")

reference_year = int(data["Year"].max())
data["Vehicle_Age"] = reference_year - data["Year"]

age_corr = data["Selling_Price"].corr(data["Vehicle_Age"])
kms_corr = data["Selling_Price"].corr(data["Kms_Driven"])

print(f"Vehicle age vs selling price correlation: {age_corr:.3f}")
print(f"Kms driven vs selling price correlation: {kms_corr:.3f}")

if age_corr < 0:
    print("Observation: older vehicles generally tend to have lower selling prices.")
else:
    print("Observation: age has a positive/weak relationship with selling price.")

if kms_corr < 0:
    print("Observation: higher kilometres generally tend to be associated with lower selling prices.")
else:
    print("Observation: kilometres do not show a negative relationship in this dataset.")


# Q16. Newest vehicles after 2014
print("\nQ16. Vehicles manufactured after 2014")
newest = data[data["Year"] > 2014].copy()
print(f"Answer: {len(newest)} records")
print(newest[["Car_Name", "Year", "Selling_Price"]].head(20).to_string(index=False))


# Q17. Only two-wheelers?
# The supplied Car Dekho dataset does not contain an explicit vehicle-type
# column. It contains car names/models, so two-wheelers cannot be identified
# reliably from this dataset alone.
print("\nQ17. Two-wheelers")
print(
    "Answer: This dataset does not have a separate vehicle-type column. "
    "The supplied records are car/model records, so a reliable two-wheeler "
    "filter cannot be made from this data."
)


# Q18. Oldest bike sold
print("\nQ18. Oldest bike sold")
print(
    "Answer: Not applicable. The supplied dataset does not provide a reliable "
    "bike/two-wheeler category."
)


# Q19. Newest bike sold
print("\nQ19. Newest bike sold")
print(
    "Answer: Not applicable. The supplied dataset does not provide a reliable "
    "bike/two-wheeler category."
)


# Q20. Most sold bike
print("\nQ20. Most sold bike")
print(
    "Answer: Not applicable. The supplied dataset does not provide a reliable "
    "bike/two-wheeler category."
)


# Q21. Exceptional two-wheeler deal
print("\nQ21. Exceptional two-wheeler deal")
print(
    "Answer: Cannot be determined because this dataset does not contain "
    "a reliable two-wheeler category."
)


# Q22. Only cars
print("\nQ22. Only cars")
print(
    "Answer: Yes, the supplied dataset is the standard Car Dekho used-car "
    "dataset and its records are car/model records."
)


# Q23. Oldest car sold
print("\nQ23. Oldest car sold")
oldest_car = data.loc[data["Year"].idxmin()]
print(f"Answer: {oldest_car['Car_Name']} (Year {int(oldest_car['Year'])})")


# Q24. Newest car sold
print("\nQ24. Newest car sold")
newest_car = data.loc[data["Year"].idxmax()]
print(f"Answer: {newest_car['Car_Name']} (Year {int(newest_car['Year'])})")


# Q25. Exceptional car deals
# A simple way to identify unusually good deals is to compare the
# selling-price/present-price ratio.
data["Selling_to_Present_Ratio"] = (
    data["Selling_Price"] / data["Present_Price"]
)

deal_threshold = data["Selling_to_Present_Ratio"].quantile(0.95)
exceptional_deals = data[
    data["Selling_to_Present_Ratio"] >= deal_threshold
].sort_values("Selling_to_Present_Ratio", ascending=False)

print("\nQ25. Car deals exceeding general expectation")
print(
    "Top deals are identified as the top 5% by Selling Price / Present Price ratio."
)
print(
    exceptional_deals[
        ["Car_Name", "Year", "Selling_Price", "Present_Price", "Selling_to_Present_Ratio"]
    ].head(10).round(3).to_string(index=False)
)


# ============================================================
# EXTRA DATA ANALYSIS / GRAPHS
# ============================================================

print("\n" + "=" * 75)
print("EXTRA ANALYSIS")
print("=" * 75)

print("\nFuel type counts:")
print(data["Fuel_Type"].value_counts())

print("\nSeller type counts:")
print(data["Seller_Type"].value_counts())

print("\nTransmission counts:")
print(data["Transmission"].value_counts())

print("\nOwner counts:")
print(data["Owner"].value_counts().sort_index())


# -------- Graph 1: Fuel Type --------
plt.figure(figsize=(7, 5))
data["Fuel_Type"].value_counts().plot(kind="pie", autopct="%1.1f%%", startangle=90)
plt.title("Fuel Type Distribution")
plt.ylabel("")
plt.tight_layout()
plt.show()


# -------- Graph 2: Selling Price Distribution --------
plt.figure(figsize=(8, 5))
plt.hist(data["Selling_Price"], bins=20)
plt.title("Selling Price Distribution")
plt.xlabel("Selling Price (lakh)")
plt.ylabel("Number of Vehicles")
plt.tight_layout()
plt.show()


# -------- Graph 3: Year vs Selling Price --------
plt.figure(figsize=(8, 5))
sns.scatterplot(data=data, x="Year", y="Selling_Price")
plt.title("Manufacturing Year vs Selling Price")
plt.xlabel("Year")
plt.ylabel("Selling Price (lakh)")
plt.tight_layout()
plt.show()


# -------- Graph 4: Kms Driven vs Selling Price --------
plt.figure(figsize=(8, 5))
sns.scatterplot(data=data, x="Kms_Driven", y="Selling_Price")
plt.title("Kilometres Driven vs Selling Price")
plt.xlabel("Kms Driven")
plt.ylabel("Selling Price (lakh)")
plt.tight_layout()
plt.show()


# -------- Graph 5: Transmission --------
plt.figure(figsize=(6, 5))
data["Transmission"].value_counts().plot(kind="bar")
plt.title("Transmission Type")
plt.xlabel("Transmission")
plt.ylabel("Number of Vehicles")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()


# -------- Graph 6: Seller Type --------
plt.figure(figsize=(6, 5))
data["Seller_Type"].value_counts().plot(kind="bar")
plt.title("Seller Type")
plt.xlabel("Seller Type")
plt.ylabel("Number of Vehicles")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()


print("\n" + "=" * 75)
print("ANALYSIS COMPLETED SUCCESSFULLY")
print("=" * 75)
